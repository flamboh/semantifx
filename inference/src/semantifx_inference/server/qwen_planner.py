import asyncio
import concurrent.futures
import json
import math
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.signal import resample_poly

from .._generated_effects import MAX_INSTANCES_PER_TYPE
from ..dsp.chain import PARAM_SPECS, apply_amount_morph, default_parameters
from ..engine.refine_parser import (
    apply_refine_heuristics,
    project_params_onto_structure,
    prompt_requests_structure_change,
)
from ..ml.clap_frontend import CLAP_SAMPLE_RATE, extract_audio_stats
from ..ml.param_codec import EFFECT_ORDER, EFFECT_TO_IDX, MAX_PRIOR_SLOTS, normalize_chain_params
from ..ml.taxonomy import ALL_CONCEPTS

QWEN_AUDIO_MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"

SYSTEM_PROMPT = (
    "You are an expert mixing engineer planning an audio effect chain. "
    "Allowed effect names ONLY: filter, eq, saturation, compressor, modulation, delay, reverb, bitcrusher, tremolo, resonator, shifter (max 2 per type, max 6 total). "
    "Respond with ONE single-line JSON object matching this exact schema:\n"
    '{"effects":["saturation","filter","modulation","reverb"],"recipe_hint":"shortwave_radio","intensity":0.85,'
    '"modifiers":{"brightness":"dark","drive":"medium","reverb_size":"medium","delay_style":"none","mod_style":"warble","bass":"neutral"},'
    '"intent":"Band-limited shortwave distortion with tape drift in a reflective room"}'
)


def _format_audio_stats_summary(stats: Mapping[str, torch.Tensor]) -> str:
    rms_db = float(stats["rms_db"][0].item())
    crest_db = float(stats["crest_factor_db"][0].item())
    centroid = float(stats["spectral_centroid"][0].item())
    rolloff = float(stats["spectral_rolloff"][0].item())
    low = float(stats["low_band_ratio"][0].item()) * 100.0
    mid = float(stats["mid_band_ratio"][0].item()) * 100.0
    high = float(stats["high_band_ratio"][0].item()) * 100.0
    width = float(stats["stereo_width"][0].item())
    corr = float(stats["lr_correlation"][0].item())
    return (
        "Measured dry audio stats: RMS=%.1f dBFS, crest=%.1f dB, centroid=%.0f Hz, rolloff=%.0f Hz, "
        "energy(low=%.0f%%, mid=%.0f%%, high=%.0f%%), stereo_width=%.2f, lr_corr=%.2f."
        % (rms_db, crest_db, centroid, rolloff, low, mid, high, width, corr)
    )


def _downsample_to_16k_mono(audio: torch.Tensor, sr: int) -> np.ndarray:
    x = audio.detach().cpu().float()
    if x.ndim == 3:
        x = x[0]
    mono = x.mean(dim=0).numpy() if x.ndim == 2 else x.numpy()
    target_sr = 16000
    if sr != target_sr and mono.size > 0:
        g = math.gcd(int(sr), target_sr)
        mono = resample_poly(mono, target_sr // g, int(sr) // g).astype(np.float32, copy=False)
    max_len = target_sr * 6
    if mono.size > max_len:
        mono = mono[:max_len]
    return np.ascontiguousarray(mono, dtype=np.float32)


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    text = raw_text.strip()
    if '\\"' in text and '"' not in text.replace('\\"', ''):
        text = text.replace('\\"', '"')
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                snippet = text[start : idx + 1]
                for candidate in (snippet, snippet.replace('\\"', '"')):
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except Exception:
                        pass
                break
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        for candidate in (match.group(0), match.group(0).replace('\\"', '"')):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return None


EFFECT_ALIASES: Dict[str, str] = {
    "filter": "filter",
    "highpass": "filter",
    "lowpass": "filter",
    "bandpass": "filter",
    "eq": "eq",
    "equalizer": "eq",
    "saturation": "saturation",
    "distortion": "saturation",
    "overdrive": "saturation",
    "fuzz": "saturation",
    "drive": "saturation",
    "tape": "saturation",
    "compressor": "compressor",
    "compression": "compressor",
    "comp": "compressor",
    "limiter": "compressor",
    "modulation": "modulation",
    "chorus": "modulation",
    "flanger": "modulation",
    "vibrato": "modulation",
    "phaser": "modulation",
    "warble": "modulation",
    "delay": "delay",
    "echo": "delay",
    "slapback": "delay",
    "reverb": "reverb",
    "hall": "reverb",
    "room": "reverb",
    "cathedral": "reverb",
    "plate": "reverb",
    "spring": "reverb",
    "bitcrusher": "bitcrusher",
    "bitcrush": "bitcrusher",
    "crush": "bitcrusher",
    "crusher": "bitcrusher",
    "downsample": "bitcrusher",
    "tremolo": "tremolo",
    "chopper": "tremolo",
    "stutter": "tremolo",
    "autopan": "tremolo",
    "resonator": "resonator",
    "formant": "resonator",
    "modal": "resonator",
    "bell": "resonator",
    "shifter": "shifter",
    "freqshifter": "shifter",
    "bode": "shifter",
}


def validate_qwen_plan(raw_obj: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    raw_effects = raw_obj.get("effects")
    if not isinstance(raw_effects, list):
        return None
    counts: Dict[str, int] = {}
    clean_effects: List[str] = []
    for item in raw_effects:
        if isinstance(item, dict):
            raw_name = item.get("effect_type") or item.get("type") or item.get("name") or item.get("effect") or ""
        elif isinstance(item, str):
            raw_name = item
        else:
            continue
        tok = str(raw_name).strip().lower()
        eff = EFFECT_ALIASES.get(tok)
        if eff is None:
            for alias_k, alias_v in EFFECT_ALIASES.items():
                if alias_k in tok:
                    eff = alias_v
                    break
        if eff is None or eff not in EFFECT_TO_IDX:
            continue
        c = counts.get(eff, 0) + 1
        if c > MAX_INSTANCES_PER_TYPE:
            continue
        counts[eff] = c
        clean_effects.append(eff)
        if len(clean_effects) >= MAX_PRIOR_SLOTS:
            break

    hint = str(raw_obj.get("recipe_hint", "")).strip().lower().replace(" ", "_").replace("-", "_")
    if hint not in ALL_CONCEPTS:
        hint = ""
    try:
        intensity = max(0.2, min(1.0, float(raw_obj.get("intensity", 0.85))))
    except Exception:
        intensity = 0.85
    modifiers = raw_obj.get("modifiers")
    if not isinstance(modifiers, dict):
        modifiers = {}
    intent = str(raw_obj.get("intent", "")).strip()[:160]
    if not clean_effects:
        return None
    return {
        "effects": clean_effects,
        "recipe_hint": hint,
        "intensity": intensity,
        "modifiers": modifiers,
        "intent": intent,
    }


def apply_qwen_plan_to_chain(
    plan: Mapping[str, Any],
    base_prior_chain: Sequence[Mapping[str, Any]],
    mode: str = "shape",
    current_chain: Optional[Sequence[Mapping[str, Any]]] = None,
    prompt: str = "",
    allow_structure_change: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    preserve_structure = (
        mode == "refine"
        and current_chain is not None
        and len(current_chain) > 0
        and not (
            prompt_requests_structure_change(prompt)
            if allow_structure_change is None
            else bool(allow_structure_change)
        )
    )
    if mode == "refine" and current_chain is not None:
        refined, _ = apply_refine_heuristics(
            current_chain,
            prompt,
            allow_structure_change=not preserve_structure,
        )
        seed_by_type = {s["effect_type"]: dict(s["parameters"]) for s in refined}
    else:
        refined = []
        seed_by_type = {s["effect_type"]: dict(s["parameters"]) for s in base_prior_chain}

    hint = plan.get("recipe_hint", "")
    if hint and hint in ALL_CONCEPTS:
        hinted = apply_amount_morph(ALL_CONCEPTS[hint], float(plan.get("intensity", 0.85)))
        for s in hinted:
            eff = s["effect_type"]
            if eff not in seed_by_type:
                seed_by_type[eff] = dict(s["parameters"])
            else:
                merged = {}
                for k, v in s["parameters"].items():
                    merged[k] = 0.55 * float(v) + 0.45 * float(seed_by_type[eff].get(k, v))
                seed_by_type[eff] = merged

    effects = list(plan.get("effects", []))
    modifiers = plan.get("modifiers", {})
    intensity = float(plan.get("intensity", 0.85))
    counts: Dict[str, int] = {}
    built: List[Dict[str, Any]] = []

    target_effects = (
        [s["effect_type"] for s in refined if not s.get("bypassed", False)]
        if preserve_structure
        else effects
    )

    for eff in target_effects:
        c = counts.get(eff, 0) + 1
        if c > MAX_INSTANCES_PER_TYPE:
            continue
        counts[eff] = c
        params = dict(seed_by_type.get(eff, default_parameters(eff)))

        if eff == "filter":
            bright = str(modifiers.get("brightness", "")).lower()
            if bright == "dark":
                params["lpf_freq_hz"] = min(float(params["lpf_freq_hz"]), 2400.0)
            elif bright == "bright":
                params["lpf_freq_hz"] = max(float(params["lpf_freq_hz"]), 14000.0)

        elif eff == "eq":
            bright = str(modifiers.get("brightness", "")).lower()
            bass = str(modifiers.get("bass", "")).lower()
            if bright == "dark":
                params["high_shelf_gain_db"] = min(float(params["high_shelf_gain_db"]), -3.5 * intensity)
            elif bright == "bright":
                params["high_shelf_gain_db"] = max(float(params["high_shelf_gain_db"]), 4.0 * intensity)
            if bass == "boost":
                params["low_shelf_gain_db"] = max(float(params["low_shelf_gain_db"]), 4.0 * intensity)
            elif bass == "cut":
                params["low_shelf_gain_db"] = min(float(params["low_shelf_gain_db"]), -4.0 * intensity)

        elif eff == "saturation":
            drv = str(modifiers.get("drive", "")).lower()
            if drv == "low":
                params["drive_db"] = min(float(params["drive_db"]), 10.0)
                params["mix"] = min(float(params["mix"]), 0.55)
            elif drv == "medium":
                params["drive_db"] = max(12.0, min(22.0, float(params["drive_db"])))
                params["mix"] = max(0.60, float(params["mix"]))
            elif drv == "high":
                params["drive_db"] = max(24.0, float(params["drive_db"]))
                params["mix"] = max(0.80, float(params["mix"]))

        elif eff == "reverb":
            rsize = str(modifiers.get("reverb_size", "")).lower()
            bright = str(modifiers.get("brightness", "")).lower()
            if rsize == "small":
                params["size"] = min(float(params["size"]), 0.36)
                params["decay_s"] = min(float(params["decay_s"]), 0.95)
            elif rsize == "medium":
                params["size"] = max(0.42, min(0.72, float(params["size"])))
                params["decay_s"] = max(1.2, min(2.4, float(params["decay_s"])))
            elif rsize == "huge":
                params["size"] = max(0.88, float(params["size"]))
                params["decay_s"] = max(3.5, float(params["decay_s"]))
                params["mix"] = max(0.50, float(params["mix"]))
            if bright == "dark":
                params["damping"] = max(0.65, float(params["damping"]))
            elif bright == "bright":
                params["damping"] = min(0.25, float(params["damping"]))

        elif eff == "delay":
            dstyle = str(modifiers.get("delay_style", "")).lower()
            if dstyle == "slapback":
                params["time_ms"] = 92.0
                params["feedback"] = 0.14
                params["ping_pong"] = 0.18
            elif dstyle == "dub":
                params["time_ms"] = 340.0
                params["feedback"] = 0.65
                params["damping_hz"] = 2200.0
            elif dstyle == "pingpong":
                params["time_ms"] = 310.0
                params["feedback"] = 0.52
                params["ping_pong"] = 0.92

        elif eff == "modulation":
            mstyle = str(modifiers.get("mod_style", "")).lower()
            if mstyle == "warble":
                params["base_delay_ms"] = 7.5
                params["rate_hz"] = 1.15
                params["drift"] = 0.85
                params["depth_cents"] = max(14.0, float(params["depth_cents"]))
            elif mstyle == "chorus":
                params["base_delay_ms"] = 12.5
                params["rate_hz"] = 0.65
                params["stereo_phase"] = 0.90
            elif mstyle == "flange":
                params["base_delay_ms"] = 2.4
                params["rate_hz"] = 0.35
                params["depth_cents"] = max(30.0, float(params["depth_cents"]))

        built.append({"instance_id": "%s-%d" % (eff, c), "effect_type": eff, "parameters": params})

    if preserve_structure:
        return project_params_onto_structure(refined, built)
    return normalize_chain_params(built)


class QwenAudioPlanner:
    def __init__(
        self,
        device: str = "cuda:0",
        model_id: str = QWEN_AUDIO_MODEL_ID,
        timeout_s: float = 4.0,
        local_files_only: bool = True,
    ) -> None:
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.device = torch.device(device)
        self.model_id = model_id
        self.timeout_s = float(timeout_s)
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            local_files_only=local_files_only,
        ).to(self.device)
        self.model.eval()
        self._sem = asyncio.Semaphore(1)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def _plan_sync(
        self,
        audio_16k: np.ndarray,
        stats_summary: str,
        prompt: str,
        mode: str,
        current_chain: Optional[Sequence[Mapping[str, Any]]],
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        user_lines = [stats_summary, "Mode: %s." % mode, "User request: %s" % prompt]
        if mode == "refine" and current_chain is not None:
            cur_effs = [s["effect_type"] for s in current_chain if not s.get("bypassed", False)]
            user_lines.append("Current active chain: %s." % (", ".join(cur_effs) if cur_effs else "none"))
        user_lines.append("Output ONLY valid compact JSON.")
        user_text = "\n".join(user_lines)

        conversation = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "inline"},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        chat_text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        prefix = '{"effects":["'
        chat_text = chat_text + prefix
        inputs = self.processor(
            text=chat_text,
            audio=[audio_16k],
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])

        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                use_cache=True,
            )
        new_tokens = generated[:, input_len:]
        decoded = prefix + self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parsed = extract_json_object(decoded)
        if parsed is None:
            return None, elapsed_ms
        validated = validate_qwen_plan(parsed)
        return validated, elapsed_ms

    def plan_blocking(
        self,
        audio: torch.Tensor,
        sr: int,
        prompt: str,
        mode: str = "shape",
        current_chain: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        stats = extract_audio_stats(audio, sr=sr)
        summary = _format_audio_stats_summary(stats)
        audio_16k = _downsample_to_16k_mono(audio, sr)
        return self._plan_sync(audio_16k, summary, prompt, mode, current_chain)

    async def plan_async(
        self,
        audio: torch.Tensor,
        sr: int,
        prompt: str,
        mode: str = "shape",
        current_chain: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
        stats = extract_audio_stats(audio, sr=sr)
        summary = _format_audio_stats_summary(stats)
        audio_16k = _downsample_to_16k_mono(audio, sr)
        loop = asyncio.get_running_loop()
        async with self._sem:
            try:
                plan, ms = await asyncio.wait_for(
                    loop.run_in_executor(
                        self._executor,
                        self._plan_sync,
                        audio_16k,
                        summary,
                        prompt,
                        mode,
                        current_chain,
                    ),
                    timeout=self.timeout_s,
                )
                return plan, ms
            except Exception:
                return None, None
