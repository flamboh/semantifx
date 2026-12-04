import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch

from ..dsp.chain import render_chain
from ..ml.clap_frontend import CLAP_SAMPLE_RATE, extract_audio_stats
from ..ml.fx_clap import FXClapModel


def extract_loudest_window_with_bounds(
    audio: torch.Tensor,
    sr: int = CLAP_SAMPLE_RATE,
    window_s: float = 4.5,
) -> Tuple[torch.Tensor, float, float]:
    target_len = int(round(window_s * sr))
    total_len = int(audio.shape[-1])
    safe_sr = float(max(1, sr))
    if total_len <= target_len:
        return audio, 0.0, float(total_len) / safe_sr
    mono = audio.mean(dim=-2) if audio.ndim >= 2 else audio
    if mono.ndim == 2:
        mono = mono[0]
    hop = max(1, int(sr * 0.25))
    best_offset = 0
    best_energy = -1.0
    for start in range(0, total_len - target_len + 1, hop):
        seg = mono[start : start + target_len]
        energy = float(seg.square().mean().item())
        if energy > best_energy:
            best_energy = energy
            best_offset = start
    end_energy = float(mono[total_len - target_len :].square().mean().item())
    if end_energy > best_energy:
        best_offset = total_len - target_len
    return (
        audio[..., best_offset : best_offset + target_len],
        float(best_offset) / safe_sr,
        float(best_offset + target_len) / safe_sr,
    )


def extract_loudest_window(
    audio: torch.Tensor,
    sr: int = CLAP_SAMPLE_RATE,
    window_s: float = 4.5,
) -> torch.Tensor:
    window, _start_s, _end_s = extract_loudest_window_with_bounds(audio, sr=sr, window_s=window_s)
    return window


def compute_ab_makeup_db(
    dry: torch.Tensor,
    wet: torch.Tensor,
    silence_floor_dbfs: float = -60.0,
    max_abs_db: float = 18.0,
) -> float:
    dry_rms = float(torch.sqrt(dry.float().square().mean() + 1e-12).item())
    wet_rms = float(torch.sqrt(wet.float().square().mean() + 1e-12).item())
    floor_lin = 10.0 ** (silence_floor_dbfs / 20.0)
    if dry_rms < floor_lin or wet_rms < floor_lin:
        return 0.0
    db = 20.0 * math.log10((dry_rms + 1e-12) / (wet_rms + 1e-12))
    return float(max(-max_abs_db, min(max_abs_db, db)))


def acoustic_sanity_penalty(
    dry: torch.Tensor,
    wet: torch.Tensor,
    sr: int = CLAP_SAMPLE_RATE,
) -> Tuple[float, List[str]]:
    issues: List[str] = []
    penalty = 0.0
    if not torch.isfinite(wet).all():
        return 10.0, ["non_finite_output"]
    peak = float(wet.abs().max().item())
    if peak > 1.5:
        penalty += 0.25 * min(4.0, peak - 1.5)
        issues.append("excessive_peak")

    dry_rms = float(torch.sqrt(dry.float().square().mean() + 1e-12).item())
    wet_rms = float(torch.sqrt(wet.float().square().mean() + 1e-12).item())
    if dry_rms > 1e-3:
        if wet_rms < 0.04 * dry_rms:
            penalty += 0.50
            issues.append("silence_collapse")
        rms_delta_db = abs(20.0 * math.log10((wet_rms + 1e-12) / (dry_rms + 1e-12)))
        if rms_delta_db > 14.0:
            penalty += 0.04 * (rms_delta_db - 14.0)
            issues.append("extreme_loudness_shift")

    dry_stats = extract_audio_stats(dry, sr=sr)
    wet_stats = extract_audio_stats(wet, sr=sr)
    dry_corr = float(dry_stats["lr_correlation"][0].item())
    wet_corr = float(wet_stats["lr_correlation"][0].item())
    if dry_corr > -0.2 and wet_corr < -0.55:
        penalty += 0.20
        issues.append("stereo_phase_inversion")
    return float(penalty), issues


@torch.no_grad()
def score_candidates_independent(
    fx_clap: FXClapModel,
    dry_audio: torch.Tensor,
    text_emb: torch.Tensor,
    candidates: Sequence[Tuple[str, List[Dict[str, Any]]]],
    sr: int = CLAP_SAMPLE_RATE,
    prior_sources: Tuple[str, ...] = ("prior_instant", "qwen_seed", "refine_seed"),
    accept_margin: float = 0.012,
    fx_weight: float = 0.55,
    vanilla_weight: float = 0.45,
) -> Dict[str, Any]:
    device = fx_clap.device
    dry = dry_audio.to(device=device, dtype=torch.float32)
    if dry.ndim == 2:
        dry = dry.unsqueeze(0)
    z_txt = text_emb.to(device=device, dtype=torch.float32)
    if z_txt.ndim == 1:
        z_txt = z_txt.unsqueeze(0)
    z_txt = torch.nn.functional.normalize(z_txt, dim=-1)

    dry_mel = fx_clap.frontend(dry)
    z_dry = fx_clap.encode_mel_wet(dry_mel, normalize=True).detach()

    evaluated: List[Dict[str, Any]] = []
    for idx, (source_name, chain) in enumerate(candidates):
        wet = render_chain(dry, sr, chain) if chain else dry
        wet_clean = torch.nan_to_num(wet, nan=0.0, posinf=1.5, neginf=-1.5)
        penalty, issues = acoustic_sanity_penalty(dry, wet_clean, sr=sr)
        wet_clamped = torch.clamp(wet_clean, -1.5, 1.5)
        wet_mel = fx_clap.frontend(wet_clamped)
        z_fx, z_wet = fx_clap.encode_mel_delta(wet_mel, dry_emb=z_dry)
        z_van = fx_clap.encode_mel_vanilla(wet_mel)

        fx_cos = float((z_fx * z_txt).sum(dim=-1)[0].item())
        van_cos = float((z_van * z_txt).sum(dim=-1)[0].item())
        wet_cos = float((z_wet * z_txt).sum(dim=-1)[0].item())
        ensemble = fx_weight * fx_cos + vanilla_weight * van_cos - penalty
        ab_db = compute_ab_makeup_db(dry, wet_clamped)

        evaluated.append(
            {
                "index": idx,
                "source": source_name,
                "chain": chain,
                "fx_clap_cos": fx_cos,
                "fx_clap_wet_cos": wet_cos,
                "vanilla_clap_cos": van_cos,
                "sanity_penalty": penalty,
                "sanity_issues": issues,
                "ensemble_score": ensemble,
                "ab_makeup_db": ab_db,
                "is_unoptimized_seed": source_name in prior_sources,
            }
        )

    seed_items = [e for e in evaluated if e["is_unoptimized_seed"]]
    best_seed = max(seed_items, key=lambda x: x["ensemble_score"]) if seed_items else evaluated[0]
    best_overall = max(evaluated, key=lambda x: x["ensemble_score"])

    if (
        not best_overall["is_unoptimized_seed"]
        and best_overall["sanity_penalty"] == 0.0
        and best_overall["ensemble_score"] >= best_seed["ensemble_score"] + accept_margin
    ):
        winner = best_overall
        accepted_optimization = True
    else:
        winner = best_seed
        accepted_optimization = False

    return {
        "winner": winner,
        "best_seed": best_seed,
        "accepted_optimization": accepted_optimization,
        "candidates": evaluated,
    }
