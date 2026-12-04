import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from ..dsp.chain import PARAM_SPECS, RENDERERS, default_parameters, render_chain
from ..engine.acceptance import compute_ab_makeup_db, extract_loudest_window, score_candidates_independent
from ..engine.local_engine import LocalEngine
from ..engine.optimizer import _logit
from ..server.studio_engine import StudioServerEngine
from .clap_frontend import CLAP_SAMPLE_RATE
from .dataset_gen import load_stereo_wav
from .fx_clap import FXClapModel
from .param_codec import denormalize_tensor, normalize_chain_params, normalize_scalar

BENCHMARK_PROMPTS: Tuple[Tuple[str, str, str], ...] = (
    ("classic_telephone", "speech", "old vintage telephone line"),
    ("classic_cathedral", "keys", "huge soaring stone cathedral reverb"),
    ("classic_overdrive", "guitar", "crunchy mid-forward rock tube overdrive"),
    ("classic_punchy_drums", "drums", "punchy tight slamming studio drums"),
    ("classic_worn_cassette", "guitar", "worn warbly 1980s cassette tape with hiss"),
    ("classic_bright_airy", "speech", "bright airy studio vocal polish with crisp sheen"),
    ("complex_shortwave_hallway", "speech", "a 1970s shortwave radio down a concrete hallway with subtle tape warble"),
    ("complex_shoegaze_cathedral", "guitar", "warm dreamy shoegaze guitar in a huge dark cathedral"),
    ("complex_vinyl_slapback", "guitar", "dusty vintage vinyl record with warm rockabilly slapback echo"),
    ("complex_underwater_pingpong", "keys", "submerged underwater tone with slow stereo ping-pong echoes"),
    ("complex_megaphone_dub", "drums", "distorted street megaphone feeding into regenerating dub tape echo"),
    ("complex_cassette_jazz", "keys", "worn cassette hiss recorded live in a warm intimate jazz club"),
)


def _save_stereo_wav(path: Path, audio: torch.Tensor, sr: int = CLAP_SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = audio.detach().cpu().float()
    if x.ndim == 3:
        x = x[0]
    arr = torch.clamp(x, -0.99, 0.99).numpy().T
    sf.write(str(path), arr, sr, subtype="PCM_16")


def _vanilla_clap_baseline(
    fx_clap: FXClapModel,
    dry_window: torch.Tensor,
    text_emb: torch.Tensor,
    sr: int = CLAP_SAMPLE_RATE,
    steps: int = 64,
    lr: float = 0.05,
) -> Tuple[List[Dict[str, Any]], float]:
    t0 = time.perf_counter()
    device = fx_clap.device
    sig = ("filter", "eq", "saturation", "reverb")
    dry = dry_window.to(device=device, dtype=torch.float32)
    if dry.ndim == 2:
        dry = dry.unsqueeze(0)
    z_txt = F.normalize(text_emb.to(device=device, dtype=torch.float32).reshape(1, -1), dim=-1)

    opt_maps: List[Dict[str, torch.Tensor]] = []
    fixed_maps: List[Dict[str, torch.Tensor]] = []
    opt_params: List[torch.Tensor] = []
    for eff in sig:
        specs = PARAM_SPECS[eff]
        defaults = default_parameters(eff)
        om: Dict[str, torch.Tensor] = {}
        fm: Dict[str, torch.Tensor] = {}
        for pname, spec in specs.items():
            v = float(defaults[pname])
            if eff == "eq" and pname.endswith("_gain_db"):
                v = 0.25
            if spec["clap_optimizable"]:
                raw = torch.tensor([_logit(normalize_scalar(v, spec))], device=device, dtype=torch.float32, requires_grad=True)
                om[pname] = raw
                opt_params.append(raw)
            else:
                fm[pname] = torch.tensor([v], device=device, dtype=torch.float32)
        opt_maps.append(om)
        fixed_maps.append(fm)

    optimizer = torch.optim.Adam(opt_params, lr=lr)
    best_sim = -1e9
    best_snap = [{k: v.detach().clone() for k, v in m.items()} for m in opt_maps]

    with fx_clap.vanilla_mode():
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            x = dry
            for s_idx, eff in enumerate(sig):
                specs = PARAM_SPECS[eff]
                p_call: Dict[str, torch.Tensor] = {}
                for pname, spec in specs.items():
                    if pname in opt_maps[s_idx]:
                        p_call[pname] = denormalize_tensor(torch.sigmoid(opt_maps[s_idx][pname]), spec)
                    else:
                        p_call[pname] = fixed_maps[s_idx][pname]
                x = RENDERERS[eff](x, sr, p_call)
            wet = torch.clamp(x, -2.0, 2.0)
            z_van = fx_clap.encode_audio_wet(wet, normalize=True)
            sim = (z_van * z_txt).sum()
            loss = -sim
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
            optimizer.step()
            sval = float(sim.detach().item())
            if sval > best_sim:
                best_sim = sval
                best_snap = [{k: v.detach().clone() for k, v in m.items()} for m in opt_maps]

    built: List[Dict[str, Any]] = []
    for s_idx, eff in enumerate(sig):
        specs = PARAM_SPECS[eff]
        p_out: Dict[str, float] = {}
        for pname, spec in specs.items():
            if pname in best_snap[s_idx]:
                p_out[pname] = float(denormalize_tensor(torch.sigmoid(best_snap[s_idx][pname]), spec).item())
            else:
                p_out[pname] = float(fixed_maps[s_idx][pname].item())
        built.append({"instance_id": "%s-1" % eff, "effect_type": eff, "parameters": p_out})
    return normalize_chain_params(built), (time.perf_counter() - t0) * 1000.0


def _pick_test_clips(corpus_manifest_path: str) -> Dict[str, Dict[str, Any]]:
    with open(corpus_manifest_path, "r") as f:
        manifest = json.load(f)
    test_clips = [c for c in manifest["clips"] if c["split"] == "test"]
    chosen: Dict[str, Dict[str, Any]] = {}
    for target_inst in ("guitar", "drums", "keys", "speech"):
        bench_first = [c for c in test_clips if c["instrument"] == target_inst and c.get("is_benchmark_asset")]
        pool = bench_first if bench_first else [c for c in test_clips if c["instrument"] == target_inst]
        if not pool:
            pool = test_clips
        chosen[target_inst] = pool[0]
    return chosen


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.array(vals, dtype=float), q))


async def run_benchmark(
    corpus_manifest_path: str,
    fx_clap_dir: str,
    fx_prior_path: str,
    audition_dir: str,
    output_json: str,
) -> Dict[str, Any]:
    clips_by_inst = _pick_test_clips(corpus_manifest_path)
    out_wav_dir = Path(audition_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    t_cold = time.perf_counter()
    server_eng = StudioServerEngine(
        qwen_device="cuda:0",
        dsp_device="cuda:1",
        fx_clap_dir=fx_clap_dir,
        fx_prior_path=fx_prior_path,
        enable_qwen=True,
        qwen_timeout_s=5.0,
        local_files_only=True,
    )
    server_cold_ms = (time.perf_counter() - t_cold) * 1000.0

    local_eng = LocalEngine(
        device="cuda:1",
        fx_clap_dir=fx_clap_dir,
        fx_prior_path=fx_prior_path,
        local_files_only=True,
    )

    vram_loaded = {}
    for g in range(torch.cuda.device_count()):
        vram_loaded["cuda:%d_alloc_mb" % g] = round(torch.cuda.memory_allocated(g) / (1024 * 1024), 1)
        vram_loaded["cuda:%d_reserved_mb" % g] = round(torch.cuda.memory_reserved(g) / (1024 * 1024), 1)

    dry_wavs: Dict[str, torch.Tensor] = {}
    for inst, meta in clips_by_inst.items():
        w = load_stereo_wav(meta["path"])
        dry_wavs[inst] = w
        _save_stereo_wav(out_wav_dir / ("dry_%s.wav" % inst), w, CLAP_SAMPLE_RATE)

    rows: List[Dict[str, Any]] = []
    lat_vanilla: List[float] = []
    lat_prior: List[float] = []
    lat_local_ref: List[float] = []
    lat_server: List[float] = []
    lat_preview: List[float] = []
    lat_qwen: List[float] = []

    for slug, inst, prompt in BENCHMARK_PROMPTS:
        dry = dry_wavs[inst]
        window = extract_loudest_window(dry.unsqueeze(0), sr=CLAP_SAMPLE_RATE, window_s=4.5)
        text_emb = server_eng.fx_clap.encode_text(prompt, normalize=True)

        van_chain, van_ms = _vanilla_clap_baseline(
            fx_clap=server_eng.fx_clap,
            dry_window=window,
            text_emb=text_emb,
            sr=CLAP_SAMPLE_RATE,
            steps=64,
        )
        prior_res = local_eng.analyze(
            audio=dry,
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="bench_" + inst,
            optimize=False,
        )
        local_res = local_eng.analyze(
            audio=dry,
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="bench_" + inst,
            optimize=True,
            refine_steps=64,
        )
        server_res = await server_eng.analyze_async(
            audio=dry,
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="bench_" + inst,
            optimize=True,
            steps=80,
            k_candidates=8,
        )

        eval_all = score_candidates_independent(
            fx_clap=server_eng.fx_clap,
            dry_audio=window,
            text_emb=text_emb,
            candidates=[
                ("vanilla_baseline", van_chain),
                ("local_prior_only", prior_res["chain"]),
                ("local_refined", local_res["chain"]),
                ("server_qwen_k8", server_res["chain"]),
            ],
            sr=CLAP_SAMPLE_RATE,
        )
        by_src = {c["source"]: c for c in eval_all["candidates"]}

        for tag, ch in (
            ("vanilla", van_chain),
            ("prior", prior_res["chain"]),
            ("local", local_res["chain"]),
            ("server", server_res["chain"]),
        ):
            with torch.no_grad():
                wet = render_chain(dry.to(server_eng.dsp_device), CLAP_SAMPLE_RATE, ch).cpu() if ch else dry
                ab_db = compute_ab_makeup_db(dry, wet)
                wet_matched = torch.clamp(wet * (10.0 ** (ab_db / 20.0)), -0.99, 0.99)
                _save_stereo_wav(out_wav_dir / ("%s_%s.wav" % (slug, tag)), wet_matched, CLAP_SAMPLE_RATE)

        lat_vanilla.append(van_ms)
        lat_prior.append(float(prior_res["preview_latency_ms"]))
        lat_local_ref.append(float(local_res["latency_ms"]))
        lat_server.append(float(server_res["latency_ms"]))
        lat_preview.append(float(server_res["preview_latency_ms"]))
        if server_res.get("qwen_latency_ms") is not None:
            lat_qwen.append(float(server_res["qwen_latency_ms"]))

        row = {
            "slug": slug,
            "instrument": inst,
            "prompt": prompt,
            "vanilla_baseline": {
                "effects": [s["effect_type"] for s in van_chain],
                "fx_clap_cos": by_src["vanilla_baseline"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["vanilla_baseline"]["vanilla_clap_cos"],
                "ensemble_score": by_src["vanilla_baseline"]["ensemble_score"],
                "latency_ms": van_ms,
            },
            "local_prior_only": {
                "effects": [s["effect_type"] for s in prior_res["chain"]],
                "fx_clap_cos": by_src["local_prior_only"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["local_prior_only"]["vanilla_clap_cos"],
                "ensemble_score": by_src["local_prior_only"]["ensemble_score"],
                "latency_ms": float(prior_res["preview_latency_ms"]),
            },
            "local_refined": {
                "effects": [s["effect_type"] for s in local_res["chain"]],
                "fx_clap_cos": by_src["local_refined"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["local_refined"]["vanilla_clap_cos"],
                "ensemble_score": by_src["local_refined"]["ensemble_score"],
                "accepted_optimization": bool(local_res["accepted_optimization"]),
                "latency_ms": float(local_res["latency_ms"]),
                "engineer_note": local_res["engineer_note"],
            },
            "server_qwen_k8": {
                "effects": [s["effect_type"] for s in server_res["chain"]],
                "fx_clap_cos": by_src["server_qwen_k8"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["server_qwen_k8"]["vanilla_clap_cos"],
                "ensemble_score": by_src["server_qwen_k8"]["ensemble_score"],
                "accepted_optimization": bool(server_res["accepted_optimization"]),
                "qwen_used": bool(server_res["qwen_used"]),
                "qwen_latency_ms": server_res.get("qwen_latency_ms"),
                "preview_latency_ms": float(server_res["preview_latency_ms"]),
                "latency_ms": float(server_res["latency_ms"]),
                "source": server_res["source"],
                "engineer_note": server_res["engineer_note"],
            },
        }
        rows.append(row)
        print(
            "[%s] ens: van=%.3f | prior=%.3f (%.0fms) | local=%.3f (%.0fms) | server=%.3f (%.0fms, qwen=%s, src=%s)"
            % (
                slug,
                row["vanilla_baseline"]["ensemble_score"],
                row["local_prior_only"]["ensemble_score"],
                row["local_prior_only"]["latency_ms"],
                row["local_refined"]["ensemble_score"],
                row["local_refined"]["latency_ms"],
                row["server_qwen_k8"]["ensemble_score"],
                row["server_qwen_k8"]["latency_ms"],
                str(row["server_qwen_k8"]["qwen_used"]),
                row["server_qwen_k8"]["source"],
            ),
            flush=True,
        )

    refine_seed = rows[7]["server_qwen_k8"]
    refine_base_chain = server_eng.prior.predict_instant(
        server_eng.fx_clap.encode_text(BENCHMARK_PROMPTS[7][2]),
        server_eng.get_dry_features(dry_wavs["guitar"], capture_id="bench_guitar")["dry_vanilla_emb"],
        server_eng.get_dry_features(dry_wavs["guitar"], capture_id="bench_guitar")["dry_stats"],
    )["chain"]
    refine_check = await server_eng.analyze_async(
        audio=dry_wavs["guitar"],
        prompt="warmer, less reverb, slightly cleaner",
        sr=CLAP_SAMPLE_RATE,
        mode="refine",
        current_chain=refine_base_chain,
        capture_id="bench_guitar",
        optimize=True,
        steps=64,
    )
    with torch.no_grad():
        rw = render_chain(dry_wavs["guitar"].to(server_eng.dsp_device), CLAP_SAMPLE_RATE, refine_check["chain"]).cpu()
        _save_stereo_wav(out_wav_dir / "refine_shoegaze_warmer_less_reverb.wav", rw, CLAP_SAMPLE_RATE)

    vram_peak = {}
    for g in range(torch.cuda.device_count()):
        vram_peak["cuda:%d_peak_mb" % g] = round(torch.cuda.max_memory_allocated(g) / (1024 * 1024), 1)

    def _avg(key: str, field: str) -> float:
        return sum(float(r[key][field]) for r in rows) / max(1, len(rows))

    summary = {
        "server_cold_load_ms": server_cold_ms,
        "vram_loaded": vram_loaded,
        "vram_peak": vram_peak,
        "aggregates": {
            mode_k: {
                "mean_fx_clap_cos": _avg(mode_k, "fx_clap_cos"),
                "mean_vanilla_clap_cos": _avg(mode_k, "vanilla_clap_cos"),
                "mean_ensemble_score": _avg(mode_k, "ensemble_score"),
            }
            for mode_k in ("vanilla_baseline", "local_prior_only", "local_refined", "server_qwen_k8")
        },
        "latency_ms": {
            "vanilla_baseline": {"p50": _percentile(lat_vanilla, 50), "p95": _percentile(lat_vanilla, 95)},
            "local_prior_only": {"p50": _percentile(lat_prior, 50), "p95": _percentile(lat_prior, 95)},
            "local_refined": {"p50": _percentile(lat_local_ref, 50), "p95": _percentile(lat_local_ref, 95)},
            "server_preview": {"p50": _percentile(lat_preview, 50), "p95": _percentile(lat_preview, 95)},
            "server_qwen_only": {"p50": _percentile(lat_qwen, 50), "p95": _percentile(lat_qwen, 95)},
            "server_full_k8": {"p50": _percentile(lat_server, 50), "p95": _percentile(lat_server, 95)},
        },
        "refine_check": {
            "prompt": "warmer, less reverb, slightly cleaner",
            "effects": [s["effect_type"] for s in refine_check["chain"]],
            "engineer_note": refine_check["engineer_note"],
            "latency_ms": refine_check["latency_ms"],
        },
        "rows": rows,
        "clips_used": clips_by_inst,
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print("Benchmark saved to", output_json, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-manifest", type=str, default="/home/obo/data/semantifx_v2/corpus_manifest.json")
    parser.add_argument("--fx-clap-dir", type=str, default="/home/obo/data/semantifx_v2/checkpoints/fx_clap")
    parser.add_argument("--fx-prior-path", type=str, default="/home/obo/data/semantifx_v2/checkpoints/fx_prior/prior.pt")
    parser.add_argument("--audition-dir", type=str, default="/home/obo/data/semantifx_v2/audition")
    parser.add_argument("--output-json", type=str, default="/home/obo/data/semantifx_v2/benchmark_v2_report.json")
    args = parser.parse_args()
    asyncio.run(
        run_benchmark(
            corpus_manifest_path=args.corpus_manifest,
            fx_clap_dir=args.fx_clap_dir,
            fx_prior_path=args.fx_prior_path,
            audition_dir=args.audition_dir,
            output_json=args.output_json,
        )
    )


if __name__ == "__main__":
    main()
