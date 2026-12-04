import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import soundfile as sf
import torch

from ..dsp.chain import render_chain
from ..engine.acceptance import compute_ab_makeup_db, extract_loudest_window, score_candidates_independent
from ..engine.local_engine import LocalEngine
from ..server.studio_engine import StudioServerEngine
from .benchmark_v2 import BENCHMARK_PROMPTS, _pick_test_clips
from .clap_frontend import CLAP_SAMPLE_RATE
from .dataset_gen import load_stereo_wav


def _save_stereo_wav(path: Path, audio: torch.Tensor, sr: int = CLAP_SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = audio.detach().cpu().float()
    if x.ndim == 3:
        x = x[0]
    arr = torch.clamp(x, -0.99, 0.99).numpy().T
    sf.write(str(path), arr, sr, subtype="PCM_16")


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.array(vals, dtype=float), q))


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
    elif device.type == "mps":
        torch.mps.synchronize()


def _load_dry_clips(corpus_manifest: str | None, dry_dir: str | None) -> Dict[str, torch.Tensor]:
    dry_wavs: Dict[str, torch.Tensor] = {}
    if dry_dir is not None and Path(dry_dir).exists():
        dd = Path(dry_dir)
        for inst in ("guitar", "drums", "keys", "speech"):
            p = dd / ("dry_%s.wav" % inst)
            if p.exists():
                dry_wavs[inst] = load_stereo_wav(str(p), expected_sr=CLAP_SAMPLE_RATE)
        if len(dry_wavs) == 4:
            return dry_wavs
    if corpus_manifest is None:
        raise FileNotFoundError("Provide --dry-dir with dry_*.wav or --corpus-manifest")
    chosen = _pick_test_clips(corpus_manifest)
    for inst, meta in chosen.items():
        dry_wavs[inst] = load_stereo_wav(meta["path"], expected_sr=CLAP_SAMPLE_RATE)
    return dry_wavs


def _render_loudness_matched(
    dry: torch.Tensor,
    chain: Sequence[Dict[str, Any]],
    device: torch.device,
) -> torch.Tensor:
    with torch.no_grad():
        wet = render_chain(dry.to(device), CLAP_SAMPLE_RATE, chain, fast=False).cpu() if chain else dry.cpu()
        ab_db = compute_ab_makeup_db(dry.cpu(), wet)
        return torch.clamp(wet * (10.0 ** (ab_db / 20.0)), -0.99, 0.99)


def run_local_benchmark(
    dry_wavs: Dict[str, torch.Tensor],
    fx_clap_dir: str | None,
    fx_prior_path: str | None,
    fx_turbo_path: str | None,
    audition_dir: str,
    output_json: str,
) -> Dict[str, Any]:
    out_wav_dir = Path(audition_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    for inst, wav in dry_wavs.items():
        _save_stereo_wav(out_wav_dir / ("dry_%s.wav" % inst), wav, CLAP_SAMPLE_RATE)

    t_cold = time.perf_counter()
    eng = LocalEngine(
        fx_clap_dir=fx_clap_dir,
        fx_prior_path=fx_prior_path,
        fx_turbo_path=fx_turbo_path,
        local_files_only=True,
    )
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    if eng.turbo is None:
        raise RuntimeError("FXTurboNet checkpoint not loaded in LocalEngine")

    for inst, wav in dry_wavs.items():
        eng.get_dry_features(wav, sr=CLAP_SAMPLE_RATE, capture_id="bench_" + inst)

    for _ in range(2):
        eng.analyze(dry_wavs["guitar"], "warm vintage tube overdrive", capture_id="bench_guitar", optimize=False, k_candidates=4)
        eng.analyze(dry_wavs["guitar"], "warm vintage tube overdrive", capture_id="bench_guitar", optimize=True, k_candidates=4)
    _sync_device(eng.device)

    rows: List[Dict[str, Any]] = []
    lat_t1: List[float] = []
    lat_k4: List[float] = []

    for slug, inst, prompt in BENCHMARK_PROMPTS:
        dry = dry_wavs[inst]
        df = eng.get_dry_features(dry, sr=CLAP_SAMPLE_RATE, capture_id="bench_" + inst)

        _sync_device(eng.device)
        t0 = time.perf_counter()
        res_t1 = eng.analyze(
            audio=dry,
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="bench_" + inst,
            optimize=False,
            k_candidates=4,
        )
        _sync_device(eng.device)
        t1_ms = (time.perf_counter() - t0) * 1000.0

        _sync_device(eng.device)
        t0 = time.perf_counter()
        res_k4 = eng.analyze(
            audio=dry,
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="bench_" + inst,
            optimize=True,
            k_candidates=4,
        )
        _sync_device(eng.device)
        k4_ms = (time.perf_counter() - t0) * 1000.0

        text_emb = eng.fx_clap.encode_text(prompt, normalize=True)
        eval_res = score_candidates_independent(
            fx_clap=eng.fx_clap,
            dry_audio=df["window"],
            text_emb=text_emb,
            candidates=[
                ("turbo_1", res_t1["chain"]),
                ("turbo_k4", res_k4["chain"]),
            ],
            sr=CLAP_SAMPLE_RATE,
            dry_fx_emb=df["dry_fx_emb"],
            dry_mel=df["dry_mel"],
            dry_corr=df["dry_corr"],
            fast_dsp=False,
            two_stage_mps=False,
        )
        by_src = {c["source"]: c for c in eval_res["candidates"]}

        _save_stereo_wav(
            out_wav_dir / ("%s_turbo1.wav" % slug),
            _render_loudness_matched(dry, res_t1["chain"], eng.device),
            CLAP_SAMPLE_RATE,
        )
        _save_stereo_wav(
            out_wav_dir / ("%s_turbo_k4.wav" % slug),
            _render_loudness_matched(dry, res_k4["chain"], eng.device),
            CLAP_SAMPLE_RATE,
        )

        lat_t1.append(t1_ms)
        lat_k4.append(k4_ms)
        row = {
            "slug": slug,
            "instrument": inst,
            "prompt": prompt,
            "local_turbo_1": {
                "effects": [s["effect_type"] for s in res_t1["chain"]],
                "chain": res_t1["chain"],
                "fx_clap_cos": by_src["turbo_1"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["turbo_1"]["vanilla_clap_cos"],
                "sanity_penalty": by_src["turbo_1"]["sanity_penalty"],
                "ensemble_score": by_src["turbo_1"]["ensemble_score"],
                "latency_ms": t1_ms,
                "source": res_t1["source"],
                "engineer_note": res_t1["engineer_note"],
            },
            "local_turbo_k4": {
                "effects": [s["effect_type"] for s in res_k4["chain"]],
                "chain": res_k4["chain"],
                "fx_clap_cos": by_src["turbo_k4"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["turbo_k4"]["vanilla_clap_cos"],
                "sanity_penalty": by_src["turbo_k4"]["sanity_penalty"],
                "ensemble_score": by_src["turbo_k4"]["ensemble_score"],
                "latency_ms": k4_ms,
                "source": res_k4["source"],
                "accepted_optimization": bool(res_k4["accepted_optimization"]),
                "engineer_note": res_k4["engineer_note"],
            },
        }
        rows.append(row)
        print(
            "[LOCAL %s] T1=%.3f (%.1fms) | K4=%.3f (%.1fms, src=%s)"
            % (
                slug,
                row["local_turbo_1"]["ensemble_score"],
                t1_ms,
                row["local_turbo_k4"]["ensemble_score"],
                k4_ms,
                res_k4["source"],
            ),
            flush=True,
        )

    df_g = eng.get_dry_features(dry_wavs["guitar"], sr=CLAP_SAMPLE_RATE, capture_id="bench_guitar")
    refine_base = eng.prior.predict_instant(
        eng.fx_clap.encode_text(BENCHMARK_PROMPTS[7][2], normalize=True),
        df_g["dry_vanilla_emb"],
        df_g["dry_stats"],
    )["chain"]
    _sync_device(eng.device)
    t0 = time.perf_counter()
    refine_res = eng.analyze(
        audio=dry_wavs["guitar"],
        prompt="warmer, less reverb, slightly cleaner",
        sr=CLAP_SAMPLE_RATE,
        mode="refine",
        current_chain=refine_base,
        capture_id="bench_guitar",
        optimize=True,
        k_candidates=4,
    )
    _sync_device(eng.device)
    refine_ms = (time.perf_counter() - t0) * 1000.0
    _save_stereo_wav(
        out_wav_dir / "refine_local_turbo_k4.wav",
        _render_loudness_matched(dry_wavs["guitar"], refine_res["chain"], eng.device),
        CLAP_SAMPLE_RATE,
    )

    def _avg(key: str, field: str) -> float:
        return sum(float(r[key][field]) for r in rows) / max(1, len(rows))

    summary = {
        "mode": "local",
        "device": str(eng.device),
        "cold_load_ms": cold_ms,
        "aggregates": {
            mode_k: {
                "mean_fx_clap_cos": _avg(mode_k, "fx_clap_cos"),
                "mean_vanilla_clap_cos": _avg(mode_k, "vanilla_clap_cos"),
                "mean_ensemble_score": _avg(mode_k, "ensemble_score"),
            }
            for mode_k in ("local_turbo_1", "local_turbo_k4")
        },
        "latency_ms": {
            "local_turbo_1": {
                "mean": sum(lat_t1) / len(lat_t1),
                "p50": _percentile(lat_t1, 50),
                "p95": _percentile(lat_t1, 95),
            },
            "local_turbo_k4": {
                "mean": sum(lat_k4) / len(lat_k4),
                "p50": _percentile(lat_k4, 50),
                "p95": _percentile(lat_k4, 95),
            },
        },
        "refine_check": {
            "prompt": "warmer, less reverb, slightly cleaner",
            "effects": [s["effect_type"] for s in refine_res["chain"]],
            "engineer_note": refine_res["engineer_note"],
            "latency_ms": refine_ms,
        },
        "rows": rows,
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "LOCAL SUMMARY | T1 ens=%.4f (P50=%.1fms P95=%.1fms) | K4 ens=%.4f (P50=%.1fms P95=%.1fms)"
        % (
            summary["aggregates"]["local_turbo_1"]["mean_ensemble_score"],
            summary["latency_ms"]["local_turbo_1"]["p50"],
            summary["latency_ms"]["local_turbo_1"]["p95"],
            summary["aggregates"]["local_turbo_k4"]["mean_ensemble_score"],
            summary["latency_ms"]["local_turbo_k4"]["p50"],
            summary["latency_ms"]["local_turbo_k4"]["p95"],
        ),
        flush=True,
    )
    return summary


async def run_server_benchmark(
    dry_wavs: Dict[str, torch.Tensor],
    fx_clap_dir: str | None,
    fx_prior_path: str | None,
    fx_turbo_path: str | None,
    audition_dir: str,
    output_json: str,
    polish_steps: int = 6,
    polish_top_k: int = 2,
    compile_clap: bool = False,
) -> Dict[str, Any]:
    out_wav_dir = Path(audition_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    t_cold = time.perf_counter()
    eng = StudioServerEngine(
        dsp_device="cuda:0",
        fx_clap_dir=fx_clap_dir,
        fx_prior_path=fx_prior_path,
        fx_turbo_path=fx_turbo_path,
        enable_qwen=False,
        local_files_only=True,
        compile_clap=compile_clap,
    )
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    if eng.turbo is None:
        raise RuntimeError("FXTurboNet checkpoint not loaded in StudioServerEngine")

    vram_loaded = {}
    if torch.cuda.is_available():
        for g in range(torch.cuda.device_count()):
            vram_loaded["cuda:%d_alloc_mb" % g] = round(torch.cuda.memory_allocated(g) / (1024 * 1024), 1)
            torch.cuda.reset_peak_memory_stats(g)

    for inst, wav in dry_wavs.items():
        eng.get_dry_features(wav, sr=CLAP_SAMPLE_RATE, capture_id="bench_" + inst)

    for _ in range(2):
        await eng.analyze_async(
            dry_wavs["guitar"],
            "warm vintage tube overdrive",
            capture_id="bench_guitar",
            optimize=True,
            polish_steps=0,
        )
        await eng.analyze_async(
            dry_wavs["guitar"],
            "warm vintage tube overdrive",
            capture_id="bench_guitar",
            optimize=True,
            polish_steps=polish_steps,
            polish_top_k=polish_top_k,
        )
    _sync_device(eng.dsp_device)

    rows: List[Dict[str, Any]] = []
    lat_k32: List[float] = []
    lat_pol: List[float] = []

    for slug, inst, prompt in BENCHMARK_PROMPTS:
        dry = dry_wavs[inst]
        df = eng.get_dry_features(dry, sr=CLAP_SAMPLE_RATE, capture_id="bench_" + inst)

        _sync_device(eng.dsp_device)
        t0 = time.perf_counter()
        res_k32 = await eng.analyze_async(
            audio=dry,
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="bench_" + inst,
            optimize=True,
            polish_steps=0,
        )
        _sync_device(eng.dsp_device)
        k32_ms = (time.perf_counter() - t0) * 1000.0

        _sync_device(eng.dsp_device)
        t0 = time.perf_counter()
        res_pol = await eng.analyze_async(
            audio=dry,
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="bench_" + inst,
            optimize=True,
            polish_steps=polish_steps,
            polish_top_k=polish_top_k,
        )
        _sync_device(eng.dsp_device)
        pol_ms = (time.perf_counter() - t0) * 1000.0

        text_emb = eng.fx_clap.encode_text(prompt, normalize=True)
        eval_res = score_candidates_independent(
            fx_clap=eng.fx_clap,
            dry_audio=df["window"],
            text_emb=text_emb,
            candidates=[
                ("server_k32", res_k32["chain"]),
                ("server_k32_polish", res_pol["chain"]),
            ],
            sr=CLAP_SAMPLE_RATE,
            dry_fx_emb=df["dry_fx_emb"],
            dry_mel=df["dry_mel"],
            dry_corr=df["dry_corr"],
            fast_dsp=False,
            two_stage_mps=False,
        )
        by_src = {c["source"]: c for c in eval_res["candidates"]}

        _save_stereo_wav(
            out_wav_dir / ("%s_server_k32.wav" % slug),
            _render_loudness_matched(dry, res_k32["chain"], eng.dsp_device),
            CLAP_SAMPLE_RATE,
        )
        _save_stereo_wav(
            out_wav_dir / ("%s_server_k32_polish.wav" % slug),
            _render_loudness_matched(dry, res_pol["chain"], eng.dsp_device),
            CLAP_SAMPLE_RATE,
        )

        lat_k32.append(k32_ms)
        lat_pol.append(pol_ms)
        row = {
            "slug": slug,
            "instrument": inst,
            "prompt": prompt,
            "server_turbo_k32": {
                "effects": [s["effect_type"] for s in res_k32["chain"]],
                "chain": res_k32["chain"],
                "fx_clap_cos": by_src["server_k32"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["server_k32"]["vanilla_clap_cos"],
                "sanity_penalty": by_src["server_k32"]["sanity_penalty"],
                "ensemble_score": by_src["server_k32"]["ensemble_score"],
                "latency_ms": k32_ms,
                "source": res_k32["source"],
                "accepted_optimization": bool(res_k32["accepted_optimization"]),
                "engineer_note": res_k32["engineer_note"],
            },
            "server_turbo_k32_polish": {
                "effects": [s["effect_type"] for s in res_pol["chain"]],
                "chain": res_pol["chain"],
                "fx_clap_cos": by_src["server_k32_polish"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["server_k32_polish"]["vanilla_clap_cos"],
                "sanity_penalty": by_src["server_k32_polish"]["sanity_penalty"],
                "ensemble_score": by_src["server_k32_polish"]["ensemble_score"],
                "latency_ms": pol_ms,
                "source": res_pol["source"],
                "accepted_optimization": bool(res_pol["accepted_optimization"]),
                "engineer_note": res_pol["engineer_note"],
            },
        }
        rows.append(row)
        print(
            "[SERVER %s] K32=%.3f (%.1fms, src=%s) | K32+Pol=%.3f (%.1fms, src=%s)"
            % (
                slug,
                row["server_turbo_k32"]["ensemble_score"],
                k32_ms,
                res_k32["source"],
                row["server_turbo_k32_polish"]["ensemble_score"],
                pol_ms,
                res_pol["source"],
            ),
            flush=True,
        )

    df_g = eng.get_dry_features(dry_wavs["guitar"], sr=CLAP_SAMPLE_RATE, capture_id="bench_guitar")
    refine_base = eng.prior.predict_instant(
        eng.fx_clap.encode_text(BENCHMARK_PROMPTS[7][2], normalize=True),
        df_g["dry_vanilla_emb"],
        df_g["dry_stats"],
    )["chain"]
    _sync_device(eng.dsp_device)
    t0 = time.perf_counter()
    refine_res = await eng.analyze_async(
        audio=dry_wavs["guitar"],
        prompt="warmer, less reverb, slightly cleaner",
        sr=CLAP_SAMPLE_RATE,
        mode="refine",
        current_chain=refine_base,
        capture_id="bench_guitar",
        optimize=True,
        polish_steps=0,
    )
    _sync_device(eng.dsp_device)
    refine_ms = (time.perf_counter() - t0) * 1000.0
    _save_stereo_wav(
        out_wav_dir / "refine_server_k32.wav",
        _render_loudness_matched(dry_wavs["guitar"], refine_res["chain"], eng.dsp_device),
        CLAP_SAMPLE_RATE,
    )

    vram_peak = {}
    if torch.cuda.is_available():
        for g in range(torch.cuda.device_count()):
            vram_peak["cuda:%d_peak_mb" % g] = round(torch.cuda.max_memory_allocated(g) / (1024 * 1024), 1)

    def _avg(key: str, field: str) -> float:
        return sum(float(r[key][field]) for r in rows) / max(1, len(rows))

    summary = {
        "mode": "server",
        "dsp_device": str(eng.dsp_device),
        "vanilla_device": str(eng.vanilla_device),
        "cold_load_ms": cold_ms,
        "vram_loaded": vram_loaded,
        "vram_peak": vram_peak,
        "aggregates": {
            mode_k: {
                "mean_fx_clap_cos": _avg(mode_k, "fx_clap_cos"),
                "mean_vanilla_clap_cos": _avg(mode_k, "vanilla_clap_cos"),
                "mean_ensemble_score": _avg(mode_k, "ensemble_score"),
            }
            for mode_k in ("server_turbo_k32", "server_turbo_k32_polish")
        },
        "latency_ms": {
            "server_turbo_k32": {
                "mean": sum(lat_k32) / len(lat_k32),
                "p50": _percentile(lat_k32, 50),
                "p95": _percentile(lat_k32, 95),
            },
            "server_turbo_k32_polish": {
                "mean": sum(lat_pol) / len(lat_pol),
                "p50": _percentile(lat_pol, 50),
                "p95": _percentile(lat_pol, 95),
            },
        },
        "refine_check": {
            "prompt": "warmer, less reverb, slightly cleaner",
            "effects": [s["effect_type"] for s in refine_res["chain"]],
            "engineer_note": refine_res["engineer_note"],
            "latency_ms": refine_ms,
        },
        "rows": rows,
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "SERVER SUMMARY | K32 ens=%.4f (P50=%.1fms P95=%.1fms) | K32+Pol ens=%.4f (P50=%.1fms P95=%.1fms)"
        % (
            summary["aggregates"]["server_turbo_k32"]["mean_ensemble_score"],
            summary["latency_ms"]["server_turbo_k32"]["p50"],
            summary["latency_ms"]["server_turbo_k32"]["p95"],
            summary["aggregates"]["server_turbo_k32_polish"]["mean_ensemble_score"],
            summary["latency_ms"]["server_turbo_k32_polish"]["p50"],
            summary["latency_ms"]["server_turbo_k32_polish"]["p95"],
        ),
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("local", "server"), required=True)
    parser.add_argument("--corpus-manifest", type=str, default=None)
    parser.add_argument("--dry-dir", type=str, default=None)
    parser.add_argument("--fx-clap-dir", type=str, default=None)
    parser.add_argument("--fx-prior-path", type=str, default=None)
    parser.add_argument("--fx-turbo-path", type=str, default=None)
    parser.add_argument("--audition-dir", type=str, default="/tmp/turbo_audition")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--polish-steps", type=int, default=6)
    parser.add_argument("--polish-top-k", type=int, default=2)
    parser.add_argument("--compile-clap", action="store_true")
    args = parser.parse_args()

    dry_wavs = _load_dry_clips(args.corpus_manifest, args.dry_dir)
    if args.mode == "local":
        run_local_benchmark(
            dry_wavs=dry_wavs,
            fx_clap_dir=args.fx_clap_dir,
            fx_prior_path=args.fx_prior_path,
            fx_turbo_path=args.fx_turbo_path,
            audition_dir=args.audition_dir,
            output_json=args.output_json,
        )
    else:
        asyncio.run(
            run_server_benchmark(
                dry_wavs=dry_wavs,
                fx_clap_dir=args.fx_clap_dir,
                fx_prior_path=args.fx_prior_path,
                fx_turbo_path=args.fx_turbo_path,
                audition_dir=args.audition_dir,
                output_json=args.output_json,
                polish_steps=args.polish_steps,
                polish_top_k=args.polish_top_k,
                compile_clap=args.compile_clap,
            )
        )


if __name__ == "__main__":
    main()
