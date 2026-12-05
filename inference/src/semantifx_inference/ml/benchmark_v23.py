import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from ..dsp.chain import render_chain
from ..engine.acceptance import compute_ab_makeup_db, score_candidates_independent
from ..engine.local_engine import LocalEngine
from ..ml.param_codec import chain_distance
from ..server.studio_engine import StudioServerEngine
from .benchmark_v2 import _pick_test_clips
from .clap_frontend import CLAP_SAMPLE_RATE
from .dataset_gen import load_stereo_wav

V23_BENCHMARK_PROMPTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("classic_telephone", "studio", "speech", "vintage narrowband telephone voice"),
    ("classic_cathedral", "studio", "keys", "massive stone gothic cathedral reverb"),
    ("classic_overdrive", "studio", "guitar", "crunchy classic rock tube guitar overdrive"),
    ("classic_punchy_drums", "studio", "drums", "punchy slamming compressed studio drums"),
    ("classic_worn_cassette", "studio", "guitar", "worn warbly 80s analog cassette tape with hiss"),
    ("classic_bright_airy", "studio", "speech", "bright airy modern studio vocal sheen"),
    ("creative_8bit_arcade", "creative", "drums", "8-bit arcade video game bitcrusher crunch"),
    ("creative_alien_shifter", "creative", "guitar", "alien sci-fi Bode frequency shifter transmission"),
    ("creative_bell_tunnel", "creative", "drums", "ringing metallic bell resonator inside a cavern tunnel"),
    ("creative_helicopter_dub", "creative", "keys", "stuttering helicopter tremolo chop feeding dub tape echo"),
    ("creative_reverb_fuzz", "creative", "guitar", "massive shoegaze cathedral reverb slammed into heavy fuzz distortion"),
    ("creative_formant_shimmer", "creative", "speech", "talking vocal formant resonator with ethereal upward frequency shimmer"),
)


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


def run_local_v23_benchmark(
    dry_wavs: Dict[str, torch.Tensor],
    fx_clap_dir: str | None,
    fx_prior_path: str | None,
    fx_turbo_path: str | None,
    audition_dir: str,
    output_json: str,
    polish_steps: int = 6,
) -> Dict[str, Any]:
    out_wav_dir = Path(audition_dir)
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    t_cold = time.perf_counter()
    eng = LocalEngine(
        fx_clap_dir=fx_clap_dir,
        fx_prior_path=fx_prior_path,
        fx_turbo_path=fx_turbo_path,
        local_files_only=True,
    )
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    for inst, wav in dry_wavs.items():
        eng.get_dry_features(wav, sr=CLAP_SAMPLE_RATE, capture_id="v23_" + inst)

    for _ in range(2):
        eng.analyze(dry_wavs["guitar"], "warm vintage tube overdrive", capture_id="v23_guitar", optimize=False, deep_polish=False)
        eng.analyze(dry_wavs["guitar"], "warm vintage tube overdrive", capture_id="v23_guitar", optimize=True, deep_polish=False)
        eng.analyze(dry_wavs["guitar"], "warm vintage tube overdrive", capture_id="v23_guitar", optimize=True, deep_polish=True, polish_steps=polish_steps)
    _sync_device(eng.device)

    rows: List[Dict[str, Any]] = []
    lat_t1: List[float] = []
    lat_k4: List[float] = []
    lat_dp: List[float] = []

    for slug, cat, inst, prompt in V23_BENCHMARK_PROMPTS:
        dry = dry_wavs[inst]
        df = eng.get_dry_features(dry, sr=CLAP_SAMPLE_RATE, capture_id="v23_" + inst)

        _sync_device(eng.device)
        t0 = time.perf_counter()
        res_t1 = eng.analyze(dry, prompt, sr=CLAP_SAMPLE_RATE, capture_id="v23_" + inst, optimize=False, deep_polish=False)
        _sync_device(eng.device)
        t1_ms = (time.perf_counter() - t0) * 1000.0

        _sync_device(eng.device)
        t0 = time.perf_counter()
        res_k4 = eng.analyze(dry, prompt, sr=CLAP_SAMPLE_RATE, capture_id="v23_" + inst, optimize=True, deep_polish=False)
        _sync_device(eng.device)
        k4_ms = (time.perf_counter() - t0) * 1000.0

        _sync_device(eng.device)
        t0 = time.perf_counter()
        res_dp = eng.analyze(
            dry,
            prompt,
            sr=CLAP_SAMPLE_RATE,
            capture_id="v23_" + inst,
            optimize=True,
            deep_polish=True,
            polish_steps=polish_steps,
        )
        _sync_device(eng.device)
        dp_ms = (time.perf_counter() - t0) * 1000.0

        text_emb = eng.fx_clap.encode_text(prompt, normalize=True)
        eval_res = score_candidates_independent(
            fx_clap=eng.fx_clap,
            dry_audio=df["window"],
            text_emb=text_emb,
            candidates=[
                ("turbo_1", res_t1["chain"]),
                ("turbo_k4", res_k4["chain"]),
                ("deep_polish", res_dp["chain"]),
            ],
            sr=CLAP_SAMPLE_RATE,
            dry_fx_emb=df["dry_fx_emb"],
            dry_mel=df["dry_mel"],
            dry_corr=df["dry_corr"],
            fast_dsp=False,
            two_stage_mps=False,
        )
        by_src = {c["source"]: c for c in eval_res["candidates"]}
        lat_t1.append(t1_ms)
        lat_k4.append(k4_ms)
        lat_dp.append(dp_ms)

        row = {
            "slug": slug,
            "category": cat,
            "instrument": inst,
            "prompt": prompt,
            "local_turbo_1": {
                "effects": [s["effect_type"] for s in res_t1["chain"]],
                "chain": res_t1["chain"],
                "fx_clap_cos": by_src["turbo_1"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["turbo_1"]["vanilla_clap_cos"],
                "ensemble_score": by_src["turbo_1"]["ensemble_score"],
                "sanity_penalty": by_src["turbo_1"]["sanity_penalty"],
                "latency_ms": t1_ms,
            },
            "local_turbo_k4": {
                "effects": [s["effect_type"] for s in res_k4["chain"]],
                "chain": res_k4["chain"],
                "fx_clap_cos": by_src["turbo_k4"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["turbo_k4"]["vanilla_clap_cos"],
                "ensemble_score": by_src["turbo_k4"]["ensemble_score"],
                "sanity_penalty": by_src["turbo_k4"]["sanity_penalty"],
                "latency_ms": k4_ms,
            },
            "local_deep_polish": {
                "effects": [s["effect_type"] for s in res_dp["chain"]],
                "chain": res_dp["chain"],
                "fx_clap_cos": by_src["deep_polish"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["deep_polish"]["vanilla_clap_cos"],
                "ensemble_score": by_src["deep_polish"]["ensemble_score"],
                "sanity_penalty": by_src["deep_polish"]["sanity_penalty"],
                "deep_polished": bool(res_dp["scores"].get("deep_polished", False)),
                "latency_ms": dp_ms,
                "engineer_note": res_dp["engineer_note"],
            },
        }
        rows.append(row)
        print(
            "[LOCAL %s] T1=%.3f (%.1fms) | K4=%.3f (%.1fms) | DP=%.3f (%.1fms) | fx=%s"
            % (
                slug,
                row["local_turbo_1"]["ensemble_score"],
                t1_ms,
                row["local_turbo_k4"]["ensemble_score"],
                k4_ms,
                row["local_deep_polish"]["ensemble_score"],
                dp_ms,
                "->".join(row["local_deep_polish"]["effects"]),
            ),
            flush=True,
        )

    audition_specs = [
        ("01_8bit_arcade_drums.wav", "drums", "8-bit arcade video game bitcrusher crunch", 0.0, []),
        ("02_alien_sci_fi_guitar.wav", "guitar", "alien sci-fi Bode frequency shifter transmission", 0.0, []),
        ("03_metallic_bell_tunnel_drums.wav", "drums", "ringing metallic bell resonator inside a cavern tunnel", 0.0, []),
        ("04_haunted_melting_piano_wild.wav", "keys", "haunted melting warped ghost piano", 1.0, []),
        ("05_cassette_faithful_take1.wav", "guitar", "worn warbly 80s analog cassette tape with hiss", 0.0, []),
    ]
    audition_meta: Dict[str, Any] = {}
    take1_chain: List[Dict[str, Any]] = []
    for fname, inst, prompt, exp_v, avoid_c in audition_specs:
        res_a = eng.analyze(
            dry_wavs[inst],
            prompt,
            sr=CLAP_SAMPLE_RATE,
            capture_id="v23_" + inst,
            optimize=True,
            explore=exp_v,
            deep_polish=True,
            polish_steps=polish_steps,
            avoid_chains=avoid_c,
        )
        wav_out = _render_loudness_matched(dry_wavs[inst], res_a["chain"], eng.device)
        _save_stereo_wav(out_wav_dir / fname, wav_out, CLAP_SAMPLE_RATE)
        if fname == "05_cassette_faithful_take1.wav":
            take1_chain = res_a["chain"]
        audition_meta[fname] = {
            "instrument": inst,
            "prompt": prompt,
            "explore": exp_v,
            "effects": [s["effect_type"] for s in res_a["chain"]],
            "engineer_note": res_a["engineer_note"],
            "ensemble_score": res_a["scores"].get("ensemble_score"),
            "latency_ms": res_a["latency_ms"],
        }

    res_vary = eng.analyze(
        dry_wavs["guitar"],
        "worn warbly 80s analog cassette tape with hiss",
        sr=CLAP_SAMPLE_RATE,
        capture_id="v23_guitar",
        optimize=True,
        explore=0.5,
        deep_polish=True,
        polish_steps=polish_steps,
        avoid_chains=[take1_chain],
    )
    vary_wav = _render_loudness_matched(dry_wavs["guitar"], res_vary["chain"], eng.device)
    _save_stereo_wav(out_wav_dir / "06_cassette_creative_vary_take2.wav", vary_wav, CLAP_SAMPLE_RATE)
    vary_dist = chain_distance(take1_chain, res_vary["chain"])
    audition_meta["06_cassette_creative_vary_take2.wav"] = {
        "instrument": "guitar",
        "prompt": "worn warbly 80s analog cassette tape with hiss",
        "explore": 0.5,
        "effects": [s["effect_type"] for s in res_vary["chain"]],
        "engineer_note": res_vary["engineer_note"],
        "ensemble_score": res_vary["scores"].get("ensemble_score"),
        "distance_from_take1": vary_dist,
        "latency_ms": res_vary["latency_ms"],
    }

    def _agg(sub_rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, float]:
        return {
            "mean_fx_clap_cos": sum(float(r[key]["fx_clap_cos"]) for r in sub_rows) / max(1, len(sub_rows)),
            "mean_vanilla_clap_cos": sum(float(r[key]["vanilla_clap_cos"]) for r in sub_rows) / max(1, len(sub_rows)),
            "mean_ensemble_score": sum(float(r[key]["ensemble_score"]) for r in sub_rows) / max(1, len(sub_rows)),
        }

    studio_rows = [r for r in rows if r["category"] == "studio"]
    creative_rows = [r for r in rows if r["category"] == "creative"]

    summary = {
        "mode": "local",
        "device": str(eng.device),
        "cold_load_ms": cold_ms,
        "aggregates_all": {k: _agg(rows, k) for k in ("local_turbo_1", "local_turbo_k4", "local_deep_polish")},
        "aggregates_studio": {k: _agg(studio_rows, k) for k in ("local_turbo_1", "local_turbo_k4", "local_deep_polish")},
        "aggregates_creative": {k: _agg(creative_rows, k) for k in ("local_turbo_1", "local_turbo_k4", "local_deep_polish")},
        "latency_ms": {
            "local_turbo_1": {"mean": sum(lat_t1) / len(lat_t1), "p50": _percentile(lat_t1, 50), "p95": _percentile(lat_t1, 95)},
            "local_turbo_k4": {"mean": sum(lat_k4) / len(lat_k4), "p50": _percentile(lat_k4, 50), "p95": _percentile(lat_k4, 95)},
            "local_deep_polish": {"mean": sum(lat_dp) / len(lat_dp), "p50": _percentile(lat_dp, 50), "p95": _percentile(lat_dp, 95)},
        },
        "audition_wavs": audition_meta,
        "rows": rows,
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "LOCAL v2.3 SUMMARY | T1=%.4f (P50=%.1fms) | K4=%.4f (P50=%.1fms) | DP=%.4f (P50=%.1fms P95=%.1fms) | Vary dist=%.3f"
        % (
            summary["aggregates_all"]["local_turbo_1"]["mean_ensemble_score"],
            summary["latency_ms"]["local_turbo_1"]["p50"],
            summary["aggregates_all"]["local_turbo_k4"]["mean_ensemble_score"],
            summary["latency_ms"]["local_turbo_k4"]["p50"],
            summary["aggregates_all"]["local_deep_polish"]["mean_ensemble_score"],
            summary["latency_ms"]["local_deep_polish"]["p50"],
            summary["latency_ms"]["local_deep_polish"]["p95"],
            vary_dist,
        ),
        flush=True,
    )
    return summary


async def run_server_v23_benchmark(
    dry_wavs: Dict[str, torch.Tensor],
    fx_clap_dir: str | None,
    fx_prior_path: str | None,
    fx_turbo_path: str | None,
    output_json: str,
    polish_steps: int = 6,
    polish_top_k: int = 2,
) -> Dict[str, Any]:
    t_cold = time.perf_counter()
    eng = StudioServerEngine(
        dsp_device="cuda:0",
        fx_clap_dir=fx_clap_dir,
        fx_prior_path=fx_prior_path,
        fx_turbo_path=fx_turbo_path,
        enable_qwen=False,
        local_files_only=True,
    )
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    for inst, wav in dry_wavs.items():
        eng.get_dry_features(wav, sr=CLAP_SAMPLE_RATE, capture_id="v23_" + inst)

    for _ in range(2):
        await eng.analyze_async(dry_wavs["guitar"], "warm vintage tube overdrive", capture_id="v23_guitar", optimize=True, polish_steps=0)
        await eng.analyze_async(dry_wavs["guitar"], "warm vintage tube overdrive", capture_id="v23_guitar", optimize=True, polish_steps=polish_steps, polish_top_k=polish_top_k)
    _sync_device(eng.dsp_device)

    rows: List[Dict[str, Any]] = []
    lat_k32: List[float] = []
    lat_pol: List[float] = []

    for slug, cat, inst, prompt in V23_BENCHMARK_PROMPTS:
        dry = dry_wavs[inst]
        df = eng.get_dry_features(dry, sr=CLAP_SAMPLE_RATE, capture_id="v23_" + inst)

        _sync_device(eng.dsp_device)
        t0 = time.perf_counter()
        res_k32 = await eng.analyze_async(dry, prompt, sr=CLAP_SAMPLE_RATE, capture_id="v23_" + inst, optimize=True, polish_steps=0)
        _sync_device(eng.dsp_device)
        k32_ms = (time.perf_counter() - t0) * 1000.0

        _sync_device(eng.dsp_device)
        t0 = time.perf_counter()
        res_pol = await eng.analyze_async(
            dry,
            prompt,
            sr=CLAP_SAMPLE_RATE,
            capture_id="v23_" + inst,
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
        lat_k32.append(k32_ms)
        lat_pol.append(pol_ms)

        row = {
            "slug": slug,
            "category": cat,
            "instrument": inst,
            "prompt": prompt,
            "server_turbo_k32": {
                "effects": [s["effect_type"] for s in res_k32["chain"]],
                "chain": res_k32["chain"],
                "fx_clap_cos": by_src["server_k32"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["server_k32"]["vanilla_clap_cos"],
                "ensemble_score": by_src["server_k32"]["ensemble_score"],
                "sanity_penalty": by_src["server_k32"]["sanity_penalty"],
                "latency_ms": k32_ms,
            },
            "server_turbo_k32_polish": {
                "effects": [s["effect_type"] for s in res_pol["chain"]],
                "chain": res_pol["chain"],
                "fx_clap_cos": by_src["server_k32_polish"]["fx_clap_cos"],
                "vanilla_clap_cos": by_src["server_k32_polish"]["vanilla_clap_cos"],
                "ensemble_score": by_src["server_k32_polish"]["ensemble_score"],
                "sanity_penalty": by_src["server_k32_polish"]["sanity_penalty"],
                "latency_ms": pol_ms,
            },
        }
        rows.append(row)
        print(
            "[SERVER %s] K32=%.3f (%.1fms) | K32+Pol=%.3f (%.1fms) | fx=%s"
            % (
                slug,
                row["server_turbo_k32"]["ensemble_score"],
                k32_ms,
                row["server_turbo_k32_polish"]["ensemble_score"],
                pol_ms,
                "->".join(row["server_turbo_k32_polish"]["effects"]),
            ),
            flush=True,
        )

    def _agg(sub_rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, float]:
        return {
            "mean_fx_clap_cos": sum(float(r[key]["fx_clap_cos"]) for r in sub_rows) / max(1, len(sub_rows)),
            "mean_vanilla_clap_cos": sum(float(r[key]["vanilla_clap_cos"]) for r in sub_rows) / max(1, len(sub_rows)),
            "mean_ensemble_score": sum(float(r[key]["ensemble_score"]) for r in sub_rows) / max(1, len(sub_rows)),
        }

    studio_rows = [r for r in rows if r["category"] == "studio"]
    creative_rows = [r for r in rows if r["category"] == "creative"]

    summary = {
        "mode": "server",
        "dsp_device": str(eng.dsp_device),
        "vanilla_device": str(eng.vanilla_device),
        "cold_load_ms": cold_ms,
        "aggregates_all": {k: _agg(rows, k) for k in ("server_turbo_k32", "server_turbo_k32_polish")},
        "aggregates_studio": {k: _agg(studio_rows, k) for k in ("server_turbo_k32", "server_turbo_k32_polish")},
        "aggregates_creative": {k: _agg(creative_rows, k) for k in ("server_turbo_k32", "server_turbo_k32_polish")},
        "latency_ms": {
            "server_turbo_k32": {"mean": sum(lat_k32) / len(lat_k32), "p50": _percentile(lat_k32, 50), "p95": _percentile(lat_k32, 95)},
            "server_turbo_k32_polish": {"mean": sum(lat_pol) / len(lat_pol), "p50": _percentile(lat_pol, 50), "p95": _percentile(lat_pol, 95)},
        },
        "rows": rows,
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "SERVER v2.3 SUMMARY | K32=%.4f (P50=%.1fms) | K32+Pol=%.4f (P50=%.1fms P95=%.1fms)"
        % (
            summary["aggregates_all"]["server_turbo_k32"]["mean_ensemble_score"],
            summary["latency_ms"]["server_turbo_k32"]["p50"],
            summary["aggregates_all"]["server_turbo_k32_polish"]["mean_ensemble_score"],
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
    parser.add_argument("--audition-dir", type=str, default="/tmp/v23_ml_audition")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--polish-steps", type=int, default=6)
    parser.add_argument("--polish-top-k", type=int, default=2)
    args = parser.parse_args()

    dry_wavs = _load_dry_clips(args.corpus_manifest, args.dry_dir)
    if args.mode == "local":
        run_local_v23_benchmark(
            dry_wavs=dry_wavs,
            fx_clap_dir=args.fx_clap_dir,
            fx_prior_path=args.fx_prior_path,
            fx_turbo_path=args.fx_turbo_path,
            audition_dir=args.audition_dir,
            output_json=args.output_json,
            polish_steps=args.polish_steps,
        )
    else:
        asyncio.run(
            run_server_v23_benchmark(
                dry_wavs=dry_wavs,
                fx_clap_dir=args.fx_clap_dir,
                fx_prior_path=args.fx_prior_path,
                fx_turbo_path=args.fx_turbo_path,
                output_json=args.output_json,
                polish_steps=args.polish_steps,
                polish_top_k=args.polish_top_k,
            )
        )


if __name__ == "__main__":
    main()
