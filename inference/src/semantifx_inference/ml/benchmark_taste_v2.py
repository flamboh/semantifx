import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch

from ..dsp.chain import PARAM_SPECS, render_chain
from ..engine.acceptance import acoustic_sanity_penalty, score_candidates_independent
from ..engine.local_engine import LocalEngine
from .clap_frontend import CLAP_SAMPLE_RATE
from .dataset_gen import load_stereo_wav
from .param_codec import normalize_chain_params, normalize_scalar
from .taste_store import FeedbackContextCache, TasteStore
from .train_taste_dpo import train_taste_adapter

TRAIN_PERSONA_PROMPTS: Tuple[Tuple[str, str], ...] = (
    ("guitar", "warm vintage tape guitar with lush hall"),
    ("guitar", "crunchy tube amp overdrive and room reverb"),
    ("guitar", "smoky blues guitar drive with plate space"),
    ("guitar", "analog console guitar warmth and dark room"),
    ("guitar", "saturated indie rock guitar in a small club"),
    ("guitar", "gritty lo-fi guitar crunch with ambient tail"),
    ("guitar", "overdriven rock guitar lead with warm reverb"),
    ("guitar", "fuzzy psychedelic guitar with deep hall"),
    ("guitar", "vintage tube breakup guitar with springy space"),
    ("guitar", "thick harmonic guitar drive and studio room"),
    ("guitar", "warm cassette guitar tone with soft hall"),
    ("guitar", "rich driven acoustic guitar in a wooden room"),
    ("guitar", "analog overdrive guitar riff with plate verb"),
    ("guitar", "saturated shoegaze guitar wash"),
    ("guitar", "bluesy amp crunch guitar with chamber reverb"),
    ("guitar", "classic rock rhythm guitar overdrive and room"),
    ("drums", "punchy saturated drums in a live room"),
    ("drums", "warm tape drum bus glue with studio reverb"),
    ("drums", "crunchy vintage drum kit with room ambience"),
    ("drums", "analog console drum saturation and hall"),
    ("drums", "gritty hip hop drums with warm plate"),
    ("drums", "driven rock drums in a wooden studio"),
    ("drums", "lo-fi tape compressed drums with room tail"),
    ("drums", "saturated breakbeat drums with chamber reverb"),
    ("drums", "warm tube drum buss punch and air"),
    ("drums", "vintage soul drums with cozy room space"),
    ("drums", "fat overdrive drums with short reverb"),
    ("drums", "analog tape drums with rich harmonic warmth"),
    ("drums", "crisp driven snare and roomy kit"),
    ("drums", "heavy saturated rock drum bus with hall"),
    ("drums", "warm vinyl drum kit with soft ambience"),
    ("drums", "pushed preamp drums in a resonant studio"),
    ("piano", "warm tape electric piano with concert hall"),
    ("piano", "vintage tube piano warmth and plate reverb"),
    ("piano", "intimate dusty lo-fi piano in a warm room"),
    ("piano", "saturated analog keys with lush ambience"),
    ("piano", "felt piano with gentle tape drive and hall"),
    ("piano", "soulful Rhodes warmth with cozy chamber"),
    ("piano", "rich overdriven keys with dark cathedral"),
    ("piano", "nostalgic worn tape piano with dreamy space"),
    ("piano", "analog console upright piano with studio room"),
    ("piano", "warm harmonic keys with shimmering hall"),
    ("piano", "soft saturated jazz piano in a club"),
    ("piano", "vintage broadcast piano warmth and room"),
    ("piano", "driven neo-soul keys with plate ambience"),
    ("piano", "warm mellow keys with mellow room tail"),
    ("piano", "thick tape saturated piano chords with hall"),
    ("piano", "lo-fi bedroom piano with cozy reverb"),
)

TRAIN_AS_IS_PROMPTS: Tuple[Tuple[str, str], ...] = (
    ("guitar", "clean stereo chorus shimmer"),
    ("guitar", "tight rhythmic ping pong delay"),
    ("guitar", "crisp telephone radio bandpass"),
    ("guitar", "clean compressed funk rhythm guitar"),
    ("drums", "tight high-pass filtered drum loop"),
    ("drums", "snappy clean parallel drum compression"),
    ("drums", "dub slapback echo on drums"),
    ("drums", "clean narrow bandpass percussion"),
    ("piano", "clean wide chorus modulation keys"),
    ("piano", "subtle rhythmic stereo echo piano"),
    ("piano", "clean high-passed radio piano"),
    ("piano", "tight gentle dynamic leveling piano"),
)

HELD_OUT_PERSONA_PROMPTS: Tuple[Tuple[str, str, str], ...] = (
    ("ho_warm_tube_guitar", "guitar", "warm tube saturation guitar with concert hall"),
    ("ho_tape_drive_guitar", "guitar", "vintage tape drive guitar with studio reverb"),
    ("ho_crunch_room_guitar", "guitar", "overdriven classic guitar with plate space"),
    ("ho_lofi_amb_guitar", "guitar", "dusty lo-fi driven guitar in a cozy chamber"),
    ("ho_sat_live_drums", "drums", "warm analog saturated drums in a live hall"),
    ("ho_tape_glue_drums", "drums", "vintage tape drum saturation with room verb"),
    ("ho_crunch_kit_drums", "drums", "driven indie rock drums with studio ambience"),
    ("ho_preamp_drums", "drums", "hot console preamp drums with chamber tail"),
    ("ho_warm_hall_piano", "piano", "warm analog tape piano in a wide hall"),
    ("ho_vintage_keys_verb", "piano", "saturated vintage keys with lush plate reverb"),
    ("ho_dusty_room_piano", "piano", "intimate warm driven piano in a wooden room"),
    ("ho_soul_keys_space", "piano", "rich tube harmonic piano with ambient space"),
)

HELD_OUT_UNRELATED_PROMPTS: Tuple[Tuple[str, str, str], ...] = (
    ("ho_unrel_chorus_gtr", "guitar", "clean dreamy stereo chorus modulation"),
    ("ho_unrel_delay_gtr", "guitar", "crisp rhythmic stereo ping pong echo"),
    ("ho_unrel_phone_drums", "drums", "narrow telephone filter effect"),
    ("ho_unrel_comp_drums", "drums", "clean punchy dynamic compression"),
    ("ho_unrel_mod_piano", "piano", "clean gentle vibrato chorus keys"),
    ("ho_unrel_dub_piano", "piano", "clean dotted eighth stereo delay"),
)

PERSONA_KEYS: Tuple[Tuple[str, str], ...] = (
    ("saturation", "drive_db"),
    ("saturation", "tone_hz"),
    ("reverb", "mix"),
    ("reverb", "decay_s"),
    ("eq", "high_shelf_gain_db"),
)


def apply_user_persona_edit(chain: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    edited = copy.deepcopy([dict(slot) for slot in chain])
    for slot in edited:
        if slot.get("bypassed", False):
            continue
        eff = slot["effect_type"]
        params = dict(slot.get("parameters", {}))
        if eff == "saturation":
            cur_drive = float(params.get("drive_db", 12.0))
            cur_tone = float(params.get("tone_hz", 12000.0))
            params["drive_db"] = min(28.0, max(0.0, cur_drive + 6.5))
            params["tone_hz"] = max(1600.0, min(18000.0, cur_tone * 0.52))
        elif eff == "reverb":
            cur_mix = float(params.get("mix", 0.3))
            cur_decay = float(params.get("decay_s", 1.6))
            params["mix"] = max(0.04, min(1.0, cur_mix * 0.55))
            params["decay_s"] = max(0.25, min(4.5, cur_decay * 0.60))
        elif eff == "eq":
            cur_hs = float(params.get("high_shelf_gain_db", 0.0))
            cur_ls = float(params.get("low_shelf_gain_db", 0.0))
            params["high_shelf_gain_db"] = max(-12.0, min(12.0, cur_hs - 2.2))
            params["low_shelf_gain_db"] = max(-12.0, min(12.0, cur_ls + 1.4))
        slot["parameters"] = params
    return normalize_chain_params(edited)


def _get_first_active_param(chain: Sequence[Mapping[str, Any]], eff: str, pname: str) -> float | None:
    for slot in chain:
        if slot.get("bypassed", False):
            continue
        if slot["effect_type"] == eff:
            params = slot.get("parameters", {})
            if pname in params:
                return float(params[pname])
    return None


def _persona_norm_distance(chain: Sequence[Mapping[str, Any]], target: Sequence[Mapping[str, Any]]) -> float | None:
    sq = 0.0
    count = 0
    for eff, pname in PERSONA_KEYS:
        v_c = _get_first_active_param(chain, eff, pname)
        v_t = _get_first_active_param(target, eff, pname)
        if v_c is None or v_t is None:
            continue
        spec = PARAM_SPECS[eff][pname]
        uc = normalize_scalar(v_c, spec)
        ut = normalize_scalar(v_t, spec)
        sq += (uc - ut) ** 2
        count += 1
    if count == 0:
        return None
    return float(math.sqrt(sq / float(count)))


def _all_shared_param_drift(chain_a: Sequence[Mapping[str, Any]], chain_b: Sequence[Mapping[str, Any]]) -> float:
    sq = 0.0
    count = 0
    map_a = {s["effect_type"]: s for s in chain_a if not s.get("bypassed", False)}
    map_b = {s["effect_type"]: s for s in chain_b if not s.get("bypassed", False)}
    for eff in set(map_a.keys()).intersection(map_b.keys()):
        pa = map_a[eff].get("parameters", {})
        pb = map_b[eff].get("parameters", {})
        for pname, spec in PARAM_SPECS[eff].items():
            if not spec["clap_optimizable"]:
                continue
            ua = normalize_scalar(float(pa.get(pname, spec["default"])), spec)
            ub = normalize_scalar(float(pb.get(pname, spec["default"])), spec)
            sq += (ub - ua) ** 2
            count += 1
    if count == 0:
        return 0.0
    return float(math.sqrt(sq / float(count)))


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.array(vals, dtype=float), q))


def load_benchmark_loops(loops_dir: Path) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for inst in ("guitar", "drums", "piano"):
        p = loops_dir / ("dry_%s.wav" % inst)
        if not p.exists():
            raise FileNotFoundError("Missing dry loop: %s" % p)
        out[inst] = load_stereo_wav(str(p), expected_sr=CLAP_SAMPLE_RATE)
    return out


def run_benchmark(
    loops_dir: Path,
    fx_clap_dir: str | None,
    fx_prior_path: str | None,
    fx_turbo_path: str | None,
    work_dir: Path,
    output_json: Path,
    epochs: int = 90,
) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    dry_wavs = load_benchmark_loops(loops_dir)

    eng = LocalEngine(
        fx_clap_dir=fx_clap_dir,
        fx_prior_path=fx_prior_path,
        fx_turbo_path=fx_turbo_path,
        local_files_only=True,
        load_personal_taste=False,
    )
    if eng.turbo is None:
        raise RuntimeError("FXTurboNet checkpoint is required for taste benchmark")

    for inst, wav in dry_wavs.items():
        eng.get_dry_features(wav, sr=CLAP_SAMPLE_RATE, capture_id="taste_bench_" + inst)

    log_path = work_dir / "taste_log.jsonl"
    adapter_path = work_dir / "personal_taste_adapter.pt"
    if log_path.exists():
        log_path.unlink()
    if adapter_path.exists():
        adapter_path.unlink()

    store = TasteStore(log_path=log_path, adapter_path=adapter_path)
    fb_cache = FeedbackContextCache(capacity=128)

    for idx, (inst, prompt) in enumerate(TRAIN_PERSONA_PROMPTS):
        res = eng.analyze(
            audio=dry_wavs[inst],
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="taste_bench_" + inst,
            optimize=True,
            k_candidates=4,
            include_taste_context=True,
        )
        tok = fb_cache.issue(res["taste_context"])
        ctx, _reason = fb_cache.consume(tok, "settled_edit")
        settled = apply_user_persona_edit(res["chain"])
        store.append(
            {
                **ctx,
                "feedback_token": tok,
                "request_id": "train-edit-%d" % idx,
                "settled_chain": settled,
                "signal_type": "settled_edit",
                "dwell_s": 24.0,
            }
        )

    for idx, (inst, prompt) in enumerate(TRAIN_AS_IS_PROMPTS):
        res = eng.analyze(
            audio=dry_wavs[inst],
            prompt=prompt,
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="taste_bench_" + inst,
            optimize=True,
            k_candidates=4,
            include_taste_context=True,
        )
        tok = fb_cache.issue(res["taste_context"])
        ctx, _reason = fb_cache.consume(tok, "accepted_as_is")
        store.append(
            {
                **ctx,
                "feedback_token": tok,
                "request_id": "train-asis-%d" % idx,
                "settled_chain": res["chain"],
                "signal_type": "accepted_as_is",
                "dwell_s": 22.0,
            }
        )

    store_stats = store.stats()
    log_bytes = log_path.stat().st_size if log_path.exists() else 0

    for _ in range(2):
        eng.analyze(dry_wavs["guitar"], "warm tube saturation guitar", capture_id="taste_bench_guitar", optimize=False, include_taste_context=True)
        eng.analyze(dry_wavs["guitar"], "warm tube saturation guitar", capture_id="taste_bench_guitar", optimize=True, k_candidates=4, include_taste_context=True)
    _sync_device(eng.device)

    def _eval_suite(label: str, prompts: Sequence[Tuple[str, str, str]]) -> Dict[str, Any]:
        t1_rows: List[Dict[str, Any]] = []
        k4_rows: List[Dict[str, Any]] = []
        lat_t1: List[float] = []
        lat_k4: List[float] = []
        for slug, inst, prompt in prompts:
            dry = dry_wavs[inst]
            df = eng.get_dry_features(dry, sr=CLAP_SAMPLE_RATE, capture_id="taste_bench_" + inst)
            text_emb = eng.fx_clap.encode_text(prompt, normalize=True)

            _sync_device(eng.device)
            t0 = time.perf_counter()
            res_t1 = eng.analyze(
                audio=dry,
                prompt=prompt,
                sr=CLAP_SAMPLE_RATE,
                mode="shape",
                capture_id="taste_bench_" + inst,
                optimize=False,
                k_candidates=4,
                include_taste_context=True,
            )
            _ = fb_cache.issue(res_t1["taste_context"])
            _sync_device(eng.device)
            lat_t1.append((time.perf_counter() - t0) * 1000.0)

            _sync_device(eng.device)
            t0 = time.perf_counter()
            res_k4 = eng.analyze(
                audio=dry,
                prompt=prompt,
                sr=CLAP_SAMPLE_RATE,
                mode="shape",
                capture_id="taste_bench_" + inst,
                optimize=True,
                k_candidates=4,
                include_taste_context=True,
            )
            _ = fb_cache.issue(res_k4["taste_context"])
            _sync_device(eng.device)
            lat_k4.append((time.perf_counter() - t0) * 1000.0)

            sc = score_candidates_independent(
                fx_clap=eng.fx_clap,
                dry_audio=df["window"],
                text_emb=text_emb,
                candidates=[("t1", res_t1["chain"]), ("k4", res_k4["chain"])],
                sr=CLAP_SAMPLE_RATE,
                dry_fx_emb=df["dry_fx_emb"],
                dry_mel=df["dry_mel"],
                dry_corr=df["dry_corr"],
                fast_dsp=False,
                two_stage_mps=False,
                peak_limit=0.99,
            )
            by_src = {c["source"]: c for c in sc["candidates"]}
            with torch.no_grad():
                wet_t1 = render_chain(df["window"], CLAP_SAMPLE_RATE, res_t1["chain"], fast=False)
                wet_k4 = render_chain(df["window"], CLAP_SAMPLE_RATE, res_k4["chain"], fast=False)
                pen_t1, iss_t1 = acoustic_sanity_penalty(df["window"], wet_t1, sr=CLAP_SAMPLE_RATE, dry_corr=df["dry_corr"], peak_limit=0.99)
                pen_k4, iss_k4 = acoustic_sanity_penalty(df["window"], wet_k4, sr=CLAP_SAMPLE_RATE, dry_corr=df["dry_corr"], peak_limit=0.99)

            t1_rows.append(
                {
                    "slug": slug,
                    "inst": inst,
                    "prompt": prompt,
                    "chain": res_t1["chain"],
                    "source": res_t1["source"],
                    "ensemble_score": float(by_src["t1"]["ensemble_score"]),
                    "fx_clap_cos": float(by_src["t1"]["fx_clap_cos"]),
                    "vanilla_clap_cos": float(by_src["t1"]["vanilla_clap_cos"]),
                    "sanity_penalty": float(pen_t1),
                    "sanity_issues": iss_t1,
                }
            )
            k4_rows.append(
                {
                    "slug": slug,
                    "inst": inst,
                    "prompt": prompt,
                    "chain": res_k4["chain"],
                    "source": res_k4["source"],
                    "ensemble_score": float(by_src["k4"]["ensemble_score"]),
                    "fx_clap_cos": float(by_src["k4"]["fx_clap_cos"]),
                    "vanilla_clap_cos": float(by_src["k4"]["vanilla_clap_cos"]),
                    "sanity_penalty": float(pen_k4),
                    "sanity_issues": iss_k4,
                }
            )
        return {
            "label": label,
            "t1_rows": t1_rows,
            "k4_rows": k4_rows,
            "lat_t1_p50_ms": _percentile(lat_t1, 50),
            "lat_t1_p95_ms": _percentile(lat_t1, 95),
            "lat_k4_p50_ms": _percentile(lat_k4, 50),
            "lat_k4_p95_ms": _percentile(lat_k4, 95),
        }

    base_persona = _eval_suite("base_persona", HELD_OUT_PERSONA_PROMPTS)
    base_unrelated = _eval_suite("base_unrelated", HELD_OUT_UNRELATED_PROMPTS)

    records = store.read_all()
    train_res = train_taste_adapter(
        turbo=eng.turbo,
        records=records,
        output_path=adapter_path,
        device="cpu",
        rank=32,
        epochs=epochs,
        batch_size=16,
        lr=4e-3,
        enable_dsp_sanity=True,
        sanity_every=10,
        sanity_batch_size=2,
        attach_to_turbo=True,
    )
    if not train_res.get("trained"):
        raise RuntimeError("Personal taste adapter training failed: %s" % train_res)

    loaded_ok = eng.turbo.load_taste_adapter(adapter_path, strength=1.0, verify_fingerprint=True)
    if not loaded_ok:
        raise RuntimeError("Saved adapter failed weights_only=True reload verification")

    adapted_persona = _eval_suite("adapted_persona", HELD_OUT_PERSONA_PROMPTS)
    adapted_unrelated = _eval_suite("adapted_unrelated", HELD_OUT_UNRELATED_PROMPTS)

    def _compare_mode(base_rows: Sequence[Mapping[str, Any]], adp_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        wins = 0
        total_eval = 0
        base_dists: List[float] = []
        adp_dists: List[float] = []
        deltas: Dict[str, List[float]] = {
            "saturation.drive_db": [],
            "saturation.tone_hz": [],
            "reverb.mix": [],
            "reverb.decay_s": [],
            "eq.high_shelf_gain_db": [],
        }
        drifts: List[float] = []
        for b, a in zip(base_rows, adp_rows):
            target = apply_user_persona_edit(b["chain"])
            db = _persona_norm_distance(b["chain"], target)
            da = _persona_norm_distance(a["chain"], target)
            if db is not None and da is not None:
                total_eval += 1
                base_dists.append(db)
                adp_dists.append(da)
                if da < db:
                    wins += 1
            for eff, pname in PERSONA_KEYS:
                vb = _get_first_active_param(b["chain"], eff, pname)
                va = _get_first_active_param(a["chain"], eff, pname)
                if vb is not None and va is not None:
                    deltas["%s.%s" % (eff, pname)].append(va - vb)
            drifts.append(_all_shared_param_drift(b["chain"], a["chain"]))

        return {
            "persona_win_rate": (float(wins) / float(total_eval)) if total_eval > 0 else 0.0,
            "persona_wins": wins,
            "persona_evaluated": total_eval,
            "mean_persona_dist_base": float(np.mean(base_dists)) if base_dists else 0.0,
            "mean_persona_dist_adapted": float(np.mean(adp_dists)) if adp_dists else 0.0,
            "mean_param_deltas": {k: (float(np.mean(v)) if v else 0.0) for k, v in deltas.items()},
            "mean_param_counts": {k: len(v) for k, v in deltas.items()},
            "mean_shared_param_drift": float(np.mean(drifts)) if drifts else 0.0,
            "mean_ensemble_base": float(np.mean([r["ensemble_score"] for r in base_rows])),
            "mean_ensemble_adapted": float(np.mean([r["ensemble_score"] for r in adp_rows])),
            "sanity_pass_rate_base": float(np.mean([1.0 if r["sanity_penalty"] == 0.0 else 0.0 for r in base_rows])),
            "sanity_pass_rate_adapted": float(np.mean([1.0 if r["sanity_penalty"] == 0.0 else 0.0 for r in adp_rows])),
        }

    summary = {
        "training": {
            "total_sessions": int(store_stats["total_records"]),
            "settled_edits": int(store_stats["settled_edits"]),
            "accepted_as_is": int(store_stats["accepted_as_is"]),
            "edits_trained": int(train_res["edits_trained"]),
            "prep_stats": train_res["prep_stats"],
            "train_elapsed_s": round(float(train_res["elapsed_s"]), 3),
            "adapter_param_count": int(train_res["param_count"]),
            "adapter_bytes": int(train_res["artifact_bytes"]),
            "taste_log_bytes": int(log_bytes),
            "final_metrics": train_res["metrics"],
        },
        "held_out_persona": {
            "turbo_1": _compare_mode(base_persona["t1_rows"], adapted_persona["t1_rows"]),
            "turbo_k4": _compare_mode(base_persona["k4_rows"], adapted_persona["k4_rows"]),
        },
        "held_out_unrelated": {
            "turbo_1": _compare_mode(base_unrelated["t1_rows"], adapted_unrelated["t1_rows"]),
            "turbo_k4": _compare_mode(base_unrelated["k4_rows"], adapted_unrelated["k4_rows"]),
        },
        "latency_ms": {
            "base_t1_p50": round(base_persona["lat_t1_p50_ms"], 2),
            "base_t1_p95": round(base_persona["lat_t1_p95_ms"], 2),
            "adapted_t1_p50": round(adapted_persona["lat_t1_p50_ms"], 2),
            "adapted_t1_p95": round(adapted_persona["lat_t1_p95_ms"], 2),
            "delta_t1_p50": round(adapted_persona["lat_t1_p50_ms"] - base_persona["lat_t1_p50_ms"], 2),
            "base_k4_p50": round(base_persona["lat_k4_p50_ms"], 2),
            "base_k4_p95": round(base_persona["lat_k4_p95_ms"], 2),
            "adapted_k4_p50": round(adapted_persona["lat_k4_p50_ms"], 2),
            "adapted_k4_p95": round(adapted_persona["lat_k4_p95_ms"], 2),
            "delta_k4_p50": round(adapted_persona["lat_k4_p50_ms"] - base_persona["lat_k4_p50_ms"], 2),
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loops-dir", type=str, required=True)
    parser.add_argument("--fx-clap-dir", type=str, default=None)
    parser.add_argument("--fx-prior-path", type=str, default=None)
    parser.add_argument("--fx-turbo-path", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default="/tmp/semantifx-taste-bench")
    parser.add_argument("--output-json", type=str, default="/tmp/semantifx-taste-bench/results.json")
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()

    summary = run_benchmark(
        loops_dir=Path(args.loops_dir),
        fx_clap_dir=args.fx_clap_dir,
        fx_prior_path=args.fx_prior_path,
        fx_turbo_path=args.fx_turbo_path,
        work_dir=Path(args.work_dir),
        output_json=Path(args.output_json),
        epochs=args.epochs,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
