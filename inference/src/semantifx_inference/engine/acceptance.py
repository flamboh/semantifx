import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..dsp.chain import (
    FUSABLE_LINEAR_TYPES,
    PARAM_SPECS,
    RENDERERS,
    ensure_stereo_batch,
    render_fused_filter_eq,
)
from ..ml.clap_frontend import CLAP_SAMPLE_RATE
from ..ml.fx_clap import FXClapModel
from ..ml.param_codec import chain_distance


def explore_objective_weights(explore: float = 0.0) -> Tuple[float, float, float]:
    e = max(0.0, min(1.0, float(explore)))
    fx_w = 0.55 - 0.35 * e
    van_w = 0.45 + 0.35 * e
    reg_scale = 1.0 - 0.65 * e
    return float(fx_w), float(van_w), float(reg_scale)


def _lr_correlation(stereo: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    s, _ = ensure_stereo_batch(stereo.float())
    left = s[:, 0, :] - s[:, 0, :].mean(dim=-1, keepdim=True)
    right = s[:, 1, :] - s[:, 1, :].mean(dim=-1, keepdim=True)
    return (left * right).sum(dim=-1) / (left.norm(dim=-1) * right.norm(dim=-1) + eps)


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
    dry_corr: Optional[float] = None,
    peak_limit: float = 1.5,
) -> Tuple[float, List[str]]:
    _ = sr
    issues: List[str] = []
    penalty = 0.0
    if not torch.isfinite(wet).all():
        return 10.0, ["non_finite_output"]
    peak = float(wet.abs().max().item())
    if peak > peak_limit:
        penalty += 0.25 * min(4.0, peak - peak_limit)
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

    d_corr = float(_lr_correlation(dry)[0].item()) if dry_corr is None else float(dry_corr)
    w_corr = float(_lr_correlation(wet)[0].item())
    if d_corr > -0.2 and w_corr < -0.55:
        penalty += 0.20
        issues.append("stereo_phase_inversion")
    return float(penalty), issues


def _batch_render_chains(
    dry: torch.Tensor,
    sr: int,
    chains: Sequence[Sequence[Mapping[str, Any]]],
    fast: bool = True,
) -> torch.Tensor:
    k = len(chains)
    device = dry.device
    dtype = dry.dtype
    length = dry.shape[-1]
    out = torch.empty((k, 2, length), device=device, dtype=dtype)

    groups: Dict[Tuple[str, ...], List[Tuple[int, List[Mapping[str, Any]]]]] = {}
    for idx, chain in enumerate(chains):
        active = [item for item in chain if not item.get("bypassed", False)]
        if not active:
            out[idx] = dry[0]
            continue
        sig = tuple(item["effect_type"] for item in active)
        groups.setdefault(sig, []).append((idx, active))

    for sig, members in groups.items():
        m = len(members)
        x = dry.expand(m, -1, -1).contiguous()
        resolved_stages: List[Tuple[str, Dict[str, torch.Tensor]]] = []
        for s_idx, eff in enumerate(sig):
            specs = PARAM_SPECS[eff]
            p_batch: Dict[str, torch.Tensor] = {}
            for pname, spec in specs.items():
                default_val = float(spec["default"])
                vals = [float(active[s_idx].get("parameters", {}).get(pname, default_val)) for _i, active in members]
                p_batch[pname] = torch.tensor(vals, device=device, dtype=torch.float32)
            resolved_stages.append((eff, p_batch))

        s_ptr = 0
        n_slots = len(sig)
        while s_ptr < n_slots:
            eff, p_batch = resolved_stages[s_ptr]
            if fast and eff in FUSABLE_LINEAR_TYPES:
                fused_run: List[Tuple[str, Mapping[str, Any]]] = [(eff, p_batch)]
                s_ptr += 1
                while s_ptr < n_slots and resolved_stages[s_ptr][0] in FUSABLE_LINEAR_TYPES:
                    fused_run.append(resolved_stages[s_ptr])
                    s_ptr += 1
                if len(fused_run) > 1:
                    x = render_fused_filter_eq(x, sr, fused_run, fast=True)
                else:
                    x = RENDERERS[fused_run[0][0]](x, sr, fused_run[0][1], fast=True)
                continue
            x = RENDERERS[eff](x, sr, p_batch, fast=fast)
            s_ptr += 1

        for local_i, (orig_idx, _active) in enumerate(members):
            out[orig_idx] = x[local_i]
    return out


def _batch_acoustic_metrics(
    dry: torch.Tensor,
    wet_batch: torch.Tensor,
    dry_corr: Optional[float] = None,
    silence_floor_dbfs: float = -60.0,
    max_abs_db: float = 18.0,
    peak_limit: float = 1.5,
) -> Tuple[List[float], List[List[str]], List[float]]:
    k = wet_batch.shape[0]
    dry_f = dry.float()
    dry_rms = float(torch.sqrt(dry_f.square().mean() + 1e-12).item())
    d_corr = float(_lr_correlation(dry_f)[0].item()) if dry_corr is None else float(dry_corr)

    finite_mask = torch.isfinite(wet_batch).all(dim=(-2, -1)).cpu().tolist()
    wet_clean = torch.nan_to_num(wet_batch.float(), nan=0.0, posinf=1.5, neginf=-1.5)
    peaks = wet_clean.abs().amax(dim=(-2, -1)).cpu().tolist()
    wet_rms_list = torch.sqrt(wet_clean.square().mean(dim=(-2, -1)) + 1e-12).cpu().tolist()
    wet_clamped = torch.clamp(wet_clean, -1.5, 1.5)
    clamped_rms_list = torch.sqrt(wet_clamped.square().mean(dim=(-2, -1)) + 1e-12).cpu().tolist()
    wet_corrs = _lr_correlation(wet_clean).cpu().tolist()

    floor_lin = 10.0 ** (silence_floor_dbfs / 20.0)
    penalties: List[float] = []
    issues_all: List[List[str]] = []
    ab_dbs: List[float] = []

    for i in range(k):
        if not finite_mask[i]:
            penalties.append(10.0)
            issues_all.append(["non_finite_output"])
            ab_dbs.append(0.0)
            continue
        penalty = 0.0
        issues: List[str] = []
        peak = float(peaks[i])
        if peak > peak_limit:
            penalty += 0.25 * min(4.0, peak - peak_limit)
            issues.append("excessive_peak")
        w_rms = float(wet_rms_list[i])
        if dry_rms > 1e-3:
            if w_rms < 0.04 * dry_rms:
                penalty += 0.50
                issues.append("silence_collapse")
            rms_delta_db = abs(20.0 * math.log10((w_rms + 1e-12) / (dry_rms + 1e-12)))
            if rms_delta_db > 14.0:
                penalty += 0.04 * (rms_delta_db - 14.0)
                issues.append("extreme_loudness_shift")
        if d_corr > -0.2 and float(wet_corrs[i]) < -0.55:
            penalty += 0.20
            issues.append("stereo_phase_inversion")
        penalties.append(float(penalty))
        issues_all.append(issues)

        c_rms = float(clamped_rms_list[i])
        if dry_rms < floor_lin or c_rms < floor_lin:
            ab_dbs.append(0.0)
        else:
            db = 20.0 * math.log10((dry_rms + 1e-12) / (c_rms + 1e-12))
            ab_dbs.append(float(max(-max_abs_db, min(max_abs_db, db))))
    return penalties, issues_all, ab_dbs


@torch.no_grad()
def score_candidates_independent(
    fx_clap: FXClapModel,
    dry_audio: torch.Tensor,
    text_emb: torch.Tensor,
    candidates: Sequence[Tuple[str, List[Dict[str, Any]]]],
    sr: int = CLAP_SAMPLE_RATE,
    prior_sources: Tuple[str, ...] = ("prior_instant", "qwen_seed", "refine_seed"),
    accept_margin: float = 0.012,
    fx_weight: Optional[float] = None,
    vanilla_weight: Optional[float] = None,
    explore: float = 0.0,
    avoid_chains: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
    repulsion_weight: float = 0.16,
    relevance_floor_drop: float = 0.09,
    dry_fx_emb: Optional[torch.Tensor] = None,
    dry_mel: Optional[torch.Tensor] = None,
    dry_corr: Optional[float] = None,
    fast_dsp: bool = True,
    two_stage_mps: Optional[bool] = None,
    peak_limit: float = 1.5,
) -> Dict[str, Any]:
    if not candidates:
        raise ValueError("candidates must be non-empty")

    exp_fx_w, exp_van_w, _reg_s = explore_objective_weights(explore)
    eff_fx_w = exp_fx_w if fx_weight is None else float(fx_weight)
    eff_van_w = exp_van_w if vanilla_weight is None else float(vanilla_weight)
    avoid_list = [ch for ch in (avoid_chains or []) if ch is not None]

    device = fx_clap.device
    dry, _ = ensure_stereo_batch(dry_audio.to(device=device, dtype=torch.float32))
    z_txt = F.normalize(text_emb.to(device=device, dtype=torch.float32).reshape(1, -1), dim=-1)

    if dry_fx_emb is not None:
        z_dry = F.normalize(dry_fx_emb.to(device=device, dtype=torch.float32).reshape(1, -1), dim=-1).detach()
    else:
        d_mel = dry_mel.to(device=device) if dry_mel is not None else fx_clap.frontend(dry)
        z_dry = fx_clap.encode_mel_wet(d_mel, normalize=True).detach()

    k = len(candidates)
    chains_only = [ch for _src, ch in candidates]
    min_avoid_dists: List[float] = []
    for ch in chains_only:
        if avoid_list:
            d_min = min(chain_distance(ch, av) for av in avoid_list)
            min_avoid_dists.append(float(d_min))
        else:
            min_avoid_dists.append(1.0)

    wet_batch = _batch_render_chains(dry, sr, chains_only, fast=fast_dsp)
    penalties, issues_all, ab_dbs = _batch_acoustic_metrics(
        dry,
        wet_batch,
        dry_corr=dry_corr,
        peak_limit=peak_limit,
    )

    wet_clean = torch.nan_to_num(wet_batch, nan=0.0, posinf=1.5, neginf=-1.5)
    wet_clamped = torch.clamp(wet_clean, -1.5, 1.5)
    wet_mels = fx_clap.frontend(wet_clamped)

    z_dry_k = z_dry.expand(k, -1)
    default_two_stage = (device.type == "mps") and (k > 2) and (float(explore) < 0.25) and (not avoid_list)
    use_two_stage = default_two_stage if two_stage_mps is None else (bool(two_stage_mps) and k > 2)

    if use_two_stage:
        z_fx, z_wet = fx_clap.encode_mel_delta(wet_mels, dry_emb=z_dry_k)
        fx_cos_list = (z_fx.float() * z_txt).sum(dim=-1).cpu().tolist()
        wet_cos_list = (z_wet.float() * z_txt).sum(dim=-1).cpu().tolist()

        prelim = [float(fx_cos_list[i]) - float(penalties[i]) for i in range(k)]
        ranked_idx = sorted(range(k), key=lambda i: prelim[i], reverse=True)
        eval_set = list(ranked_idx[:2])
        if avoid_list:
            distinct_ranked = sorted(
                range(k),
                key=lambda i: prelim[i] + repulsion_weight * min(min_avoid_dists[i], 0.55) - (0.30 if min_avoid_dists[i] < 0.06 else 0.0),
                reverse=True,
            )
            for di in distinct_ranked[:2]:
                if di not in eval_set:
                    eval_set.append(di)
        seed_indices = [i for i, (src, _ch) in enumerate(candidates) if src in prior_sources]
        if seed_indices:
            best_seed_idx = max(seed_indices, key=lambda i: prelim[i])
            if best_seed_idx not in eval_set:
                eval_set.append(best_seed_idx)

        top_mels = wet_mels[eval_set]
        z_van_top = fx_clap.encode_mel_vanilla(top_mels)
        van_top_list = (z_van_top.float() * z_txt).sum(dim=-1).cpu().tolist()
        van_map: Dict[int, float] = {idx: float(val) for idx, val in zip(eval_set, van_top_list)}

        eval_ensembles = [
            eff_fx_w * float(fx_cos_list[i]) + eff_van_w * van_map[i] - float(penalties[i])
            for i in eval_set
        ]
        floor_score = min(eval_ensembles) - 1.0
        van_cos_list = [van_map.get(i, 0.0) for i in range(k)]
        ensemble_list = [
            (eff_fx_w * float(fx_cos_list[i]) + eff_van_w * van_map[i] - float(penalties[i]))
            if i in van_map
            else (floor_score + 0.01 * prelim[i])
            for i in range(k)
        ]
    else:
        z_fx, z_wet, z_van = fx_clap.encode_mel_both(wet_mels, dry_emb=z_dry_k)
        fx_cos_list = (z_fx.float() * z_txt).sum(dim=-1).cpu().tolist()
        wet_cos_list = (z_wet.float() * z_txt).sum(dim=-1).cpu().tolist()
        van_cos_list = (z_van.float() * z_txt).sum(dim=-1).cpu().tolist()
        ensemble_list = [
            eff_fx_w * float(fx_cos_list[i]) + eff_van_w * float(van_cos_list[i]) - float(penalties[i])
            for i in range(k)
        ]

    fully_scored_indices = set(van_map.keys()) if use_two_stage else set(range(k))
    evaluated: List[Dict[str, Any]] = []
    for idx, (source_name, chain) in enumerate(candidates):
        d_av = min_avoid_dists[idx]
        sel_score = float(ensemble_list[idx])
        if avoid_list:
            dup_pen = 0.35 if d_av < 0.06 else 0.0
            sel_score = sel_score + repulsion_weight * min(d_av, 0.55) - dup_pen
        evaluated.append(
            {
                "index": idx,
                "source": source_name,
                "chain": chain,
                "fx_clap_cos": float(fx_cos_list[idx]),
                "fx_clap_wet_cos": float(wet_cos_list[idx]),
                "vanilla_clap_cos": float(van_cos_list[idx]),
                "sanity_penalty": float(penalties[idx]),
                "sanity_issues": issues_all[idx],
                "ensemble_score": float(ensemble_list[idx]),
                "selection_score": float(sel_score),
                "min_avoid_distance": float(d_av),
                "ab_makeup_db": float(ab_dbs[idx]),
                "is_unoptimized_seed": source_name in prior_sources,
                "fully_scored": idx in fully_scored_indices,
            }
        )

    seed_items = [e for e in evaluated if e["is_unoptimized_seed"]]
    best_seed = max(seed_items, key=lambda x: x["ensemble_score"]) if seed_items else evaluated[0]
    if avoid_list:
        clean_items = [e for e in evaluated if e["sanity_penalty"] == 0.0]
        pool = clean_items if clean_items else evaluated
        best_clean_ens = max(e["ensemble_score"] for e in pool)
        rel_floor = best_clean_ens - float(relevance_floor_drop)
        eligible = [e for e in pool if e["ensemble_score"] >= rel_floor]
        if not eligible:
            eligible = pool
        distinct_eligible = [e for e in eligible if e["min_avoid_distance"] >= 0.06]
        pick_pool = distinct_eligible if distinct_eligible else eligible
        winner = max(pick_pool, key=lambda x: x["selection_score"])
        accepted_optimization = not winner["is_unoptimized_seed"]
    else:
        clean_opt_items = [
            e
            for e in evaluated
            if (not e["is_unoptimized_seed"]) and e["fully_scored"] and e["sanity_penalty"] == 0.0
        ]
        best_clean_opt = max(clean_opt_items, key=lambda x: x["ensemble_score"]) if clean_opt_items else None
        if (
            best_clean_opt is not None
            and best_clean_opt["ensemble_score"] >= best_seed["ensemble_score"] + accept_margin
        ):
            winner = best_clean_opt
            accepted_optimization = True
        else:
            winner = best_seed
            accepted_optimization = False

    return {
        "winner": winner,
        "best_seed": best_seed,
        "accepted_optimization": accepted_optimization,
        "candidates": evaluated,
        "fx_weight": eff_fx_w,
        "vanilla_weight": eff_van_w,
    }
