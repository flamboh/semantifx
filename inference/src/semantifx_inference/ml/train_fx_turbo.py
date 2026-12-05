import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..dsp.chain import (
    FUSABLE_LINEAR_TYPES,
    RENDERERS,
    ensure_stereo_batch,
    render_fused_filter_eq,
)
from ..engine.acceptance import extract_loudest_window
from ..engine.local_engine import resolve_checkpoint_paths
from .clap_frontend import CLAP_SAMPLE_RATE
from .dataset_gen import load_stereo_wav
from .fx_clap import FXClapModel
from .fx_prior import FXPriorNet
from .fx_turbo import FXTurboNet
from .param_codec import (
    EFFECT_PARAM_SLICES,
    EFFECT_TO_IDX,
    IDX_TO_EFFECT,
    INSTANCE_PARAM_DIM,
    NEUTRAL_NORM_VEC,
    NUM_EFFECT_TYPES,
    PARAM_DIM,
    PARAM_LIST,
    compute_order_positions,
    denormalize_tensor,
)


def _lr_correlation(stereo: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    left = stereo[:, 0, :] - stereo[:, 0, :].mean(dim=-1, keepdim=True)
    right = stereo[:, 1, :] - stereo[:, 1, :].mean(dim=-1, keepdim=True)
    return (left * right).sum(dim=-1) / (left.norm(dim=-1) * right.norm(dim=-1) + eps)


def render_u_candidates_differentiable(
    dry: torch.Tensor,
    sr: int,
    effect_types: Sequence[str],
    u_candidates: torch.Tensor,
    fast: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m = u_candidates.shape[0]
    has_per_instance = u_candidates.shape[-1] == INSTANCE_PARAM_DIM
    dry_st, _ = ensure_stereo_batch(dry)
    x = dry_st.expand(m, -1, -1).contiguous()
    reg = torch.zeros((m,), device=u_candidates.device, dtype=torch.float32)
    if not effect_types:
        return x, reg

    counts: Dict[str, int] = {}
    resolved_stages: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    for eff in effect_types:
        if eff not in EFFECT_PARAM_SLICES:
            continue
        c = counts.get(eff, 0) + 1
        if c > 2:
            continue
        counts[eff] = c
        start, end = EFFECT_PARAM_SLICES[eff]
        offset = (c - 1) * PARAM_DIM if has_per_instance else 0
        p_call: Dict[str, torch.Tensor] = {}
        for idx in range(start, end):
            _e, pname, spec = PARAM_LIST[idx]
            val = denormalize_tensor(u_candidates[:, offset + idx], spec)
            if c == 2 and not has_per_instance:
                neutral = float(spec["neutral"])
                if spec["morph"] == "linear":
                    val = neutral + 0.55 * (val - neutral)
                elif spec["morph"] == "log":
                    log_n = math.log(max(neutral, 1e-9))
                    val = torch.exp(log_n + 0.55 * (torch.log(torch.clamp_min(val, 1e-9)) - log_n))
            if eff == "eq" and pname.endswith("_gain_db"):
                reg = reg + 0.004 * F.relu(val.abs() - 14.0).square()
            if eff == "eq" and pname.endswith("_q_factor"):
                reg = reg + 0.004 * F.relu(val - 4.5).square()
            if eff == "saturation" and pname == "drive_db":
                reg = reg + 0.0002 * F.relu(val - 30.0).square()
            p_call[pname] = val
        resolved_stages.append((eff, p_call))

    s_ptr = 0
    n_slots = len(resolved_stages)
    while s_ptr < n_slots:
        eff, p_call = resolved_stages[s_ptr]
        if fast and eff in FUSABLE_LINEAR_TYPES:
            fused_run: List[Tuple[str, Mapping[str, Any]]] = [(eff, p_call)]
            s_ptr += 1
            while s_ptr < n_slots and resolved_stages[s_ptr][0] in FUSABLE_LINEAR_TYPES:
                fused_run.append(resolved_stages[s_ptr])
                s_ptr += 1
            if len(fused_run) > 1:
                x = render_fused_filter_eq(x, sr, fused_run, fast=True)
            else:
                x = RENDERERS[fused_run[0][0]](x, sr, fused_run[0][1], fast=True)
            continue
        x = RENDERERS[eff](x, sr, p_call, fast=fast)
        s_ptr += 1
    return x, reg


def compute_turbo_step_loss(
    turbo: FXTurboNet,
    fx_clap: FXClapModel,
    dry_windows: Sequence[torch.Tensor],
    z_text: torch.Tensor,
    z_dry_fx: torch.Tensor,
    z_dry_van: torch.Tensor,
    dry_stats: torch.Tensor,
    effect_lists: Sequence[Sequence[str]],
    active_multihot: torch.Tensor,
    u_prior: torch.Tensor,
    order_positions: Optional[torch.Tensor] = None,
    sr: int = CLAP_SAMPLE_RATE,
    fx_weight: float = 0.55,
    vanilla_weight: float = 0.45,
    wta_mode0_weight: float = 0.25,
    wta_best4_weight: float = 0.40,
    wta_max_weight: float = 0.30,
    score_mse_weight: float = 1.0,
    score_rank_weight: float = 0.04,
    anchor_weight: float = 0.001,
    diversity_weight: float = 0.04,
    diversity_min: float = 0.12,
    diversity_max: float = 0.24,
    fast_dsp: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev = fx_clap.device
    if order_positions is None:
        order_positions = torch.stack([compute_order_positions(effs) for effs in effect_lists], dim=0).to(active_multihot.device)
    out = turbo(
        z_text,
        z_dry_fx,
        z_dry_van,
        dry_stats,
        active_multihot,
        u_prior,
        order_positions=order_positions,
    )
    u_cands = out["u_candidates"]
    pred_scores = out["pred_scores"]
    param_mask = out["active_param_mask"]

    bsz, n_m, _ = u_cands.shape
    wet_list: List[torch.Tensor] = []
    pen_list: List[torch.Tensor] = []

    for b in range(bsz):
        dry_b = dry_windows[b].to(device=dev, dtype=torch.float32)
        dry_b, _ = ensure_stereo_batch(dry_b)
        u_b = u_cands[b].to(dev)
        wet_raw_b, reg_b = render_u_candidates_differentiable(dry_b, sr, effect_lists[b], u_b, fast=fast_dsp)
        peak_b = wet_raw_b.abs().amax(dim=(-2, -1))
        clip_pen = torch.clamp(F.relu(peak_b - 1.42).square() * 0.20, max=0.40)
        wet_b = torch.clamp(wet_raw_b, -1.5, 1.5)

        dry_rms = torch.sqrt(dry_b.square().mean() + 1e-12).detach()
        wet_rms = torch.sqrt(wet_b.square().mean(dim=(-2, -1)) + 1e-12)
        if float(dry_rms.item()) > 1e-3:
            rms_ratio_db = 20.0 * torch.log10((wet_rms + 1e-8) / (dry_rms + 1e-8))
            rms_pen = torch.clamp(F.relu(rms_ratio_db.abs() - 12.0).square() * 0.008, max=0.25)
            silence_pen = torch.clamp(
                F.relu(0.05 * dry_rms - wet_rms).square() / (dry_rms.square() + 1e-6) * 1.5,
                max=0.40,
            )
        else:
            rms_pen = torch.zeros_like(reg_b)
            silence_pen = torch.zeros_like(reg_b)

        dry_corr = float(_lr_correlation(dry_b)[0].detach().item())
        if dry_corr > -0.1:
            corr_pen = torch.clamp(F.relu(-0.48 - _lr_correlation(wet_b)).square() * 0.15, max=0.25)
        else:
            corr_pen = torch.zeros_like(reg_b)

        pen_b = torch.clamp(reg_b, max=0.25) + clip_pen + rms_pen + silence_pen + corr_pen
        wet_list.append(wet_b)
        pen_list.append(pen_b)

    wet_all = torch.cat(wet_list, dim=0)
    pen_all = torch.stack(pen_list, dim=0)
    wet_mels = fx_clap.frontend(wet_all)

    z_dry_rep = z_dry_fx.to(dev).unsqueeze(1).expand(bsz, n_m, -1).reshape(bsz * n_m, -1)
    z_txt_rep = F.normalize(z_text.to(dev).float(), dim=-1).unsqueeze(1).expand(bsz, n_m, -1).reshape(bsz * n_m, -1)

    z_fx, _z_wet, z_van = fx_clap.encode_mel_both(wet_mels, dry_emb=z_dry_rep)
    fx_cos = (z_fx.float() * z_txt_rep).sum(dim=-1).view(bsz, n_m)
    van_cos = (z_van.float() * z_txt_rep).sum(dim=-1).view(bsz, n_m)

    ens_raw = fx_weight * fx_cos + vanilla_weight * van_cos
    ens_scores = ens_raw - pen_all
    turbo_dev = pred_scores.device
    ens_on_turbo = ens_scores.to(turbo_dev)
    ens_raw_turbo = ens_raw.detach().to(turbo_dev)

    mode0_s = ens_on_turbo[:, 0]
    best4_s = ens_on_turbo[:, : min(4, n_m)].max(dim=1).values
    best_s = ens_on_turbo.max(dim=1).values
    mean_s = ens_on_turbo.mean(dim=1)
    mean_w = max(0.0, 1.0 - wta_mode0_weight - wta_best4_weight - wta_max_weight)
    wta_loss = -(
        wta_mode0_weight * mode0_s
        + wta_best4_weight * best4_s
        + wta_max_weight * best_s
        + mean_w * mean_s
    ).mean()

    ens_det = ens_on_turbo.detach()
    score_mse = F.mse_loss(pred_scores, ens_det)
    if n_m > 1 and score_rank_weight > 0.0:
        log_p = F.log_softmax(pred_scores / 0.05, dim=-1)
        q_true = F.softmax(ens_det / 0.05, dim=-1)
        score_rank = F.kl_div(log_p, q_true, reduction="batchmean")
    else:
        score_rank = torch.zeros((), device=turbo_dev)

    mask_sum = param_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    u0_norm = turbo._normalize_u_prior(u_prior, turbo_dev)
    u0_dev = u0_norm.unsqueeze(1)
    anchor_per = ((u_cands - u0_dev).square() * param_mask.unsqueeze(1)).sum(dim=-1) / mask_sum
    anchor_loss = anchor_per.mean()

    if n_m > 1:
        masked_u = u_cands * param_mask.unsqueeze(1)
        diff = masked_u.unsqueeze(2) - masked_u.unsqueeze(1)
        sq_dist = diff.square().sum(dim=-1) / mask_sum.unsqueeze(-1)
        pair_dist = torch.sqrt(sq_dist + 1e-6)
        eye = torch.eye(n_m, device=turbo_dev, dtype=torch.bool).unsqueeze(0)
        mean_pair = pair_dist.masked_select(~eye).view(bsz, n_m * (n_m - 1)).mean(dim=-1)
        div_loss = (F.relu(diversity_min - mean_pair) + 0.5 * F.relu(mean_pair - diversity_max)).mean()
        div_val = float(mean_pair.detach().mean().item())
    else:
        div_loss = torch.zeros((), device=turbo_dev)
        div_val = 0.0

    total_loss = (
        wta_loss
        + score_mse_weight * score_mse
        + score_rank_weight * score_rank
        + anchor_weight * anchor_loss
        + diversity_weight * div_loss
    )

    with torch.no_grad():
        top1_idx = pred_scores.argmax(dim=-1, keepdim=True)
        turbo1_s = ens_det.gather(1, top1_idx).squeeze(1)
        turbo1_raw = ens_raw_turbo.gather(1, top1_idx).squeeze(1)
        k4 = min(4, n_m)
        turbo4_s = ens_det[:, :k4].max(dim=1).values
        best_raw = ens_raw_turbo.max(dim=1).values

    metrics = {
        "loss": float(total_loss.detach().item()),
        "wta_loss": float(wta_loss.detach().item()),
        "score_mse": float(score_mse.detach().item()),
        "score_rank": float(score_rank.detach().item()),
        "anchor_loss": float(anchor_loss.detach().item()),
        "div_dist": div_val,
        "mode0_ens": float(mode0_s.detach().mean().item()),
        "best_ens": float(best_s.detach().mean().item()),
        "best_raw": float(best_raw.mean().item()),
        "turbo1_ens": float(turbo1_s.mean().item()),
        "turbo1_raw": float(turbo1_raw.mean().item()),
        "turbo4_ens": float(turbo4_s.mean().item()),
        "mean_ens": float(mean_s.detach().mean().item()),
        "pen_mean": float(pen_all.detach().mean().item()),
        "fx_cos": float(fx_cos.detach().max(dim=1).values.mean().item()),
        "van_cos": float(van_cos.detach().max(dim=1).values.mean().item()),
    }
    return total_loss, metrics


def _load_turbo_split(
    dataset_dir: str,
    split: str,
) -> Dict[str, Any]:
    dpath = Path(dataset_dir)
    clips_cache = torch.load(dpath / "clips_cache.pt", map_location="cpu", weights_only=False)
    shard_paths = sorted(dpath.glob("%s_shard_*.pt" % split))
    if not shard_paths:
        raise FileNotFoundError("No shards found for split %r in %s" % (split, dataset_dir))

    clip_idx_list: List[torch.Tensor] = []
    txt_list: List[torch.Tensor] = []
    seq_list: List[torch.Tensor] = []
    cnt_list: List[torch.Tensor] = []
    ord_list: List[torch.Tensor] = []
    pvec_list: List[torch.Tensor] = []
    stype_list: List[str] = []
    for sp in shard_paths:
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        n = int(sh["clip_idx"].shape[0])
        clip_idx_list.append(sh["clip_idx"])
        txt_list.append(sh["text_embs"].float())
        seq_list.append(sh["seq_tokens"])
        cnt_list.append(sh.get("effect_counts", sh["effect_multihot"]).float())
        ord_list.append(sh.get("order_positions", torch.zeros((n, NUM_EFFECT_TYPES), dtype=torch.float32)).float())
        if "instance_param_vecs" in sh:
            pvec_list.append(sh["instance_param_vecs"].float())
        else:
            neut = torch.tensor(NEUTRAL_NORM_VEC, dtype=torch.float32).unsqueeze(0).expand(n, -1)
            pvec_list.append(torch.cat([sh["param_vecs"].float(), neut], dim=-1))
        stype_list.extend(list(sh.get("source_types", ["unknown"] * n)))

    clip_idx = torch.cat(clip_idx_list, dim=0)
    text_embs = torch.cat(txt_list, dim=0)
    seq_tokens = torch.cat(seq_list, dim=0)
    effect_counts = torch.cat(cnt_list, dim=0)
    order_positions = torch.cat(ord_list, dim=0)
    param_vecs = torch.cat(pvec_list, dim=0)
    valid_indices = [i for i in range(seq_tokens.shape[0]) if float(effect_counts[i].sum().item()) > 0.5]
    return {
        "clips": clips_cache["clips"],
        "dry_van_embs": clips_cache["dry_embs"].float(),
        "dry_stats": clips_cache["dry_stats"].float(),
        "clip_idx": clip_idx[valid_indices],
        "text_embs": text_embs[valid_indices],
        "seq_tokens": seq_tokens[valid_indices],
        "effect_counts": effect_counts[valid_indices],
        "order_positions": order_positions[valid_indices],
        "param_vecs": param_vecs[valid_indices],
        "source_types": [stype_list[i] for i in valid_indices],
    }


def _seq_tokens_to_effects(seq_row: torch.Tensor) -> List[str]:
    effs: List[str] = []
    for t_id in seq_row.tolist():
        ti = int(t_id)
        if 0 <= ti < NUM_EFFECT_TYPES:
            effs.append(IDX_TO_EFFECT[ti])
        else:
            break
    return effs


def _effects_to_counts(effs: Sequence[str]) -> torch.Tensor:
    cnt = torch.zeros((NUM_EFFECT_TYPES,), dtype=torch.float32)
    for e in effs:
        if e in EFFECT_TO_IDX:
            cnt[EFFECT_TO_IDX[e]] = min(2.0, float(cnt[EFFECT_TO_IDX[e]].item()) + 1.0)
    return cnt


@torch.no_grad()
def _precompute_clip_assets(
    clips: Sequence[Mapping[str, Any]],
    fx_clap: FXClapModel,
    window_s: float,
    sr: int = CLAP_SAMPLE_RATE,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    dev = fx_clap.device
    windows: List[torch.Tensor] = []
    dry_fx_list: List[torch.Tensor] = []
    for meta in clips:
        wav = load_stereo_wav(meta["path"], expected_sr=sr)
        win = extract_loudest_window(wav, sr=sr, window_s=window_s).contiguous()
        windows.append(win)
    batch_sz = 16
    for start in range(0, len(windows), batch_sz):
        chunk = torch.stack(windows[start : start + batch_sz], dim=0).to(dev)
        mels = fx_clap.frontend(chunk)
        embs = fx_clap.encode_mel_wet(mels, normalize=True).cpu()
        dry_fx_list.append(embs)
    return windows, torch.cat(dry_fx_list, dim=0)


@torch.no_grad()
def _precompute_prior_assets(
    prior: FXPriorNet,
    split_data: Dict[str, Any],
    batch_size: int = 512,
) -> Dict[str, Any]:
    text_embs = split_data["text_embs"]
    dry_van_embs = split_data["dry_van_embs"]
    dry_stats = split_data["dry_stats"]
    clip_idx = split_data["clip_idx"]
    gt_cnt = split_data["effect_counts"]
    gt_ord = split_data["order_positions"]
    gt_seq = split_data["seq_tokens"]

    n = text_embs.shape[0]
    dev = prior.text_norm.weight.device
    n_modes = prior.num_modes
    gt_u_modes = torch.empty((n, n_modes, INSTANCE_PARAM_DIM), dtype=torch.float32)
    pred_u_modes = torch.empty((n, n_modes, INSTANCE_PARAM_DIM), dtype=torch.float32)
    pred_cnt = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
    pred_ord = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
    pred_effs: List[List[str]] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        cidx = clip_idx[start:end]
        ctx = prior.encode_context(
            text_embs[start:end].to(dev),
            dry_van_embs[cidx].to(dev),
            dry_stats[cidx].to(dev),
        )
        seqs_b, cnt_b = prior.decode_sequence(ctx, sample=False, max_steps=8)
        ord_rows: List[torch.Tensor] = []
        for local_i, seq_effs in enumerate(seqs_b):
            if not seq_effs:
                fallback = _seq_tokens_to_effects(gt_seq[start + local_i])
                seqs_b[local_i] = fallback
                cnt_b[local_i] = _effects_to_counts(fallback).to(dev)
            ord_rows.append(compute_order_positions(seqs_b[local_i]))
        ord_b = torch.stack(ord_rows, dim=0).to(dev)
        pred_effs.extend(seqs_b)
        pred_cnt[start:end] = cnt_b.cpu()
        pred_ord[start:end] = ord_b.cpu()

        p_pi, p_mu, _ = prior.forward_params(ctx, cnt_b, ord_b)
        p_ord = torch.argsort(p_pi, dim=-1, descending=True)
        p_mu_sorted = torch.gather(p_mu, 1, p_ord.unsqueeze(-1).expand(-1, -1, INSTANCE_PARAM_DIM))
        pred_u_modes[start:end] = p_mu_sorted.cpu()

        g_pi, g_mu, _ = prior.forward_params(ctx, gt_cnt[start:end].to(dev), gt_ord[start:end].to(dev))
        g_ord = torch.argsort(g_pi, dim=-1, descending=True)
        g_mu_sorted = torch.gather(g_mu, 1, g_ord.unsqueeze(-1).expand(-1, -1, INSTANCE_PARAM_DIM))
        gt_u_modes[start:end] = g_mu_sorted.cpu()

    return {
        "pred_effs": pred_effs,
        "pred_cnt": pred_cnt,
        "pred_ord": pred_ord,
        "pred_u_modes": pred_u_modes,
        "gt_u_modes": gt_u_modes,
    }


@torch.no_grad()
def reorder_turbo_modes_submodular(
    turbo: FXTurboNet,
    fx_clap: FXClapModel,
    val_split: Dict[str, Any],
    val_prior: Dict[str, Any],
    clip_windows: Sequence[torch.Tensor],
    dry_fx_embs: torch.Tensor,
    val_indices: Sequence[int],
    batch_size: int = 8,
    sr: int = CLAP_SAMPLE_RATE,
) -> Tuple[List[int], Dict[str, Any]]:
    dev = fx_clap.device
    turbo.eval()
    n_m = turbo.num_candidates
    all_scores: List[torch.Tensor] = []

    for start in range(0, len(val_indices), batch_size):
        b_idx = list(val_indices[start : start + batch_size])
        idx_t = torch.tensor(b_idx, dtype=torch.long)
        cidx = val_split["clip_idx"][idx_t]
        eff_lists = [val_prior["pred_effs"][i] for i in b_idx]
        out = turbo(
            val_split["text_embs"][idx_t].to(dev),
            dry_fx_embs[cidx].to(dev),
            val_split["dry_van_embs"][cidx].to(dev),
            val_split["dry_stats"][cidx].to(dev),
            val_prior["pred_cnt"][idx_t].to(dev),
            val_prior["pred_u_modes"][idx_t, 0].to(dev),
            order_positions=val_prior["pred_ord"][idx_t].to(dev),
        )
        u_cands = out["u_candidates"]
        bsz = u_cands.shape[0]
        wet_list: List[torch.Tensor] = []
        pen_list: List[torch.Tensor] = []
        for b in range(bsz):
            dry_b, _ = ensure_stereo_batch(clip_windows[int(cidx[b])].to(dev))
            wet_raw_b, reg_b = render_u_candidates_differentiable(dry_b, sr, eff_lists[b], u_cands[b], fast=True)
            peak_b = wet_raw_b.abs().amax(dim=(-2, -1))
            clip_pen = torch.clamp(F.relu(peak_b - 1.42).square() * 0.20, max=0.40)
            wet_b = torch.clamp(wet_raw_b, -1.5, 1.5)
            wet_list.append(wet_b)
            pen_list.append(torch.clamp(reg_b, max=0.25) + clip_pen)
        wet_all = torch.cat(wet_list, dim=0)
        pen_all = torch.stack(pen_list, dim=0)
        wet_mels = fx_clap.frontend(wet_all)
        z_dry_rep = dry_fx_embs[cidx].to(dev).unsqueeze(1).expand(bsz, n_m, -1).reshape(bsz * n_m, -1)
        z_txt_rep = F.normalize(val_split["text_embs"][idx_t].to(dev).float(), dim=-1).unsqueeze(1).expand(bsz, n_m, -1).reshape(bsz * n_m, -1)
        z_fx, _zw, z_van = fx_clap.encode_mel_both(wet_mels, dry_emb=z_dry_rep)
        ens = 0.55 * (z_fx.float() * z_txt_rep).sum(dim=-1).view(bsz, n_m) + 0.45 * (z_van.float() * z_txt_rep).sum(dim=-1).view(bsz, n_m) - pen_all
        all_scores.append(ens.cpu())

    mat = torch.cat(all_scores, dim=0)
    win_counts = torch.bincount(mat.argmax(dim=1), minlength=n_m).tolist()
    win_rates = [float(c) / float(max(1, mat.shape[0])) for c in win_counts]

    chosen: List[int] = []
    remaining = list(range(n_m))
    cur_best = torch.full((mat.shape[0],), -1e9)
    for _ in range(n_m):
        best_m = remaining[0]
        best_val = -1e9
        for cand_m in remaining:
            cand_max = torch.maximum(cur_best, mat[:, cand_m])
            mean_val = float(cand_max.mean().item())
            if mean_val > best_val:
                best_val = mean_val
                best_m = cand_m
        chosen.append(best_m)
        remaining.remove(best_m)
        cur_best = torch.maximum(cur_best, mat[:, best_m])

    w_delta = turbo.delta_head.weight.data.view(n_m, INSTANCE_PARAM_DIM, -1)
    b_delta = turbo.delta_head.bias.data.view(n_m, INSTANCE_PARAM_DIM)
    perm_t = torch.tensor(chosen, dtype=torch.long, device=w_delta.device)
    turbo.delta_head.weight.data.copy_(w_delta[perm_t].reshape_as(turbo.delta_head.weight.data))
    turbo.delta_head.bias.data.copy_(b_delta[perm_t].reshape_as(turbo.delta_head.bias.data))
    turbo.score_head.weight.data.copy_(turbo.score_head.weight.data[perm_t])
    turbo.score_head.bias.data.copy_(turbo.score_head.bias.data[perm_t])

    perm_mat = mat[:, chosen]
    stats = {
        "order": chosen,
        "win_rates_before": win_rates,
        "val_n": int(mat.shape[0]),
        "mode0_after": float(perm_mat[:, 0].mean().item()),
        "best4_after": float(perm_mat[:, : min(4, n_m)].max(dim=1).values.mean().item()),
        "best8_after": float(perm_mat.max(dim=1).values.mean().item()),
    }
    return chosen, stats


def _select_devices(device_arg: Optional[str], vanilla_device_arg: Optional[str]) -> Tuple[torch.device, torch.device]:
    if device_arg:
        fx_dev = torch.device(device_arg)
    elif torch.cuda.is_available():
        fx_dev = torch.device("cuda:0")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        fx_dev = torch.device("mps")
    else:
        fx_dev = torch.device("cpu")

    if vanilla_device_arg:
        van_dev = torch.device(vanilla_device_arg)
    elif fx_dev.type == "cuda" and torch.cuda.device_count() >= 2:
        van_dev = torch.device("cuda:1" if fx_dev.index == 0 else "cuda:0")
    else:
        van_dev = fx_dev
    return fx_dev, van_dev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="/home/obo/data/semantifx_v2/dataset_v23")
    parser.add_argument("--fx-clap-dir", type=str, default=None)
    parser.add_argument("--fx-prior-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parents[3] / "checkpoints" / "fx_turbo"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--vanilla-device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.6e-4)
    parser.add_argument("--score-lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--max-delta", type=float, default=3.5)
    parser.add_argument("--window-s", type=float, default=4.5)
    parser.add_argument("--max-steps-per-epoch", type=int, default=800)
    parser.add_argument("--eval-batches", type=int, default=80)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--studio-fraction", type=float, default=0.92)
    parser.add_argument("--reorder-modes-on-val", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    fx_dev, van_dev = _select_devices(args.device, args.vanilla_device)
    clap_dir, prior_path = resolve_checkpoint_paths(args.fx_clap_dir, args.fx_prior_path)
    adapter = clap_dir if (clap_dir / "fx_clap_adapter.pt").exists() else None
    print("FXTurboNet training | fx_dev=%s | van_dev=%s" % (fx_dev, van_dev), flush=True)

    fx_clap = FXClapModel.from_pretrained(
        adapter_dir=adapter,
        device=fx_dev,
        local_files_only=True,
        high_precision=False,
    )
    fx_clap.eval()
    for p in fx_clap.parameters():
        p.requires_grad_(False)
    fx_clap.build_fast_inference_clones(vanilla_device=van_dev)

    prior = FXPriorNet.load_checkpoint(prior_path, map_location=fx_dev)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    train_split = _load_turbo_split(args.dataset_dir, "train")
    val_split = _load_turbo_split(args.dataset_dir, "val")
    clip_windows, dry_fx_embs = _precompute_clip_assets(train_split["clips"], fx_clap, window_s=args.window_s)
    train_prior = _precompute_prior_assets(prior, train_split)
    val_prior = _precompute_prior_assets(prior, val_split)

    if args.resume_from and Path(args.resume_from).exists():
        turbo = FXTurboNet.load_checkpoint(args.resume_from, map_location=fx_dev)
        turbo.max_delta = float(args.max_delta)
        print("Resumed FXTurboNet from %s (max_delta=%.2f)" % (args.resume_from, turbo.max_delta), flush=True)
    else:
        turbo = FXTurboNet(num_candidates=args.num_candidates, max_delta=args.max_delta).to(fx_dev)
        with torch.no_grad():
            turbo.delta_head.weight.mul_(0.05)
            b_view = turbo.delta_head.bias.view(args.num_candidates, INSTANCE_PARAM_DIM)
            b_view[0].zero_()
            if args.num_candidates > 1:
                b_view[1:].normal_(0.0, 0.12)

    n_params = sum(p.numel() for p in turbo.parameters())
    primary_types = ("single", "compound", "creative_single", "creative_compound")
    studio_train_idx = [i for i, st in enumerate(train_split["source_types"]) if st in primary_types]
    social_train_idx = [i for i, st in enumerate(train_split["source_types"]) if st not in primary_types]
    if not studio_train_idx:
        studio_train_idx = list(range(train_split["clip_idx"].shape[0]))
    if not social_train_idx:
        social_train_idx = list(studio_train_idx)

    print(
        "FXTurboNet params: %.2fM (%d) | primary_train=%d | other_train=%d | val=%d"
        % (n_params / 1e6, n_params, len(studio_train_idx), len(social_train_idx), val_split["clip_idx"].shape[0]),
        flush=True,
    )

    n_train = train_split["clip_idx"].shape[0]
    steps_per_epoch = args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else (n_train // args.batch_size)
    total_opt_steps = max(1, (steps_per_epoch * args.epochs) // max(1, args.grad_accum))
    warmup_steps = min(100, max(15, total_opt_steps // 20))

    score_params = list(turbo.score_head.parameters())
    score_ids = {id(p) for p in score_params}
    main_params = [p for p in turbo.parameters() if id(p) not in score_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": score_params, "lr": args.score_lr, "weight_decay": 1e-3},
        ]
    )

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_score = -1e9
    history: List[Dict[str, float]] = []

    def _build_train_batch(idx_batch: Sequence[int]) -> Tuple[torch.Tensor, Dict[str, float]]:
        dry_wins: List[torch.Tensor] = []
        z_txt_rows: List[torch.Tensor] = []
        z_dfx_rows: List[torch.Tensor] = []
        z_dvan_rows: List[torch.Tensor] = []
        stats_rows: List[torch.Tensor] = []
        eff_lists: List[List[str]] = []
        cnt_rows: List[torch.Tensor] = []
        ord_rows: List[torch.Tensor] = []
        u0_rows: List[torch.Tensor] = []

        for i in idx_batch:
            c_i = int(train_split["clip_idx"][i].item())
            dry_wins.append(clip_windows[c_i])
            z_dfx_rows.append(dry_fx_embs[c_i])
            z_dvan_rows.append(train_split["dry_van_embs"][c_i])
            stats_rows.append(train_split["dry_stats"][c_i])

            r = random.random()
            if r < 0.52:
                z_t = train_split["text_embs"][i]
                effs = train_prior["pred_effs"][i]
                cnt = train_prior["pred_cnt"][i]
                ord_p = train_prior["pred_ord"][i]
                u0 = train_prior["pred_u_modes"][i, 0]
            elif r < 0.68:
                z_t = train_split["text_embs"][i]
                effs = train_prior["pred_effs"][i]
                cnt = train_prior["pred_cnt"][i]
                ord_p = train_prior["pred_ord"][i]
                m_pick = random.randint(1, prior.num_modes - 1)
                u0 = train_prior["pred_u_modes"][i, m_pick]
            elif r < 0.84:
                z_t = train_split["text_embs"][i]
                effs = _seq_tokens_to_effects(train_split["seq_tokens"][i])
                cnt = train_split["effect_counts"][i]
                ord_p = train_split["order_positions"][i]
                m_pick = 0 if random.random() < 0.7 else random.randint(1, prior.num_modes - 1)
                u0 = train_prior["gt_u_modes"][i, m_pick]
            elif r < 0.92:
                zt_i = F.normalize(train_split["text_embs"][i], dim=-1)
                j = random.choice(studio_train_idx)
                for _ in range(8):
                    cand_j = random.choice(studio_train_idx)
                    zt_j = F.normalize(train_split["text_embs"][cand_j], dim=-1)
                    if float((zt_i * zt_j).sum().item()) > 0.15:
                        j = cand_j
                        break
                z_t = F.normalize(train_split["text_embs"][i] + train_split["text_embs"][j], dim=-1)
                eff_a = train_prior["pred_effs"][i]
                eff_b = _seq_tokens_to_effects(train_split["seq_tokens"][j])
                merged: List[str] = []
                counts_m: Dict[str, int] = {}
                for e in eff_a + eff_b:
                    if len(merged) >= 6:
                        break
                    if counts_m.get(e, 0) < 2:
                        merged.append(e)
                        counts_m[e] = counts_m.get(e, 0) + 1
                effs = merged if merged else eff_a
                cnt = _effects_to_counts(effs)
                ord_p = compute_order_positions(effs)
                u0 = 0.5 * (train_prior["pred_u_modes"][i, 0] + train_prior["gt_u_modes"][j, 0])
            else:
                z_t = train_split["text_embs"][i]
                if random.random() < 0.5:
                    effs = train_prior["pred_effs"][i]
                    cnt = train_prior["pred_cnt"][i]
                    ord_p = train_prior["pred_ord"][i]
                    u_base = train_prior["pred_u_modes"][i, 0]
                else:
                    effs = _seq_tokens_to_effects(train_split["seq_tokens"][i])
                    cnt = train_split["effect_counts"][i]
                    ord_p = train_split["order_positions"][i]
                    u_base = train_split["param_vecs"][i]
                u0 = torch.clamp(u_base + torch.randn_like(u_base) * 0.15, 0.02, 0.98)

            z_txt_rows.append(z_t)
            eff_lists.append(effs)
            cnt_rows.append(cnt)
            ord_rows.append(ord_p)
            u0_rows.append(u0)

        return compute_turbo_step_loss(
            turbo=turbo,
            fx_clap=fx_clap,
            dry_windows=dry_wins,
            z_text=torch.stack(z_txt_rows, dim=0).to(fx_dev),
            z_dry_fx=torch.stack(z_dfx_rows, dim=0).to(fx_dev),
            z_dry_van=torch.stack(z_dvan_rows, dim=0).to(fx_dev),
            dry_stats=torch.stack(stats_rows, dim=0).to(fx_dev),
            effect_lists=eff_lists,
            active_multihot=torch.stack(cnt_rows, dim=0).to(fx_dev),
            u_prior=torch.stack(u0_rows, dim=0).to(fx_dev),
            order_positions=torch.stack(ord_rows, dim=0).to(fx_dev),
            fast_dsp=True,
        )

    def _run_val_batch(idx_batch: Sequence[int]) -> Tuple[torch.Tensor, Dict[str, float]]:
        idx_t = torch.tensor(idx_batch, dtype=torch.long)
        cidx = val_split["clip_idx"][idx_t]
        dry_wins = [clip_windows[int(c)] for c in cidx.tolist()]
        eff_lists = [val_prior["pred_effs"][i] for i in idx_batch]
        cnt = val_prior["pred_cnt"][idx_t].to(fx_dev)
        ord_p = val_prior["pred_ord"][idx_t].to(fx_dev)
        u0 = val_prior["pred_u_modes"][idx_t, 0].to(fx_dev)
        return compute_turbo_step_loss(
            turbo=turbo,
            fx_clap=fx_clap,
            dry_windows=dry_wins,
            z_text=val_split["text_embs"][idx_t].to(fx_dev),
            z_dry_fx=dry_fx_embs[cidx].to(fx_dev),
            z_dry_van=val_split["dry_van_embs"][cidx].to(fx_dev),
            dry_stats=val_split["dry_stats"][cidx].to(fx_dev),
            effect_lists=eff_lists,
            active_multihot=cnt,
            u_prior=u0,
            order_positions=ord_p,
            fast_dsp=True,
        )

    primary_val_idx = [i for i, st in enumerate(val_split["source_types"]) if st in primary_types]
    if not primary_val_idx:
        primary_val_idx = list(range(val_split["clip_idx"].shape[0]))
    val_stride = max(1, len(primary_val_idx) // max(1, args.eval_batches * args.batch_size))
    val_indices_fixed = primary_val_idx[::val_stride][: args.eval_batches * args.batch_size]
    val_num_batches = max(1, len(val_indices_fixed) // args.batch_size)

    with torch.no_grad():
        seed_ens_sum = 0.0
        seed_batches = 0
        for vb in range(val_num_batches):
            vb_idx = val_indices_fixed[vb * args.batch_size : (vb + 1) * args.batch_size]
            idx_t = torch.tensor(vb_idx, dtype=torch.long)
            cidx = val_split["clip_idx"][idx_t]
            w_list: List[torch.Tensor] = []
            for local_b, i in enumerate(vb_idx):
                dry_b = clip_windows[int(cidx[local_b])].to(fx_dev)
                u_b = val_prior["pred_u_modes"][i, 0:1].to(fx_dev)
                wb, _ = render_u_candidates_differentiable(dry_b, CLAP_SAMPLE_RATE, val_prior["pred_effs"][i], u_b, fast=True)
                w_list.append(torch.clamp(wb, -1.5, 1.5))
            w_all = torch.cat(w_list, dim=0)
            mels = fx_clap.frontend(w_all)
            z_fx, _, z_van = fx_clap.encode_mel_both(mels, dry_emb=dry_fx_embs[cidx].to(fx_dev))
            zt = F.normalize(val_split["text_embs"][idx_t].to(fx_dev), dim=-1)
            ens_seed = 0.55 * (z_fx.float() * zt).sum(dim=-1) + 0.45 * (z_van.float() * zt).sum(dim=-1)
            seed_ens_sum += float(ens_seed.mean().item())
            seed_batches += 1
        baseline_prior_ens = seed_ens_sum / max(1, seed_batches)
    print("Combined Val baseline (FXPriorNet mode-0, n=%d): ens=%.4f" % (len(val_indices_fixed), baseline_prior_ens), flush=True)

    studio_pool: List[int] = []
    social_pool: List[int] = []

    def _sample_epoch_indices(count: int) -> List[int]:
        out_idx: List[int] = []
        n_studio = int(round(count * float(args.studio_fraction)))
        n_social = count - n_studio
        while len(studio_pool) < n_studio:
            chunk = list(studio_train_idx)
            random.shuffle(chunk)
            studio_pool.extend(chunk)
        while len(social_pool) < n_social:
            chunk = list(social_train_idx)
            random.shuffle(chunk)
            social_pool.extend(chunk)
        out_idx.extend(studio_pool[:n_studio])
        del studio_pool[:n_studio]
        out_idx.extend(social_pool[:n_social])
        del social_pool[:n_social]
        random.shuffle(out_idx)
        return out_idx

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        turbo.train()
        epoch_order = _sample_epoch_indices(steps_per_epoch * args.batch_size)

        tr_sums = {
            "loss": 0.0,
            "mode0_ens": 0.0,
            "best_ens": 0.0,
            "turbo1_ens": 0.0,
            "turbo4_ens": 0.0,
            "mean_ens": 0.0,
            "score_mse": 0.0,
            "div_dist": 0.0,
            "pen_mean": 0.0,
        }
        n_done = 0
        optimizer.zero_grad(set_to_none=True)

        for step_i in range(steps_per_epoch):
            b_idx = epoch_order[step_i * args.batch_size : (step_i + 1) * args.batch_size]
            loss, m = _build_train_batch(b_idx)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            (loss / float(args.grad_accum)).backward()
            for k in tr_sums:
                tr_sums[k] += m[k]
            n_done += 1

            if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(turbo.parameters(), 1.5)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        turbo.eval()
        val_sums = {
            "loss": 0.0,
            "mode0_ens": 0.0,
            "best_ens": 0.0,
            "best_raw": 0.0,
            "turbo1_ens": 0.0,
            "turbo1_raw": 0.0,
            "turbo4_ens": 0.0,
            "mean_ens": 0.0,
            "score_mse": 0.0,
            "pen_mean": 0.0,
            "fx_cos": 0.0,
            "van_cos": 0.0,
        }
        with torch.no_grad():
            for vb in range(val_num_batches):
                vb_idx = val_indices_fixed[vb * args.batch_size : (vb + 1) * args.batch_size]
                _vl, vm = _run_val_batch(vb_idx)
                for k in val_sums:
                    val_sums[k] += vm[k]

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "baseline_prior_ens": baseline_prior_ens,
            "train_loss": tr_sums["loss"] / max(1, n_done),
            "train_mode0_ens": tr_sums["mode0_ens"] / max(1, n_done),
            "train_best_ens": tr_sums["best_ens"] / max(1, n_done),
            "train_turbo1_ens": tr_sums["turbo1_ens"] / max(1, n_done),
            "train_turbo4_ens": tr_sums["turbo4_ens"] / max(1, n_done),
            "train_mean_ens": tr_sums["mean_ens"] / max(1, n_done),
            "train_score_mse": tr_sums["score_mse"] / max(1, n_done),
            "train_div_dist": tr_sums["div_dist"] / max(1, n_done),
            "train_pen_mean": tr_sums["pen_mean"] / max(1, n_done),
            "val_loss": val_sums["loss"] / max(1, val_num_batches),
            "val_mode0_ens": val_sums["mode0_ens"] / max(1, val_num_batches),
            "val_best_ens": val_sums["best_ens"] / max(1, val_num_batches),
            "val_best_raw": val_sums["best_raw"] / max(1, val_num_batches),
            "val_turbo1_ens": val_sums["turbo1_ens"] / max(1, val_num_batches),
            "val_turbo1_raw": val_sums["turbo1_raw"] / max(1, val_num_batches),
            "val_turbo4_ens": val_sums["turbo4_ens"] / max(1, val_num_batches),
            "val_mean_ens": val_sums["mean_ens"] / max(1, val_num_batches),
            "val_score_mse": val_sums["score_mse"] / max(1, val_num_batches),
            "val_pen_mean": val_sums["pen_mean"] / max(1, val_num_batches),
            "val_fx_cos": val_sums["fx_cos"] / max(1, val_num_batches),
            "val_van_cos": val_sums["van_cos"] / max(1, val_num_batches),
            "elapsed_s": time.time() - t0,
        }
        sel_score = 0.30 * row["val_mode0_ens"] + 0.40 * row["val_turbo4_ens"] + 0.30 * row["val_best_ens"]
        row["val_sel_score"] = sel_score
        history.append(row)
        print(
            "Ep %02d/%02d | tr: M0=%.4f T1=%.4f B8=%.4f div=%.3f pen=%.4f | val: M0=%.4f T1=%.4f T4=%.4f B8=%.4f (raw=%.4f mse=%.4f) (%.1fs)"
            % (
                epoch,
                args.epochs,
                row["train_mode0_ens"],
                row["train_turbo1_ens"],
                row["train_best_ens"],
                row["train_div_dist"],
                row["train_pen_mean"],
                row["val_mode0_ens"],
                row["val_turbo1_ens"],
                row["val_turbo4_ens"],
                row["val_best_ens"],
                row["val_best_raw"],
                row["val_score_mse"],
                row["elapsed_s"],
            ),
            flush=True,
        )
        if sel_score > best_val_score:
            best_val_score = sel_score
            turbo.save_checkpoint(
                out_dir / "turbo.pt",
                extra_meta={"best_epoch": epoch, "best_val": row, "n_params": n_params, "baseline_prior_ens": baseline_prior_ens},
            )

    reorder_stats: Optional[Dict[str, Any]] = None
    if args.reorder_modes_on_val and (out_dir / "turbo.pt").exists():
        best_turbo = FXTurboNet.load_checkpoint(out_dir / "turbo.pt", map_location=fx_dev)
        chosen_order, reorder_stats = reorder_turbo_modes_submodular(
            turbo=best_turbo,
            fx_clap=fx_clap,
            val_split=val_split,
            val_prior=val_prior,
            clip_windows=clip_windows,
            dry_fx_embs=dry_fx_embs,
            val_indices=val_indices_fixed,
            batch_size=8,
            sr=CLAP_SAMPLE_RATE,
        )
        best_turbo.save_checkpoint(
            out_dir / "turbo.pt",
            extra_meta={
                "n_params": n_params,
                "baseline_prior_ens": baseline_prior_ens,
                "submodular_order": chosen_order,
                "submodular_val_stats": reorder_stats,
            },
        )
        print("Submodular val mode reorder:", json.dumps(reorder_stats, indent=2), flush=True)

    with open(out_dir / "train_history.json", "w") as f:
        json.dump(
            {
                "history": history,
                "best_val_sel_score": best_val_score,
                "baseline_prior_ens": baseline_prior_ens,
                "submodular_val_stats": reorder_stats,
            },
            f,
            indent=2,
        )
    print("Done. Best val selection score: %.4f (baseline=%.4f)" % (best_val_score, baseline_prior_ens), flush=True)


if __name__ == "__main__":
    main()
