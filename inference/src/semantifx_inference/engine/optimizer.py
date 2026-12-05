import copy
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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
from ..ml.param_codec import (
    denormalize_tensor,
    normalize_chain_params,
    normalize_scalar,
)
from .acceptance import explore_objective_weights


def _logit(u: float, eps: float = 1e-4) -> float:
    c = max(eps, min(1.0 - eps, float(u)))
    return math.log(c / (1.0 - c))


def _lr_correlation(stereo: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    left = stereo[:, 0, :] - stereo[:, 0, :].mean(dim=-1, keepdim=True)
    right = stereo[:, 1, :] - stereo[:, 1, :].mean(dim=-1, keepdim=True)
    return (left * right).sum(dim=-1) / (left.norm(dim=-1) * right.norm(dim=-1) + eps)


def _chain_signature(chain: Sequence[Mapping[str, Any]]) -> Tuple[str, ...]:
    return tuple(item["effect_type"] for item in chain if not item.get("bypassed", False))


def _active_slot_indices(chain: Sequence[Mapping[str, Any]]) -> List[int]:
    return [idx for idx, item in enumerate(chain) if not item.get("bypassed", False)]


def _extract_avoid_u_vectors(
    avoid_chains: Optional[Sequence[Sequence[Mapping[str, Any]]]],
    sig: Tuple[str, ...],
    opt_key_order: Sequence[Tuple[int, str, Mapping[str, Any]]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if not avoid_chains or not opt_key_order:
        return None
    rows: List[List[float]] = []
    for av in avoid_chains:
        active = [item for item in av if not item.get("bypassed", False)]
        if tuple(item["effect_type"] for item in active) != sig:
            continue
        vec: List[float] = []
        for s_idx, pname, spec in opt_key_order:
            default_val = float(spec["default"])
            raw_v = float(active[s_idx].get("parameters", {}).get(pname, default_val))
            vec.append(normalize_scalar(raw_v, spec))
        rows.append(vec)
    if not rows:
        return None
    return torch.tensor(rows, device=device, dtype=torch.float32)


def _optimize_homogeneous_group(
    fx_clap: FXClapModel,
    dry_window: torch.Tensor,
    z_dry: torch.Tensor,
    z_text: torch.Tensor,
    chains: List[List[Dict[str, Any]]],
    sr: int,
    steps: int,
    lr: float,
    anchor_weight: float,
    rms_weight: float,
    stereo_weight: float,
    fast: bool = True,
    ensemble_loss: bool = False,
    explore: float = 0.0,
    avoid_chains: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[List[Dict[str, Any]]]:
    if not chains or not chains[0]:
        return [copy.deepcopy(c) for c in chains]

    fx_w, van_w, reg_scale = explore_objective_weights(explore)
    eff_anchor_w = float(anchor_weight) * reg_scale
    eq_gain_limit = 12.0 + 3.5 * max(0.0, min(1.0, float(explore)))
    eq_q_limit = 4.0 + 1.2 * max(0.0, min(1.0, float(explore)))

    device = fx_clap.device
    dsp_device = device if fast else (torch.device("cpu") if device.type == "mps" else device)
    k = len(chains)
    sig = _chain_signature(chains[0])
    active_indices = [_active_slot_indices(ch) for ch in chains]
    if not sig:
        return [copy.deepcopy(c) for c in chains]

    dry_dsp = dry_window.to(dsp_device)
    dry_batch = dry_dsp.expand(k, -1, -1).contiguous()
    z_dry_batch = z_dry.expand(k, -1).contiguous()
    z_txt_batch = z_text.expand(k, -1).contiguous()

    dry_rms = torch.sqrt(dry_dsp.square().mean() + 1e-12).detach()
    dry_corr = float(_lr_correlation(dry_dsp)[0].detach().item())
    dry_rms_ok = float(dry_rms.item()) > 1e-3

    slot_opt_tensors: List[Dict[str, torch.Tensor]] = []
    slot_init_u: List[Dict[str, torch.Tensor]] = []
    slot_fixed_vals: List[Dict[str, torch.Tensor]] = []
    opt_params: List[torch.Tensor] = []
    opt_key_order: List[Tuple[int, str, Mapping[str, Any]]] = []

    for s_idx, eff in enumerate(sig):
        specs = PARAM_SPECS[eff]
        opt_map: Dict[str, torch.Tensor] = {}
        init_map: Dict[str, torch.Tensor] = {}
        fixed_map: Dict[str, torch.Tensor] = {}
        for pname, spec in specs.items():
            vals: List[float] = []
            for b, ch in enumerate(chains):
                orig_idx = active_indices[b][s_idx]
                v = float(ch[orig_idx]["parameters"][pname])
                if eff == "eq" and pname.endswith("_gain_db") and abs(v) < 0.25:
                    v = 0.25 if (s_idx + hash(pname)) % 2 == 0 else -0.25
                vals.append(v)
            if spec["clap_optimizable"]:
                u_list = [normalize_scalar(v, spec) for v in vals]
                u0 = torch.tensor(u_list, device=dsp_device, dtype=torch.float32)
                raw = torch.tensor([_logit(u) for u in u_list], device=dsp_device, dtype=torch.float32, requires_grad=True)
                opt_map[pname] = raw
                init_map[pname] = u0.detach()
                opt_params.append(raw)
                opt_key_order.append((s_idx, pname, spec))
            else:
                fixed_map[pname] = torch.tensor(vals, device=dsp_device, dtype=torch.float32)
        slot_opt_tensors.append(opt_map)
        slot_init_u.append(init_map)
        slot_fixed_vals.append(fixed_map)

    if not opt_params or steps <= 0:
        return [copy.deepcopy(c) for c in chains]

    avoid_u_mat = _extract_avoid_u_vectors(avoid_chains, sig, opt_key_order, dsp_device)

    optimizer = torch.optim.Adam(opt_params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.1)

    best_scores = torch.full((k,), -1e9, device=dsp_device)
    best_snapshot: List[Dict[str, torch.Tensor]] = [
        {pname: raw.detach().clone() for pname, raw in opt_map.items()}
        for opt_map in slot_opt_tensors
    ]

    fx_clap.eval()
    for p in fx_clap.parameters():
        p.requires_grad_(False)

    n_slots = len(sig)
    for step in range(1, steps + 1):
        if cancel_check is not None and cancel_check():
            break
        optimizer.zero_grad(set_to_none=True)
        x = dry_batch
        anchor_acc = torch.zeros((k,), device=dsp_device, dtype=torch.float32)
        eq_reg_acc = torch.zeros((k,), device=dsp_device, dtype=torch.float32)
        drive_reg_acc = torch.zeros((k,), device=dsp_device, dtype=torch.float32)
        u_flat_list: List[torch.Tensor] = []
        n_opt_count = 0

        resolved_stages: List[Tuple[str, Dict[str, torch.Tensor]]] = []
        for s_idx, eff in enumerate(sig):
            specs = PARAM_SPECS[eff]
            params_call: Dict[str, torch.Tensor] = {}
            for pname, spec in specs.items():
                if pname in slot_opt_tensors[s_idx]:
                    u = torch.sigmoid(slot_opt_tensors[s_idx][pname])
                    u0 = slot_init_u[s_idx][pname]
                    anchor_acc = anchor_acc + (u - u0).square()
                    u_flat_list.append(u)
                    n_opt_count += 1
                    val = denormalize_tensor(u, spec)
                    if eff == "eq" and pname.endswith("_gain_db"):
                        over = F.relu(val.abs() - eq_gain_limit)
                        eq_reg_acc = eq_reg_acc + over.square()
                    if eff == "eq" and pname.endswith("_q_factor"):
                        over_q = F.relu(val - eq_q_limit)
                        eq_reg_acc = eq_reg_acc + over_q.square()
                    if eff == "saturation" and pname == "drive_db":
                        drive_reg_acc = drive_reg_acc + 0.002 * F.relu(val - 30.0).square()
                    params_call[pname] = val
                else:
                    params_call[pname] = slot_fixed_vals[s_idx][pname]
            resolved_stages.append((eff, params_call))

        s_ptr = 0
        while s_ptr < n_slots:
            eff, params_call = resolved_stages[s_ptr]
            if fast and eff in FUSABLE_LINEAR_TYPES:
                fused_run: List[Tuple[str, Mapping[str, Any]]] = [(eff, params_call)]
                s_ptr += 1
                while s_ptr < n_slots and resolved_stages[s_ptr][0] in FUSABLE_LINEAR_TYPES:
                    fused_run.append(resolved_stages[s_ptr])
                    s_ptr += 1
                if len(fused_run) > 1:
                    x = render_fused_filter_eq(x, sr, fused_run, fast=True)
                else:
                    x = RENDERERS[fused_run[0][0]](x, sr, fused_run[0][1], fast=True)
                continue
            x = RENDERERS[eff](x, sr, params_call, fast=fast)
            s_ptr += 1

        wet = torch.clamp(x, -2.0, 2.0)
        wet_dev = wet if wet.device == device else wet.to(device)
        if ensemble_loss:
            wet_mels = fx_clap.frontend(torch.clamp(wet_dev, -1.5, 1.5))
            z_fx, _z_wet, z_van = fx_clap.encode_mel_both(wet_mels, dry_emb=z_dry_batch)
            sim = fx_w * (z_fx.float() * z_txt_batch).sum(dim=-1) + van_w * (z_van.float() * z_txt_batch).sum(dim=-1)
        else:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z_fx, _ = fx_clap.encode_audio_delta(wet_dev, dry_emb=z_dry_batch)
            sim = (z_fx.float() * z_txt_batch).sum(dim=-1)
        if sim.device != dsp_device:
            sim = sim.to(dsp_device)

        loss_vec = -sim
        if eff_anchor_w > 0.0 and n_opt_count > 0:
            loss_vec = loss_vec + eff_anchor_w * (anchor_acc / float(n_opt_count))
        loss_vec = loss_vec + (0.02 * reg_scale) * (eq_reg_acc + drive_reg_acc)

        if avoid_u_mat is not None and u_flat_list:
            u_cur_mat = torch.stack(u_flat_list, dim=-1)
            diff_av = u_cur_mat.unsqueeze(1) - avoid_u_mat.unsqueeze(0)
            dist_av = torch.sqrt(diff_av.square().mean(dim=-1) + 1e-6)
            min_dist_av = dist_av.min(dim=1).values
            loss_vec = loss_vec - 0.05 * torch.clamp(min_dist_av, max=0.45)

        if rms_weight > 0.0 and dry_rms_ok:
            wet_rms = torch.sqrt(wet.square().mean(dim=(-2, -1)) + 1e-12)
            rms_ratio_db = 20.0 * torch.log10((wet_rms + 1e-8) / (dry_rms + 1e-8))
            rms_pen = F.relu(rms_ratio_db.abs() - 4.0).square() * 0.02
            loss_vec = loss_vec + rms_weight * rms_pen

        if stereo_weight > 0.0 and dry_corr > -0.1:
            wet_corr = _lr_correlation(wet)
            corr_pen = F.relu(-0.35 - wet_corr).square()
            loss_vec = loss_vec + stereo_weight * corr_pen

        total_loss = loss_vec.sum()
        if not torch.isfinite(total_loss):
            break
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            score_now = sim - (0.05 * reg_scale) * (eq_reg_acc + drive_reg_acc)
            improved = score_now > best_scores
            if improved.any():
                for b in range(k):
                    if bool(improved[b].item()):
                        best_scores[b] = score_now[b]
                        for s_idx, opt_map in enumerate(slot_opt_tensors):
                            for pname, raw in opt_map.items():
                                best_snapshot[s_idx][pname][b] = raw.detach()[b]

        if progress_cb is not None and (step == 1 or step % 2 == 0 or step == steps):
            progress_cb(step, steps, float(best_scores.max().item()))

    max_eq_g = 12.5 + 4.5 * max(0.0, min(1.0, float(explore)))
    max_eq_q = 4.2 + 1.5 * max(0.0, min(1.0, float(explore)))
    out_chains: List[List[Dict[str, Any]]] = []
    with torch.no_grad():
        for b in range(k):
            built = copy.deepcopy(chains[b])
            for s_idx, eff in enumerate(sig):
                orig_idx = active_indices[b][s_idx]
                specs = PARAM_SPECS[eff]
                p_out: Dict[str, float] = {}
                for pname, spec in specs.items():
                    if pname in best_snapshot[s_idx]:
                        u = torch.sigmoid(best_snapshot[s_idx][pname][b])
                        val = float(denormalize_tensor(u, spec).item())
                        if eff == "eq" and pname.endswith("_gain_db"):
                            val = max(-max_eq_g, min(max_eq_g, val))
                        if eff == "eq" and pname.endswith("_q_factor"):
                            val = min(max_eq_q, val)
                        p_out[pname] = val
                    else:
                        p_out[pname] = float(slot_fixed_vals[s_idx][pname][b].item())
                built[orig_idx] = {
                    "instance_id": chains[b][orig_idx]["instance_id"],
                    "effect_type": eff,
                    "bypassed": False,
                    "parameters": p_out,
                }
            out_chains.append(normalize_chain_params(built))
    return out_chains


def optimize_chains_batched(
    fx_clap: FXClapModel,
    dry_window: torch.Tensor,
    text_emb: torch.Tensor,
    seed_chains: Sequence[List[Dict[str, Any]]],
    sr: int = CLAP_SAMPLE_RATE,
    steps: int = 64,
    lr: float = 0.05,
    anchor_weight: float = 0.10,
    rms_weight: float = 0.25,
    stereo_weight: float = 0.25,
    dry_fx_emb: Optional[torch.Tensor] = None,
    fast: bool = True,
    ensemble_loss: bool = False,
    explore: float = 0.0,
    avoid_chains: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[List[Dict[str, Any]]]:
    device = fx_clap.device
    dry, _ = ensure_stereo_batch(dry_window.to(device=device, dtype=torch.float32))
    z_txt = F.normalize(text_emb.to(device=device, dtype=torch.float32).reshape(1, -1), dim=-1)
    if dry_fx_emb is not None:
        z_dry = F.normalize(dry_fx_emb.to(device=device, dtype=torch.float32).reshape(1, -1), dim=-1).detach()
    else:
        with torch.no_grad():
            dry_mel = fx_clap.frontend(dry)
            z_dry = fx_clap.encode_mel_wet(dry_mel, normalize=True).detach()

    groups: Dict[Tuple[str, ...], List[int]] = {}
    for idx, ch in enumerate(seed_chains):
        sig = _chain_signature(ch)
        groups.setdefault(sig, []).append(idx)

    results: List[Optional[List[Dict[str, Any]]]] = [None] * len(seed_chains)
    for sig, indices in groups.items():
        if cancel_check is not None and cancel_check():
            for idx in indices:
                results[idx] = normalize_chain_params(copy.deepcopy(seed_chains[idx]))
            continue
        if not sig:
            for idx in indices:
                results[idx] = normalize_chain_params(copy.deepcopy(seed_chains[idx]))
            continue
        sub_chains = [normalize_chain_params(seed_chains[i]) for i in indices]
        opt_sub = _optimize_homogeneous_group(
            fx_clap=fx_clap,
            dry_window=dry,
            z_dry=z_dry,
            z_text=z_txt,
            chains=sub_chains,
            sr=sr,
            steps=steps,
            lr=lr,
            anchor_weight=anchor_weight,
            rms_weight=rms_weight,
            stereo_weight=stereo_weight,
            fast=fast,
            ensemble_loss=ensemble_loss,
            explore=explore,
            avoid_chains=avoid_chains,
            progress_cb=progress_cb if len(indices) == max(len(v) for v in groups.values()) else None,
            cancel_check=cancel_check,
        )
        for idx, ch_out in zip(indices, opt_sub):
            results[idx] = ch_out

    return [r if r is not None else [] for r in results]
