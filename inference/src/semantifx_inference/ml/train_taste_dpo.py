import argparse
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .._generated_effects import MAX_INSTANCES_PER_TYPE
from ..engine.local_engine import resolve_checkpoint_paths, resolve_turbo_checkpoint_path
from .clap_frontend import CLAP_SAMPLE_RATE
from .fx_turbo import FXTurboNet, PersonalTasteAdapter
from .param_codec import (
    INSTANCE_CLAP_OPT_MASK,
    encode_chain,
    normalize_chain_params,
)
from .taste_store import (
    TasteStore,
    compute_schema_fingerprint,
    default_taste_adapter_path,
    default_taste_log_path,
)
from .train_fx_turbo import _lr_correlation, render_u_candidates_differentiable

SEED_SOURCES = frozenset({"prior_instant", "qwen_seed", "refine_seed"})


def select_taste_train_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def build_sanity_probe_bank(
    sr: int = CLAP_SAMPLE_RATE,
    duration_s: float = 1.0,
    levels_dbfs: Tuple[float, ...] = (-18.0, -8.0),
    device: torch.device | str = "cpu",
) -> List[torch.Tensor]:
    n = max(1024, int(round(sr * duration_s)))
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    freqs = (110.0, 220.0, 330.0, 440.0, 660.0, 880.0, 1320.0, 1760.0, 2640.0, 3520.0, 5280.0, 7040.0)
    left = torch.zeros(n, dtype=torch.float32)
    right = torch.zeros(n, dtype=torch.float32)
    for idx, f in enumerate(freqs):
        amp = 1.0 / (1.0 + 0.35 * idx)
        left = left + amp * torch.sin(2.0 * math.pi * f * t + 0.17 * idx)
        right = right + amp * torch.sin(2.0 * math.pi * f * t + 0.17 * idx + 0.25)

    for onset_s in (0.05, 0.30, 0.55):
        env = torch.exp(-torch.clamp_min(t - onset_s, 0.0) * 35.0) * (t >= onset_s).to(torch.float32)
        burst = env * (torch.sin(2.0 * math.pi * 180.0 * t) + 0.6 * torch.sin(2.0 * math.pi * 1400.0 * t))
        left = left + 1.4 * burst
        right = right + 1.25 * burst

    base = torch.stack([left, right], dim=0)
    rms = torch.sqrt(base.square().mean() + 1e-12)
    base = base / rms

    probes: List[torch.Tensor] = []
    for db in levels_dbfs:
        target_rms = 10.0 ** (float(db) / 20.0)
        scaled = torch.clamp(base * target_rms, -0.95, 0.95).unsqueeze(0).to(device=device, dtype=torch.float32)
        probes.append(scaled)
    return probes


def _differentiable_sanity_penalty(
    dry: torch.Tensor,
    wet_raw: torch.Tensor,
    reg: torch.Tensor,
    peak_limit: float = 0.99,
) -> torch.Tensor:
    peak = wet_raw.abs().amax(dim=(-2, -1))
    clip_pen = torch.clamp(F.relu(peak - peak_limit).square() * 2.0, max=2.0)
    wet = torch.clamp(wet_raw, -1.5, 1.5)

    dry_rms = torch.sqrt(dry.square().mean() + 1e-12).detach()
    wet_rms = torch.sqrt(wet.square().mean(dim=(-2, -1)) + 1e-12)
    if float(dry_rms.item()) > 1e-3:
        rms_ratio_db = 20.0 * torch.log10((wet_rms + 1e-8) / (dry_rms + 1e-8))
        rms_pen = torch.clamp(F.relu(rms_ratio_db.abs() - 12.0).square() * 0.02, max=0.5)
        silence_pen = torch.clamp(
            F.relu(0.05 * dry_rms - wet_rms).square() / (dry_rms.square() + 1e-6) * 2.0,
            max=0.8,
        )
    else:
        rms_pen = torch.zeros_like(reg)
        silence_pen = torch.zeros_like(reg)

    dry_corr = float(_lr_correlation(dry)[0].detach().item())
    if dry_corr > -0.1:
        corr_pen = torch.clamp(F.relu(-0.48 - _lr_correlation(wet)).square() * 0.5, max=0.5)
    else:
        corr_pen = torch.zeros_like(reg)

    return torch.clamp(reg, max=0.25) + clip_pen + rms_pen + silence_pen + corr_pen


def prepare_taste_examples(
    records: Sequence[Mapping[str, Any]],
    turbo: FXTurboNet,
    text_encoder: Optional[Callable[[str], torch.Tensor]] = None,
    strict_fingerprints: bool = False,
    expected_fx_clap_fp: Optional[str] = None,
    min_rep_delta_l2: float = 1e-3,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    base_fp = turbo.base_fingerprint()
    clap_mask = torch.tensor(INSTANCE_CLAP_OPT_MASK, dtype=torch.float32)

    examples: List[Dict[str, Any]] = []
    stats: Dict[str, int] = {
        "total_seen": len(records),
        "used_settled_edit": 0,
        "used_accepted_as_is": 0,
        "telemetry_rejected_preview": 0,
        "skipped_non_representable": 0,
        "skipped_missing_features": 0,
        "skipped_fingerprint_mismatch": 0,
    }

    for rec in records:
        sig = str(rec.get("signal_type", ""))
        if sig == "rejected_preview":
            stats["telemetry_rejected_preview"] += 1
            continue
        if sig not in ("settled_edit", "accepted_as_is"):
            continue

        if strict_fingerprints:
            rec_turbo_fp = str(rec.get("base_turbo_fingerprint") or "")
            if rec_turbo_fp and rec_turbo_fp != base_fp:
                stats["skipped_fingerprint_mismatch"] += 1
                continue
            rec_clap_fp = str(rec.get("fx_clap_fingerprint") or "")
            if expected_fx_clap_fp and rec_clap_fp and rec_clap_fp != expected_fx_clap_fp:
                stats["skipped_fingerprint_mismatch"] += 1
                continue

        dry_stats_raw = rec.get("dry_stats") or []
        dry_fx_raw = rec.get("dry_fx_emb") or []
        dry_van_raw = rec.get("dry_van_emb") or []
        text_emb_raw = rec.get("text_emb") or []

        if (
            len(dry_stats_raw) != turbo.stats_dim
            or len(dry_fx_raw) != turbo.audio_dim
            or len(dry_van_raw) != turbo.audio_dim
        ):
            stats["skipped_missing_features"] += 1
            continue

        if len(text_emb_raw) == turbo.text_dim:
            z_text = torch.tensor(text_emb_raw, dtype=torch.float32)
        elif text_encoder is not None and rec.get("prompt"):
            z_text = text_encoder(str(rec["prompt"])).detach().cpu().float().reshape(-1)
            if z_text.numel() != turbo.text_dim:
                stats["skipped_missing_features"] += 1
                continue
        else:
            stats["skipped_missing_features"] += 1
            continue

        sug_chain = normalize_chain_params(rec.get("suggested_chain") or [])
        set_chain = normalize_chain_params(rec.get("settled_chain") or [])
        seed_raw = rec.get("seed_chain") or []
        seed_chain = normalize_chain_params(seed_raw) if seed_raw else sug_chain
        if not sug_chain or not set_chain:
            stats["skipped_non_representable"] += 1
            continue

        enc_sug = encode_chain(sug_chain)
        enc_set = encode_chain(set_chain)
        enc_seed = encode_chain(seed_chain)

        both_active = enc_sug["instance_active_mask"] * enc_set["instance_active_mask"] * enc_seed["instance_active_mask"]
        loss_mask = torch.maximum(enc_sug["instance_loss_mask"], enc_set["instance_loss_mask"])
        rep_mask = both_active * loss_mask * clap_mask
        if float(rep_mask.sum().item()) < 0.5:
            stats["skipped_non_representable"] += 1
            continue

        u_sug = enc_sug["instance_param_vec"]
        u_set = enc_set["instance_param_vec"]
        is_settled = sig == "settled_edit"
        if is_settled:
            rep_delta = float(((u_set - u_sug).square() * rep_mask).sum().sqrt().item())
            if rep_delta <= min_rep_delta_l2:
                stats["skipped_non_representable"] += 1
                continue
            stats["used_settled_edit"] += 1
        else:
            u_set = u_sug.clone()
            stats["used_accepted_as_is"] += 1

        source = str(rec.get("source") or "")
        if source in SEED_SOURCES or not seed_raw:
            cand_idx = 0
        else:
            cand_idx = max(0, min(turbo.num_candidates - 1, int(rec.get("candidate_index", 0))))

        eff_list = [item["effect_type"] for item in seed_chain if not item.get("bypassed", False)]
        examples.append(
            {
                "z_text": z_text,
                "z_dry_fx": torch.tensor(dry_fx_raw, dtype=torch.float32),
                "z_dry_van": torch.tensor(dry_van_raw, dtype=torch.float32),
                "dry_stats": torch.tensor(dry_stats_raw, dtype=torch.float32),
                "effect_counts": enc_seed["effect_counts"],
                "order_positions": enc_seed["order_positions"],
                "u_prior": enc_seed["instance_param_vec"],
                "u_sug": u_sug,
                "u_set": u_set,
                "rep_mask": rep_mask,
                "is_settled": is_settled,
                "cand_idx": cand_idx,
                "effect_types": eff_list,
            }
        )

    return examples, stats


@torch.no_grad()
def _extract_frozen_base_features(
    turbo: FXTurboNet,
    examples: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    dev = turbo.text_norm.weight.device
    z_text = torch.stack([e["z_text"] for e in examples], dim=0).to(device=dev, dtype=torch.float32)
    z_dry_fx = torch.stack([e["z_dry_fx"] for e in examples], dim=0).to(device=dev, dtype=torch.float32)
    z_dry_van = torch.stack([e["z_dry_van"] for e in examples], dim=0).to(device=dev, dtype=torch.float32)
    dry_stats = torch.stack([e["dry_stats"] for e in examples], dim=0).to(device=dev, dtype=torch.float32)
    counts = torch.stack([e["effect_counts"] for e in examples], dim=0).to(device=dev, dtype=torch.float32)
    counts_norm = counts / float(MAX_INSTANCES_PER_TYPE)
    ord_pos = torch.stack([e["order_positions"] for e in examples], dim=0).to(device=dev, dtype=torch.float32)
    u_raw = turbo._normalize_u_prior(
        torch.stack([e["u_prior"] for e in examples], dim=0),
        dev,
    )
    cand_indices = torch.tensor([int(e["cand_idx"]) for e in examples], device=dev, dtype=torch.long)

    t = turbo.text_norm(F.normalize(z_text, dim=-1))
    dfx = turbo.dry_fx_norm(F.normalize(z_dry_fx, dim=-1))
    dvan = turbo.dry_van_norm(F.normalize(z_dry_van, dim=-1))
    s = turbo.stats_proj(torch.nan_to_num(dry_stats, nan=0.0, posinf=0.0, neginf=0.0))
    u0 = torch.clamp(u_raw, 1e-4, 1.0 - 1e-4)

    cond = turbo.cond_proj(torch.cat([t, dfx, dvan, s], dim=-1))
    h = turbo.state_proj(torch.cat([u0, counts_norm, ord_pos, cond], dim=-1))
    for block in turbo.blocks:
        h = block(h, cond)
    h = turbo.out_norm(h)

    bsz = h.shape[0]
    raw_delta = turbo.delta_head(h).view(bsz, turbo.num_candidates, turbo.param_dim)
    base_delta = turbo.max_delta * torch.tanh(raw_delta / turbo.max_delta)
    param_mask = turbo._active_param_mask(counts)
    masked_base_delta = base_delta * param_mask.unsqueeze(1)
    u0_logit = torch.log(u0 / (1.0 - u0))
    base_logits_all = u0_logit.unsqueeze(1) + masked_base_delta
    batch_idx = torch.arange(bsz, device=dev)
    base_logits_sel = base_logits_all[batch_idx, cand_indices]

    return {
        "h": h.detach().to(device=device, dtype=torch.float32),
        "cond": cond.detach().to(device=device, dtype=torch.float32),
        "base_logits": base_logits_sel.detach().to(device=device, dtype=torch.float32),
        "param_mask": param_mask.detach().to(device=device, dtype=torch.float32),
        "u_prior": u_raw.detach().to(device=device, dtype=torch.float32),
        "u_sug": torch.stack([e["u_sug"] for e in examples], dim=0).to(device=device, dtype=torch.float32),
        "u_set": torch.stack([e["u_set"] for e in examples], dim=0).to(device=device, dtype=torch.float32),
        "rep_mask": torch.stack([e["rep_mask"] for e in examples], dim=0).to(device=device, dtype=torch.float32),
        "is_settled": torch.tensor([1.0 if e["is_settled"] else 0.0 for e in examples], device=device, dtype=torch.float32),
    }


def train_taste_adapter(
    turbo: FXTurboNet,
    records: Sequence[Mapping[str, Any]],
    output_path: Optional[str | Path] = None,
    device: Optional[str | torch.device] = None,
    text_encoder: Optional[Callable[[str], torch.Tensor]] = None,
    rank: int = 32,
    max_taste_delta: float = 1.8,
    epochs: int = 80,
    batch_size: int = 16,
    lr: float = 4e-3,
    weight_decay: float = 1e-3,
    beta: float = 1.0,
    sigma: float = 1.0,
    dpo_weight: float = 0.35,
    edit_weight: float = 2.0,
    kl_weight: float = 0.015,
    sanity_weight: float = 0.5,
    accepted_as_is_weight: float = 0.25,
    sanity_every: int = 8,
    sanity_batch_size: int = 2,
    enable_dsp_sanity: bool = True,
    strict_fingerprints: bool = False,
    expected_fx_clap_fp: Optional[str] = None,
    seed: int = 42,
    attach_to_turbo: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    train_dev = torch.device(device) if device is not None else select_taste_train_device()

    turbo.eval()
    for p in turbo.parameters():
        p.requires_grad_(False)

    examples, prep_stats = prepare_taste_examples(
        records=records,
        turbo=turbo,
        text_encoder=text_encoder,
        strict_fingerprints=strict_fingerprints,
        expected_fx_clap_fp=expected_fx_clap_fp,
    )
    if prep_stats["used_settled_edit"] == 0:
        return {
            "trained": False,
            "reason": "no_representable_settled_edits",
            "prep_stats": prep_stats,
            "elapsed_s": time.perf_counter() - t0,
        }

    cached = _extract_frozen_base_features(turbo, examples, device=train_dev)
    effect_lists = [e["effect_types"] for e in examples]

    rng = random.Random(int(seed))
    torch.manual_seed(int(seed))

    adapter = PersonalTasteAdapter(
        d_model=turbo.d_model,
        param_dim=turbo.param_dim,
        rank=int(rank),
        max_taste_delta=float(max_taste_delta),
    ).to(train_dev)
    adapter.train()

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

    dsp_dev = train_dev if train_dev.type in ("cuda", "cpu") else torch.device("cpu")
    probe_bank = build_sanity_probe_bank(sr=CLAP_SAMPLE_RATE, duration_s=1.0, device=dsp_dev) if enable_dsp_sanity else []

    settled_indices = [i for i, e in enumerate(examples) if e["is_settled"]]
    as_is_indices = [i for i, e in enumerate(examples) if not e["is_settled"]]

    final_metrics: Dict[str, float] = {}
    sigma_sq = float(sigma) * float(sigma)
    inv_2_sigma_sq = 1.0 / (2.0 * sigma_sq)

    for epoch in range(int(epochs)):
        rng.shuffle(settled_indices)
        rng.shuffle(as_is_indices)

        max_as_is = min(len(as_is_indices), len(settled_indices))
        epoch_indices = list(settled_indices) + list(as_is_indices[:max_as_is])
        rng.shuffle(epoch_indices)

        run_sanity_this_epoch = bool(
            enable_dsp_sanity
            and probe_bank
            and ((epoch % max(1, int(sanity_every)) == 0) or (epoch == int(epochs) - 1))
        )

        ep_loss = 0.0
        ep_dpo = 0.0
        ep_edit = 0.0
        ep_kl = 0.0
        ep_sanity = 0.0
        n_batches = 0

        for start in range(0, len(epoch_indices), max(1, int(batch_size))):
            b_idx_list = epoch_indices[start : start + max(1, int(batch_size))]
            b_idx = torch.tensor(b_idx_list, device=train_dev, dtype=torch.long)

            h_b = cached["h"][b_idx]
            cond_b = cached["cond"][b_idx]
            z_ref_b = cached["base_logits"][b_idx]
            param_mask_b = cached["param_mask"][b_idx]
            u_prior_b = cached["u_prior"][b_idx]
            u_sug_b = cached["u_sug"][b_idx]
            u_set_b = cached["u_set"][b_idx]
            rep_mask_b = cached["rep_mask"][b_idx]
            is_set_b = cached["is_settled"][b_idx]

            t_delta = adapter(h_b, cond_b)
            masked_t = t_delta * rep_mask_b
            z_theta = z_ref_b + masked_t
            u_theta = torch.sigmoid(z_theta)

            u_win_c = torch.clamp(u_set_b, 1e-2, 1.0 - 1e-2)
            u_lose_c = torch.clamp(u_sug_b, 1e-2, 1.0 - 1e-2)
            z_win = torch.log(u_win_c / (1.0 - u_win_c))
            z_lose = torch.log(u_lose_c / (1.0 - u_lose_c))

            set_rows = is_set_b > 0.5
            if bool(set_rows.any().item()):
                dir_vec = (z_win[set_rows] - z_lose[set_rows]) * rep_mask_b[set_rows]
                k_act = rep_mask_b[set_rows].sum(dim=-1).clamp_min(1.0)
                dir_scale = (dir_vec.norm(dim=-1) / torch.sqrt(k_act)).clamp_min(1.0)
                dir_norm = dir_vec / dir_scale.unsqueeze(-1)
                margin = (float(beta) / sigma_sq) * (masked_t[set_rows] * dir_norm).sum(dim=-1)
                l_dpo = (-F.logsigmoid(margin)).mean()
            else:
                l_dpo = torch.zeros((), device=train_dev)

            edited_mask = ((u_set_b - u_sug_b).abs() > 0.02).to(torch.float32) * rep_mask_b
            param_w = rep_mask_b * (1.0 + 2.0 * edited_mask * is_set_b.unsqueeze(-1))
            row_w = torch.where(
                set_rows,
                torch.ones_like(is_set_b),
                torch.full_like(is_set_b, float(accepted_as_is_weight)),
            )
            huber = F.smooth_l1_loss(u_theta, u_set_b, beta=0.05, reduction="none")
            l_edit_per = (huber * param_w).sum(dim=-1) / param_w.sum(dim=-1).clamp_min(1.0)
            l_edit = (l_edit_per * row_w).sum() / row_w.sum().clamp_min(1.0)

            kl_per = masked_t.square().sum(dim=-1) * inv_2_sigma_sq
            l_kl = kl_per.mean()

            l_sanity = torch.zeros((), device=train_dev)
            if run_sanity_this_epoch and n_batches == 0:
                u_full = torch.where(
                    param_mask_b > 0.5,
                    torch.sigmoid(z_ref_b + t_delta * param_mask_b),
                    u_prior_b,
                )
                k_san = min(int(sanity_batch_size), len(b_idx_list))
                san_terms: List[torch.Tensor] = []
                for local_i in range(k_san):
                    effs_i = effect_lists[b_idx_list[local_i]]
                    if not effs_i:
                        continue
                    u_row = u_full[local_i : local_i + 1].to(dsp_dev)
                    for probe in probe_bank:
                        wet_raw, reg_val = render_u_candidates_differentiable(
                            probe,
                            CLAP_SAMPLE_RATE,
                            effs_i,
                            u_row,
                            fast=True,
                        )
                        pen = _differentiable_sanity_penalty(probe, wet_raw, reg_val, peak_limit=0.99)
                        san_terms.append(pen.mean().to(train_dev))
                if san_terms:
                    l_sanity = torch.stack(san_terms).mean()

            loss = (
                float(dpo_weight) * l_dpo
                + float(edit_weight) * l_edit
                + float(kl_weight) * l_kl
                + float(sanity_weight) * l_sanity
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=2.0)
            optimizer.step()

            ep_loss += float(loss.detach().item())
            ep_dpo += float(l_dpo.detach().item())
            ep_edit += float(l_edit.detach().item())
            ep_kl += float(l_kl.detach().item())
            ep_sanity += float(l_sanity.detach().item())
            n_batches += 1

        scheduler.step()
        if n_batches > 0:
            final_metrics = {
                "loss": ep_loss / n_batches,
                "dpo_loss": ep_dpo / n_batches,
                "edit_loss": ep_edit / n_batches,
                "kl_loss": ep_kl / n_batches,
                "sanity_loss": ep_sanity / n_batches,
            }

    adapter.eval()
    elapsed_s = time.perf_counter() - t0
    meta = {
        "edits_trained": int(prep_stats["used_settled_edit"]),
        "accepted_as_is_used": int(prep_stats["used_accepted_as_is"]),
        "trained_at": float(time.time()),
        "elapsed_s": round(float(elapsed_s), 3),
        "schema_fingerprint": compute_schema_fingerprint(),
        "final_loss": round(float(final_metrics.get("loss", 0.0)), 6),
        "final_edit_loss": round(float(final_metrics.get("edit_loss", 0.0)), 6),
        "final_kl_loss": round(float(final_metrics.get("kl_loss", 0.0)), 6),
    }

    saved_path: Optional[Path] = None
    if attach_to_turbo:
        turbo.set_taste_adapter(adapter, strength=1.0, meta=meta)
        if output_path is not None:
            saved_path = turbo.save_taste_adapter(output_path, meta=meta)
    elif output_path is not None:
        prev_adapter = turbo.taste_adapter
        prev_strength = turbo.taste_strength
        prev_meta = dict(turbo.taste_adapter_meta)
        turbo.set_taste_adapter(adapter, strength=1.0, meta=meta)
        saved_path = turbo.save_taste_adapter(output_path, meta=meta)
        turbo.taste_adapter = prev_adapter
        turbo.taste_strength = prev_strength
        turbo.taste_adapter_meta = prev_meta

    return {
        "trained": True,
        "adapter": adapter,
        "output_path": str(saved_path) if saved_path is not None else "",
        "edits_trained": int(prep_stats["used_settled_edit"]),
        "prep_stats": prep_stats,
        "metrics": final_metrics,
        "elapsed_s": float(elapsed_s),
        "param_count": int(sum(p.numel() for p in adapter.parameters())),
        "artifact_bytes": int(saved_path.stat().st_size) if (saved_path is not None and saved_path.exists()) else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--taste-log", type=str, default=str(default_taste_log_path()))
    parser.add_argument("--output", type=str, default=str(default_taste_adapter_path()))
    parser.add_argument("--fx-turbo-path", type=str, default=None)
    parser.add_argument("--fx-clap-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--no-dsp-sanity", action="store_true")
    args = parser.parse_args()

    turbo_path = resolve_turbo_checkpoint_path(args.fx_turbo_path)
    dev = select_taste_train_device(args.device)
    turbo = FXTurboNet.load_checkpoint(turbo_path, map_location=dev)
    store = TasteStore(log_path=args.taste_log, adapter_path=args.output)
    records = store.read_all()

    text_encoder = None
    needs_text = any(
        str(r.get("signal_type")) in ("settled_edit", "accepted_as_is")
        and len(r.get("text_emb") or []) != turbo.text_dim
        for r in records
    )
    if needs_text:
        from .fx_clap import FXClapModel

        clap_dir, _ = resolve_checkpoint_paths(args.fx_clap_dir, None)
        adapter_dir = clap_dir if (clap_dir / "fx_clap_adapter.pt").exists() else None
        fx_clap = FXClapModel.from_pretrained(adapter_dir=adapter_dir, device=dev, local_files_only=True)
        fx_clap.eval()
        text_encoder = lambda prompt: fx_clap.encode_text(prompt, normalize=True)

    res = train_taste_adapter(
        turbo=turbo,
        records=records,
        output_path=args.output,
        device=dev,
        text_encoder=text_encoder,
        rank=args.rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        enable_dsp_sanity=not args.no_dsp_sanity,
    )
    print(
        "trained=%s edits=%d elapsed=%.2fs bytes=%d"
        % (
            res["trained"],
            int(res.get("edits_trained", 0)),
            float(res.get("elapsed_s", 0.0)),
            int(res.get("artifact_bytes", 0)),
        )
    )


if __name__ == "__main__":
    main()
