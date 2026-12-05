import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .fx_prior import FXPriorNet
from .param_codec import (
    INSTANCE_PARAM_DIM,
    MAX_PRIOR_SLOTS,
    NEUTRAL_NORM_VEC,
    NUM_EFFECT_TYPES,
    PAD_TOKEN,
    PARAM_DIM,
    STOP_TOKEN,
)


def load_prior_tensors(dataset_dir: str, split: str) -> TensorDataset:
    dpath = Path(dataset_dir)
    clips_cache = torch.load(dpath / "clips_cache.pt", map_location="cpu", weights_only=False)
    dry_embs_all: torch.Tensor = clips_cache["dry_embs"].float()
    dry_stats_all: torch.Tensor = clips_cache["dry_stats"].float()

    shard_paths = sorted(dpath.glob("%s_shard_*.pt" % split))
    if not shard_paths:
        raise FileNotFoundError("No shards found for split %r in %s" % (split, dataset_dir))

    clip_idx_list: List[torch.Tensor] = []
    txt_list: List[torch.Tensor] = []
    seq_list: List[torch.Tensor] = []
    cnt_list: List[torch.Tensor] = []
    ord_list: List[torch.Tensor] = []
    param_list: List[torch.Tensor] = []
    lmask_list: List[torch.Tensor] = []
    is_cre_list: List[torch.Tensor] = []
    for sp in shard_paths:
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        n = int(sh["clip_idx"].shape[0])
        clip_idx_list.append(sh["clip_idx"])
        txt_list.append(sh["text_embs"].float())
        seq_list.append(sh["seq_tokens"])
        cnt_list.append(sh.get("effect_counts", sh["effect_multihot"]).float())
        ord_list.append(sh.get("order_positions", torch.zeros((n, NUM_EFFECT_TYPES), dtype=torch.float32)).float())
        if "instance_param_vecs" in sh:
            param_list.append(sh["instance_param_vecs"].float())
            lmask_list.append(sh["instance_loss_masks"].float())
        else:
            neut = torch.tensor(NEUTRAL_NORM_VEC, dtype=torch.float32).unsqueeze(0).expand(n, -1)
            param_list.append(torch.cat([sh["param_vecs"].float(), neut], dim=-1))
            lmask_list.append(torch.cat([sh["loss_masks"].float(), torch.zeros((n, PARAM_DIM))], dim=-1))
        stypes = sh.get("source_types", ["single"] * n)
        is_cre_list.append(torch.tensor([str(s).startswith("creative_") for s in stypes], dtype=torch.bool))

    clip_idx = torch.cat(clip_idx_list, dim=0)
    text_embs = torch.cat(txt_list, dim=0)
    dry_embs = dry_embs_all[clip_idx]
    dry_stats = dry_stats_all[clip_idx]
    seq_tokens = torch.cat(seq_list, dim=0)
    effect_counts = torch.cat(cnt_list, dim=0)
    order_positions = torch.cat(ord_list, dim=0)
    param_vecs = torch.cat(param_list, dim=0)
    loss_masks = torch.cat(lmask_list, dim=0)
    is_creative = torch.cat(is_cre_list, dim=0)
    return TensorDataset(
        text_embs,
        dry_embs,
        dry_stats,
        seq_tokens,
        effect_counts,
        order_positions,
        param_vecs,
        loss_masks,
        is_creative,
    )


def compute_prior_loss(
    out: Dict[str, torch.Tensor],
    seq_tokens: torch.Tensor,
    param_vecs: torch.Tensor,
    loss_masks: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    seq_logits = out["seq_logits"]
    seq_loss = F.cross_entropy(
        seq_logits.reshape(-1, seq_logits.shape[-1]),
        seq_tokens.reshape(-1),
        ignore_index=PAD_TOKEN,
        label_smoothing=0.02,
    )

    pi_logits = out["pi_logits"]
    mu = out["mu"]
    log_sigma = out["log_sigma"]
    sigma = log_sigma.exp()

    if param_vecs.shape[-1] == PARAM_DIM and mu.shape[-1] == INSTANCE_PARAM_DIM:
        pad_p = torch.zeros((param_vecs.shape[0], PARAM_DIM), device=param_vecs.device, dtype=param_vecs.dtype)
        param_vecs = torch.cat([param_vecs, pad_p], dim=-1)
        loss_masks = torch.cat([loss_masks, torch.zeros_like(pad_p)], dim=-1)

    target = param_vecs.unsqueeze(1)
    mask = loss_masks.unsqueeze(1)
    active_count = mask.sum(dim=-1)
    has_active = active_count[:, 0] > 0.5

    log_2pi = math.log(2.0 * math.pi)
    z = (target - mu) / (sigma + 1e-6)
    per_param_logp = -0.5 * (z.square() + 2.0 * log_sigma + log_2pi)
    mode_logp = (per_param_logp * mask).sum(dim=-1) / active_count.clamp_min(1.0)
    log_pi = F.log_softmax(pi_logits, dim=-1)
    mix_logp = torch.logsumexp(log_pi + mode_logp, dim=-1)

    if has_active.any():
        nll_loss = (-mix_logp[has_active]).mean()
        probs = F.softmax(pi_logits[has_active], dim=-1)
        mean_pi = probs.mean(dim=0)
        pi_entropy = -(mean_pi * torch.log(mean_pi.clamp_min(1e-8))).sum()
        balance_reg = -0.04 * pi_entropy
    else:
        nll_loss = torch.zeros((), device=seq_logits.device)
        balance_reg = torch.zeros((), device=seq_logits.device)

    total_loss = seq_loss + 1.25 * nll_loss + balance_reg

    with torch.no_grad():
        best_mode = pi_logits.argmax(dim=-1)
        bsz = mu.shape[0]
        top_mu = mu[torch.arange(bsz, device=mu.device), best_mode]
        abs_err = (top_mu - param_vecs).abs() * loss_masks
        per_sample_top = abs_err.sum(dim=-1) / loss_masks.sum(dim=-1).clamp_min(1.0)
        top_mae = float(per_sample_top[has_active].mean()) if has_active.any() else 0.0

        all_mae = ((mu - target).abs() * mask).sum(dim=-1) / active_count.clamp_min(1.0)
        best4_mae = float(all_mae.min(dim=-1).values[has_active].mean()) if has_active.any() else 0.0

    return total_loss, {
        "loss": float(total_loss.detach()),
        "seq_loss": float(seq_loss.detach()),
        "nll_loss": float(nll_loss.detach()),
        "top_mae": top_mae,
        "best4_mae": best4_mae,
    }


@torch.no_grad()
def evaluate_prior(model: FXPriorNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "seq_loss": 0.0, "nll_loss": 0.0, "top_mae": 0.0, "best4_mae": 0.0}
    n_batches = 0
    exact_matches = 0
    f1_sum = 0.0
    total_samples = 0
    studio_f1_sum = 0.0
    studio_samples = 0
    creative_f1_sum = 0.0
    creative_samples = 0

    for text_e, dry_e, dry_s, seq_t, cnt, ord_p, pvec, lmask, is_cre in loader:
        text_e = text_e.to(device)
        dry_e = dry_e.to(device)
        dry_s = dry_s.to(device)
        seq_t = seq_t.to(device)
        cnt = cnt.to(device)
        ord_p = ord_p.to(device)
        pvec = pvec.to(device)
        lmask = lmask.to(device)

        out = model(text_e, dry_e, dry_s, seq_t, cnt, effect_counts=cnt, order_positions=ord_p)
        _loss, metrics = compute_prior_loss(out, seq_t, pvec, lmask)
        for k, v in metrics.items():
            sums[k] += v
        n_batches += 1

        ctx = model.encode_context(text_e, dry_e, dry_s)
        pred_seqs, pred_cnt = model.decode_sequence(ctx, sample=False, max_steps=8)
        for i in range(seq_t.shape[0]):
            gold_effs = [int(t) for t in seq_t[i].tolist() if 0 <= int(t) < NUM_EFFECT_TYPES]
            gold_set = set(gold_effs)
            pred_set = set(idx for idx in range(NUM_EFFECT_TYPES) if pred_cnt[i, idx] > 0.5)
            if not gold_set and not pred_set:
                f1 = 1.0
            elif gold_set or pred_set:
                inter = len(gold_set & pred_set)
                f1 = (2.0 * inter) / (len(gold_set) + len(pred_set))
            else:
                f1 = 0.0
            f1_sum += f1
            if bool(is_cre[i].item()):
                creative_f1_sum += f1
                creative_samples += 1
            else:
                studio_f1_sum += f1
                studio_samples += 1
            if len(pred_seqs[i]) == len(gold_effs) and gold_set == pred_set:
                exact_matches += 1
            total_samples += 1

    avg = {("val_" + k): v / max(1, n_batches) for k, v in sums.items()}
    avg["val_effect_f1"] = f1_sum / max(1, total_samples)
    avg["val_studio_effect_f1"] = studio_f1_sum / max(1, studio_samples)
    avg["val_creative_effect_f1"] = creative_f1_sum / max(1, creative_samples)
    avg["val_set_len_exact"] = exact_matches / max(1, total_samples)
    return avg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="/home/obo/data/semantifx_v2/dataset_v23")
    parser.add_argument("--output-dir", type=str, default="/home/obo/data/semantifx_v2/checkpoints/fx_prior")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    train_ds = load_prior_tensors(args.dataset_dir, "train")
    val_ds = load_prior_tensors(args.dataset_dir, "val")
    test_ds = load_prior_tensors(args.dataset_dir, "test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = FXPriorNet(text_dim=512, audio_dim=512, stats_dim=10, d_model=384, ff_dim=640, num_modes=4, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("FXPriorNet params: %.2fM (%d) | train=%d val=%d test=%d" % (n_params / 1e6, n_params, len(train_ds), len(val_ds), len(test_ds)), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_score = -1e9
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_seq = 0.0
        tr_nll = 0.0
        tr_mae = 0.0
        n_b = 0
        for text_e, dry_e, dry_s, seq_t, cnt, ord_p, pvec, lmask, _is_cre in train_loader:
            text_e = text_e.to(device)
            dry_e = dry_e.to(device)
            dry_s = dry_s.to(device)
            seq_t = seq_t.to(device)
            cnt = cnt.to(device)
            ord_p = ord_p.to(device)
            pvec = pvec.to(device)
            lmask = lmask.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(text_e, dry_e, dry_s, seq_t, cnt, effect_counts=cnt, order_positions=ord_p)
            loss, m = compute_prior_loss(out, seq_t, pvec, lmask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()

            tr_loss += m["loss"]
            tr_seq += m["seq_loss"]
            tr_nll += m["nll_loss"]
            tr_mae += m["top_mae"]
            n_b += 1

        scheduler.step()
        val_m = evaluate_prior(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": tr_loss / max(1, n_b),
            "train_seq": tr_seq / max(1, n_b),
            "train_nll": tr_nll / max(1, n_b),
            "train_mae": tr_mae / max(1, n_b),
            **val_m,
            "elapsed_s": time.time() - t0,
        }
        history.append(row)
        val_score = val_m["val_effect_f1"] - 1.5 * val_m["val_top_mae"] - 0.05 * max(0.0, val_m["val_loss"])
        if epoch == 1 or epoch % 5 == 0 or val_score > best_val_score:
            print(
                "Epoch %02d/%02d | tr=%.3f (seq=%.3f nll=%.3f mae=%.3f) | val=%.3f f1=%.3f (stu=%.3f cre=%.3f) mae=%.3f (%.1fs)"
                % (
                    epoch,
                    args.epochs,
                    row["train_loss"],
                    row["train_seq"],
                    row["train_nll"],
                    row["train_mae"],
                    row["val_loss"],
                    row["val_effect_f1"],
                    row["val_studio_effect_f1"],
                    row["val_creative_effect_f1"],
                    row["val_top_mae"],
                    row["elapsed_s"],
                ),
                flush=True,
            )
        if val_score > best_val_score:
            best_val_score = val_score
            model.save_checkpoint(out_dir / "prior.pt", extra_meta={"best_epoch": epoch, "best_val": val_m, "n_params": n_params})

    best_model = FXPriorNet.load_checkpoint(out_dir / "prior.pt", map_location=device)
    test_m = evaluate_prior(best_model, test_loader, device)
    print("Held-out TEST metrics:", json.dumps(test_m, indent=2), flush=True)
    with open(out_dir / "train_history.json", "w") as f:
        json.dump({"history": history, "test": test_m}, f, indent=2)


if __name__ == "__main__":
    main()
