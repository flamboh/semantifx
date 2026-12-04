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
from .param_codec import MAX_PRIOR_SLOTS, NUM_EFFECT_TYPES, PAD_TOKEN, STOP_TOKEN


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
    mh_list: List[torch.Tensor] = []
    param_list: List[torch.Tensor] = []
    lmask_list: List[torch.Tensor] = []
    for sp in shard_paths:
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        clip_idx_list.append(sh["clip_idx"])
        txt_list.append(sh["text_embs"].float())
        seq_list.append(sh["seq_tokens"])
        mh_list.append(sh["effect_multihot"].float())
        param_list.append(sh["param_vecs"].float())
        lmask_list.append(sh["loss_masks"].float())

    clip_idx = torch.cat(clip_idx_list, dim=0)
    text_embs = torch.cat(txt_list, dim=0)
    dry_embs = dry_embs_all[clip_idx]
    dry_stats = dry_stats_all[clip_idx]
    seq_tokens = torch.cat(seq_list, dim=0)
    effect_multihot = torch.cat(mh_list, dim=0)
    param_vecs = torch.cat(param_list, dim=0)
    loss_masks = torch.cat(lmask_list, dim=0)
    return TensorDataset(text_embs, dry_embs, dry_stats, seq_tokens, effect_multihot, param_vecs, loss_masks)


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

    for text_e, dry_e, dry_s, seq_t, mh, pvec, lmask in loader:
        text_e = text_e.to(device)
        dry_e = dry_e.to(device)
        dry_s = dry_s.to(device)
        seq_t = seq_t.to(device)
        mh = mh.to(device)
        pvec = pvec.to(device)
        lmask = lmask.to(device)

        out = model(text_e, dry_e, dry_s, seq_t, mh)
        _loss, metrics = compute_prior_loss(out, seq_t, pvec, lmask)
        for k, v in metrics.items():
            sums[k] += v
        n_batches += 1

        ctx = model.encode_context(text_e, dry_e, dry_s)
        pred_seqs, pred_mh = model.decode_sequence(ctx, sample=False)
        for i in range(seq_t.shape[0]):
            gold_effs = [int(t) for t in seq_t[i].tolist() if 0 <= int(t) < NUM_EFFECT_TYPES]
            pred_effs_idx = [len(pred_seqs[i])]
            _ = pred_effs_idx
            gold_set = set(gold_effs)
            pred_set = set(idx for idx in range(NUM_EFFECT_TYPES) if pred_mh[i, idx] > 0.5)
            if not gold_set and not pred_set:
                f1_sum += 1.0
            elif gold_set or pred_set:
                inter = len(gold_set & pred_set)
                f1_sum += (2.0 * inter) / (len(gold_set) + len(pred_set))
            if len(pred_seqs[i]) == len(gold_effs) and gold_set == pred_set:
                exact_matches += 1
            total_samples += 1

    avg = {("val_" + k): v / max(1, n_batches) for k, v in sums.items()}
    avg["val_effect_f1"] = f1_sum / max(1, total_samples)
    avg["val_set_len_exact"] = exact_matches / max(1, total_samples)
    return avg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="/home/obo/data/semantifx_v2/dataset")
    parser.add_argument("--output-dir", type=str, default="/home/obo/data/semantifx_v2/checkpoints/fx_prior")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=65)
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

    model = FXPriorNet(text_dim=512, audio_dim=512, stats_dim=10, d_model=384, ff_dim=640, num_modes=4, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("FXPriorNet params: %.2fM (%d)" % (n_params / 1e6, n_params), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = 1e9
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_seq = 0.0
        tr_nll = 0.0
        tr_mae = 0.0
        n_b = 0
        for text_e, dry_e, dry_s, seq_t, mh, pvec, lmask in train_loader:
            text_e = text_e.to(device)
            dry_e = dry_e.to(device)
            dry_s = dry_s.to(device)
            seq_t = seq_t.to(device)
            mh = mh.to(device)
            pvec = pvec.to(device)
            lmask = lmask.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(text_e, dry_e, dry_s, seq_t, mh)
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
        if epoch == 1 or epoch % 5 == 0 or val_m["val_loss"] < best_val_loss:
            print(
                "Epoch %02d/%02d | tr=%.3f (seq=%.3f nll=%.3f mae=%.3f) | val=%.3f f1=%.3f top_mae=%.3f best4_mae=%.3f (%.1fs)"
                % (
                    epoch,
                    args.epochs,
                    row["train_loss"],
                    row["train_seq"],
                    row["train_nll"],
                    row["train_mae"],
                    row["val_loss"],
                    row["val_effect_f1"],
                    row["val_top_mae"],
                    row["val_best4_mae"],
                    row["elapsed_s"],
                ),
                flush=True,
            )
        if val_m["val_loss"] < best_val_loss:
            best_val_loss = val_m["val_loss"]
            model.save_checkpoint(out_dir / "prior.pt", extra_meta={"best_epoch": epoch, "best_val": val_m, "n_params": n_params})

    best_model = FXPriorNet.load_checkpoint(out_dir / "prior.pt", map_location=device)
    test_m = evaluate_prior(best_model, test_loader, device)
    print("Held-out TEST metrics:", json.dumps(test_m, indent=2), flush=True)
    with open(out_dir / "train_history.json", "w") as f:
        json.dump({"history": history, "test": test_m}, f, indent=2)


if __name__ == "__main__":
    main()
