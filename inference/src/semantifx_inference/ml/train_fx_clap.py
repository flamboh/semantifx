import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .fx_clap import FXClapModel


class ShardedMelDataset(Dataset):
    def __init__(self, dataset_dir: str, split: str) -> None:
        dpath = Path(dataset_dir)
        clips_cache = torch.load(dpath / "clips_cache.pt", map_location="cpu", weights_only=False)
        self.dry_mels: torch.Tensor = clips_cache["dry_mels"]
        shard_paths = sorted(dpath.glob("%s_shard_*.pt" % split))
        if not shard_paths:
            raise FileNotFoundError("No shards found for split %r in %s" % (split, dataset_dir))
        clip_idx_list: List[torch.Tensor] = []
        wet_list: List[torch.Tensor] = []
        neg_list: List[torch.Tensor] = []
        txt_list: List[torch.Tensor] = []
        ntxt_list: List[torch.Tensor] = []
        has_ntxt_list: List[torch.Tensor] = []
        is_creative_list: List[torch.Tensor] = []
        for sp in shard_paths:
            shard = torch.load(sp, map_location="cpu", weights_only=False)
            clip_idx_list.append(shard["clip_idx"])
            wet_list.append(shard["wet_mels"])
            neg_list.append(shard["neg_mels"])
            txt_list.append(shard["text_embs"])
            ntxt_list.append(shard["neg_text_embs"])
            has_ntxt_list.append(shard["has_neg_text"])
            stypes = shard.get("source_types", ["single"] * int(shard["clip_idx"].shape[0]))
            is_creative_list.append(
                torch.tensor([str(s).startswith("creative_") for s in stypes], dtype=torch.bool)
            )
        self.clip_idx = torch.cat(clip_idx_list, dim=0)
        self.wet_mels = torch.cat(wet_list, dim=0)
        self.neg_mels = torch.cat(neg_list, dim=0)
        self.text_embs = torch.cat(txt_list, dim=0)
        self.neg_text_embs = torch.cat(ntxt_list, dim=0)
        self.has_neg_text = torch.cat(has_ntxt_list, dim=0)
        self.is_creative = torch.cat(is_creative_list, dim=0)

    def __len__(self) -> int:
        return int(self.clip_idx.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        cidx = int(self.clip_idx[idx])
        return (
            self.wet_mels[idx],
            self.neg_mels[idx],
            self.dry_mels[cidx],
            self.text_embs[idx],
            self.neg_text_embs[idx],
            self.has_neg_text[idx],
            self.is_creative[idx],
        )


def _augment_mel_db(mel: torch.Tensor, max_db: float = 9.0) -> torch.Tensor:
    b = mel.shape[0]
    gain_db = (torch.rand((b, 1, 1, 1), device=mel.device, dtype=mel.dtype) * 2.0 - 1.0) * max_db
    return torch.clamp(mel + gain_db, min=-100.0)


def _contrastive_loss_with_hard_neg(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    z_txt: torch.Tensor,
    z_neg_txt: torch.Tensor,
    has_neg_txt: torch.Tensor,
    scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = z_pos.shape[0]
    targets = torch.arange(bsz, device=z_pos.device)

    sim_t2a = z_txt @ z_pos.T
    hard_audio_sim = (z_txt * z_neg).sum(dim=-1, keepdim=True)
    logits_t2a = torch.cat([sim_t2a, hard_audio_sim], dim=1) * scale
    loss_t2a = F.cross_entropy(logits_t2a, targets)

    sim_a2t = z_pos @ z_txt.T
    hard_txt_sim = (z_pos * z_neg_txt).sum(dim=-1, keepdim=True)
    hard_txt_sim = torch.where(has_neg_txt.unsqueeze(1), hard_txt_sim, torch.full_like(hard_txt_sim, -10.0))
    logits_a2t = torch.cat([sim_a2t, hard_txt_sim], dim=1) * scale
    loss_a2t = F.cross_entropy(logits_a2t, targets)

    pos_sim = (z_txt * z_pos).sum(dim=-1)
    neg_sim = (z_txt * z_neg).sum(dim=-1)
    margin_loss = F.softplus((neg_sim - pos_sim + 0.12) * 10.0).mean() * 0.25

    hard_acc = (pos_sim > neg_sim).float().mean()
    return 0.5 * (loss_t2a + loss_a2t) + margin_loss, hard_acc


@torch.no_grad()
def evaluate_val(
    model: FXClapModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_hard_acc = 0.0
    total_r1 = 0.0
    total_loud_diff = 0.0
    n_batches = 0
    studio_correct = 0.0
    studio_total = 0.0
    creative_correct = 0.0
    creative_total = 0.0
    for wet_m, neg_m, dry_m, txt_e, ntxt_e, has_ntxt, is_cre in loader:
        wet_m = wet_m.unsqueeze(1).to(device, dtype=torch.float32, non_blocking=True)
        neg_m = neg_m.unsqueeze(1).to(device, dtype=torch.float32, non_blocking=True)
        dry_m = dry_m.unsqueeze(1).to(device, dtype=torch.float32, non_blocking=True)
        txt_e = F.normalize(txt_e.to(device, dtype=torch.float32, non_blocking=True), dim=-1)
        ntxt_e = F.normalize(ntxt_e.to(device, dtype=torch.float32, non_blocking=True), dim=-1)
        has_ntxt = has_ntxt.to(device, non_blocking=True)
        is_cre = is_cre.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            z_fx_pos, z_wet_pos = model.encode_mel_delta(wet_m, dry_mels=dry_m)
            z_fx_neg, z_wet_neg = model.encode_mel_delta(neg_m, dry_mels=dry_m)
            wet_shift = torch.clamp(wet_m + 6.0, min=-100.0)
            z_fx_shift, _ = model.encode_mel_delta(wet_shift, dry_mels=dry_m)

        scale = model.logit_scale.exp().clamp(1.0, 50.0)
        l_delta, h_acc = _contrastive_loss_with_hard_neg(z_fx_pos, z_fx_neg, txt_e, ntxt_e, has_ntxt, scale)
        l_wet, _ = _contrastive_loss_with_hard_neg(z_wet_pos, z_wet_neg, txt_e, ntxt_e, has_ntxt, scale)
        loss = 0.7 * l_delta + 0.3 * l_wet

        pos_sim = (txt_e * z_fx_pos).sum(dim=-1)
        neg_sim = (txt_e * z_fx_neg).sum(dim=-1)
        correct = (pos_sim > neg_sim).float()
        if is_cre.any():
            creative_correct += float(correct[is_cre].sum().item())
            creative_total += float(is_cre.sum().item())
        if (~is_cre).any():
            studio_correct += float(correct[~is_cre].sum().item())
            studio_total += float((~is_cre).sum().item())

        sim = txt_e @ z_fx_pos.T
        preds = sim.argmax(dim=-1)
        r1 = (preds == torch.arange(sim.shape[0], device=device)).float().mean()
        loud_diff = (1.0 - (z_fx_pos * z_fx_shift).sum(dim=-1)).abs().mean()

        total_loss += float(loss)
        total_hard_acc += float(h_acc)
        total_r1 += float(r1)
        total_loud_diff += float(loud_diff)
        n_batches += 1

    return {
        "val_loss": total_loss / max(1, n_batches),
        "val_hard_acc": total_hard_acc / max(1, n_batches),
        "val_studio_hacc": studio_correct / max(1.0, studio_total),
        "val_creative_hacc": creative_correct / max(1.0, creative_total),
        "val_batch_r1": total_r1 / max(1, n_batches),
        "val_loud_delta": total_loud_diff / max(1, n_batches),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="/home/obo/data/semantifx_v2/dataset_v23")
    parser.add_argument("--output-dir", type=str, default="/home/obo/data/semantifx_v2/checkpoints/fx_clap")
    parser.add_argument("--warm-start-adapter", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--loudness-aug-db", type=float, default=9.0)
    parser.add_argument("--loudness-inv-weight", type=float, default=0.25)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    if is_ddp:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    is_main = local_rank == 0

    torch.manual_seed(args.seed + local_rank)
    torch.cuda.manual_seed_all(args.seed + local_rank)

    if is_main:
        print("Loading sharded dataset from %s ..." % args.dataset_dir, flush=True)
    train_ds = ShardedMelDataset(args.dataset_dir, "train")
    val_ds = ShardedMelDataset(args.dataset_dir, "val")

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=local_rank, shuffle=True) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    warm_dir = args.warm_start_adapter if (args.warm_start_adapter and (Path(args.warm_start_adapter) / "fx_clap_adapter.pt").exists()) else None
    model = FXClapModel.from_pretrained(
        adapter_dir=warm_dir,
        device=device,
        local_files_only=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        high_precision=False,
    )

    n_trainable = sum(p.numel() for p in model.trainable_parameters())
    n_total = sum(p.numel() for p in model.parameters())
    if is_main:
        print(
            "FX-CLAP ready on %d GPU(s): trainable=%.2fM / total=%.2fM | warm_start=%s | train=%d val=%d"
            % (world_size, n_trainable / 1e6, n_total / 1e6, str(warm_dir), len(train_ds), len(val_ds)),
            flush=True,
        )

    if is_ddp:
        for p in model.trainable_parameters():
            dist.broadcast(p.data, src=0)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(0.06 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = -1e9
    history: List[Dict[str, float]] = []
    out_dir = Path(args.output_dir)

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        running_hacc = 0.0
        n_steps = 0

        for wet_m, neg_m, dry_m, txt_e, ntxt_e, has_ntxt, _is_cre in train_loader:
            wet_m = wet_m.unsqueeze(1).to(device, dtype=torch.float32, non_blocking=True)
            neg_m = neg_m.unsqueeze(1).to(device, dtype=torch.float32, non_blocking=True)
            dry_m = dry_m.unsqueeze(1).to(device, dtype=torch.float32, non_blocking=True)
            txt_e = F.normalize(txt_e.to(device, dtype=torch.float32, non_blocking=True), dim=-1)
            ntxt_e = F.normalize(ntxt_e.to(device, dtype=torch.float32, non_blocking=True), dim=-1)
            has_ntxt = has_ntxt.to(device, non_blocking=True)

            wet_aug = _augment_mel_db(wet_m, args.loudness_aug_db)
            neg_aug = _augment_mel_db(neg_m, args.loudness_aug_db)
            dry_aug = _augment_mel_db(dry_m, args.loudness_aug_db)
            n_inv = min(8, wet_m.shape[0])
            wet_shift = _augment_mel_db(wet_m[:n_inv], 6.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    z_dry = model.encode_mel_wet(dry_aug, normalize=True).detach()
                z_fx_pos, z_wet_pos = model.encode_mel_delta(wet_aug, dry_emb=z_dry)
                z_fx_neg, z_wet_neg = model.encode_mel_delta(neg_aug, dry_emb=z_dry)
                z_fx_shift, z_wet_shift = model.encode_mel_delta(wet_shift, dry_emb=z_dry[:n_inv])

                scale = model.logit_scale.exp().clamp(1.0, 50.0)
                l_delta, h_acc = _contrastive_loss_with_hard_neg(z_fx_pos, z_fx_neg, txt_e, ntxt_e, has_ntxt, scale)
                l_wet, _ = _contrastive_loss_with_hard_neg(z_wet_pos, z_wet_neg, txt_e, ntxt_e, has_ntxt, scale)
                l_inv = (
                    (1.0 - (z_fx_pos[:n_inv] * z_fx_shift).sum(dim=-1)).mean()
                    + (1.0 - (z_wet_pos[:n_inv] * z_wet_shift).sum(dim=-1)).mean()
                ) * 0.5
                loss = 0.7 * l_delta + 0.3 * l_wet + args.loudness_inv_weight * l_inv

            loss.backward()
            if is_ddp:
                for p in model.trainable_parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.detach())
            running_hacc += float(h_acc.detach())
            n_steps += 1

        if is_ddp:
            dist.barrier()

        if is_main:
            val_metrics = evaluate_val(model, val_loader, device)
            score = (
                0.5 * val_metrics["val_studio_hacc"]
                + 0.5 * val_metrics["val_creative_hacc"]
                + 0.4 * val_metrics["val_batch_r1"]
                - 2.0 * val_metrics["val_loud_delta"]
            )
            row = {
                "epoch": epoch,
                "train_loss": running_loss / max(1, n_steps),
                "train_hard_acc": running_hacc / max(1, n_steps),
                **val_metrics,
                "alpha": float(model.delta_head.alpha.detach()),
                "logit_scale": float(model.logit_scale.exp().detach()),
                "elapsed_s": time.time() - t_ep,
            }
            history.append(row)
            print(
                "Epoch %02d/%02d | tr_loss=%.4f tr_hacc=%.3f | val_loss=%.4f stu=%.3f cre=%.3f r1=%.3f loud_d=%.4f alpha=%.3f (%.1fs)"
                % (
                    epoch,
                    args.epochs,
                    row["train_loss"],
                    row["train_hard_acc"],
                    row["val_loss"],
                    row["val_studio_hacc"],
                    row["val_creative_hacc"],
                    row["val_batch_r1"],
                    row["val_loud_delta"],
                    row["alpha"],
                    row["elapsed_s"],
                ),
                flush=True,
            )
            if score > best_score:
                best_score = score
                model.save_adapter(out_dir, extra_meta={"best_epoch": epoch, "best_val": val_metrics})
                with open(out_dir / "train_history.json", "w") as f:
                    json.dump(history, f, indent=2)

        if is_ddp:
            dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
