import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._generated_effects import MAX_INSTANCES_PER_TYPE
from .param_codec import (
    BOS_TOKEN,
    CREATIVE_EFFECT_INDICES,
    EFFECT_ORDER,
    EFFECT_TO_IDX,
    IDX_TO_EFFECT,
    INSTANCE_PARAM_DIM,
    MAX_PRIOR_SLOTS,
    NUM_EFFECT_TYPES,
    PAD_TOKEN,
    PARAM_DIM,
    SEQ_INPUT_VOCAB,
    SEQ_OUTPUT_VOCAB,
    STOP_TOKEN,
    compute_order_positions,
    compute_order_positions_from_seq,
    decode_chain,
)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(self.drop(self.act(self.fc1(self.norm(x))))))


class FXPriorNet(nn.Module):
    def __init__(
        self,
        text_dim: int = 512,
        audio_dim: int = 512,
        stats_dim: int = 10,
        d_model: int = 384,
        ff_dim: int = 640,
        num_modes: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.text_dim = int(text_dim)
        self.audio_dim = int(audio_dim)
        self.stats_dim = int(stats_dim)
        self.d_model = int(d_model)
        self.ff_dim = int(ff_dim)
        self.num_modes = int(num_modes)
        self.num_effect_types = int(NUM_EFFECT_TYPES)
        self.param_dim = int(INSTANCE_PARAM_DIM)

        self.text_norm = nn.LayerNorm(self.text_dim)
        self.audio_norm = nn.LayerNorm(self.audio_dim)
        self.stats_proj = nn.Sequential(
            nn.Linear(self.stats_dim, 96),
            nn.GELU(),
            nn.LayerNorm(96),
        )
        in_dim = self.text_dim + self.audio_dim + self.text_dim + 96
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.backbone = nn.ModuleList(
            [ResMLPBlock(self.d_model, self.ff_dim, dropout=dropout) for _ in range(3)]
        )

        self.token_emb = nn.Embedding(SEQ_INPUT_VOCAB, 128)
        self.pos_emb = nn.Embedding(MAX_PRIOR_SLOTS + 1, 128)
        self.count_proj = nn.Linear(NUM_EFFECT_TYPES, 128)
        self.gru_hidden = 256
        self.gru_init = nn.Linear(self.d_model, 2 * self.gru_hidden)
        self.seq_gru = nn.GRU(
            input_size=128 + self.d_model,
            hidden_size=self.gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.seq_out = nn.Linear(self.gru_hidden, SEQ_OUTPUT_VOCAB)

        self.param_cond = nn.Sequential(
            nn.Linear(self.d_model + NUM_EFFECT_TYPES * 2, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.param_block = ResMLPBlock(self.d_model, self.ff_dim, dropout=dropout)
        self.pi_head = nn.Linear(self.d_model, self.num_modes)
        self.mu_head = nn.Linear(self.d_model, self.num_modes * INSTANCE_PARAM_DIM)
        self.log_sigma_head = nn.Linear(self.d_model, self.num_modes * INSTANCE_PARAM_DIM)

    def encode_context(
        self,
        text_emb: torch.Tensor,
        dry_emb: torch.Tensor,
        dry_stats: torch.Tensor,
    ) -> torch.Tensor:
        dev = self.text_norm.weight.device
        t = self.text_norm(F.normalize(text_emb.to(device=dev, dtype=torch.float32), dim=-1))
        a = self.audio_norm(F.normalize(dry_emb.to(device=dev, dtype=torch.float32), dim=-1))
        inter = t * a
        s = self.stats_proj(
            torch.nan_to_num(dry_stats.to(device=dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        )
        h = self.in_proj(torch.cat([t, a, inter, s], dim=-1))
        for block in self.backbone:
            h = block(h)
        return h

    def forward_sequence(
        self,
        context: torch.Tensor,
        target_seq: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = target_seq.shape
        device = context.device
        bos = torch.full((bsz, 1), BOS_TOKEN, dtype=torch.long, device=device)
        in_tokens = torch.cat([bos, target_seq[:, :-1]], dim=1)
        in_tokens = torch.where(in_tokens == PAD_TOKEN, torch.full_like(in_tokens, STOP_TOKEN), in_tokens)

        counts = torch.zeros((bsz, seq_len, NUM_EFFECT_TYPES), device=device, dtype=context.dtype)
        running = torch.zeros((bsz, NUM_EFFECT_TYPES), device=device, dtype=context.dtype)
        for step in range(seq_len):
            counts[:, step, :] = running / float(MAX_INSTANCES_PER_TYPE)
            tok = in_tokens[:, step]
            valid = (tok >= 0) & (tok < NUM_EFFECT_TYPES)
            if valid.any():
                idx = torch.clamp(tok, 0, NUM_EFFECT_TYPES - 1)
                oh = F.one_hot(idx, NUM_EFFECT_TYPES).to(context.dtype) * valid.unsqueeze(-1).to(context.dtype)
                running = running + oh

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        step_feat = self.token_emb(in_tokens) + self.pos_emb(positions) + self.count_proj(counts)
        ctx_exp = context.unsqueeze(1).expand(-1, seq_len, -1)
        gru_in = torch.cat([step_feat, ctx_exp], dim=-1)
        h0 = self.gru_init(context).view(bsz, 2, self.gru_hidden).transpose(0, 1).contiguous()
        out, _ = self.seq_gru(gru_in, h0)
        return self.seq_out(out)

    def forward_params(
        self,
        context: torch.Tensor,
        effect_counts: torch.Tensor,
        order_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = context.shape[0]
        cnt_norm = effect_counts.to(device=context.device, dtype=context.dtype) / float(MAX_INSTANCES_PER_TYPE)
        if order_positions is None:
            ord_pos = torch.zeros((bsz, NUM_EFFECT_TYPES), device=context.device, dtype=context.dtype)
        else:
            ord_pos = order_positions.to(device=context.device, dtype=context.dtype)
        h = self.param_block(self.param_cond(torch.cat([context, cnt_norm, ord_pos], dim=-1)))
        pi_logits = self.pi_head(h)
        mu = torch.sigmoid(self.mu_head(h)).view(bsz, self.num_modes, INSTANCE_PARAM_DIM)
        log_sigma = torch.clamp(self.log_sigma_head(h).view(bsz, self.num_modes, INSTANCE_PARAM_DIM), -2.8, -0.5)
        return pi_logits, mu, log_sigma

    def forward(
        self,
        text_emb: torch.Tensor,
        dry_emb: torch.Tensor,
        dry_stats: torch.Tensor,
        target_seq: torch.Tensor,
        effect_multihot: torch.Tensor,
        effect_counts: Optional[torch.Tensor] = None,
        order_positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ctx = self.encode_context(text_emb, dry_emb, dry_stats)
        seq_logits = self.forward_sequence(ctx, target_seq)
        counts_in = effect_counts if effect_counts is not None else effect_multihot
        ord_in = order_positions if order_positions is not None else compute_order_positions_from_seq(target_seq)
        pi_logits, mu, log_sigma = self.forward_params(ctx, counts_in, ord_in)
        return {
            "seq_logits": seq_logits,
            "pi_logits": pi_logits,
            "mu": mu,
            "log_sigma": log_sigma,
        }

    @torch.no_grad()
    def decode_sequence(
        self,
        context: torch.Tensor,
        sample: bool = False,
        temperature: float = 0.85,
        top_p: float = 0.9,
        max_steps: int = 8,
        explore: float = 0.0,
    ) -> Tuple[List[List[str]], torch.Tensor]:
        bsz = context.shape[0]
        device = context.device
        exp_val = max(0.0, min(1.0, float(explore)))
        steps_cap = max(1, min(MAX_PRIOR_SLOTS, int(max_steps)))
        h = self.gru_init(context).view(bsz, 2, self.gru_hidden).transpose(0, 1).contiguous()
        cur_tok = torch.full((bsz,), BOS_TOKEN, dtype=torch.long, device=device)
        counts = torch.zeros((bsz, NUM_EFFECT_TYPES), dtype=torch.long, device=device)
        finished = torch.zeros((bsz,), dtype=torch.bool, device=device)
        seqs: List[List[str]] = [[] for _ in range(bsz)]

        eff_temp = float(temperature)
        eff_top_p = float(top_p)
        if sample and exp_val > 0.0:
            eff_temp = max(eff_temp, 0.75 + 0.70 * exp_val)
            eff_top_p = min(0.99, max(eff_top_p, 0.88 + 0.11 * exp_val))

        for step in range(steps_cap):
            pos = torch.full((bsz,), step, dtype=torch.long, device=device)
            cnt_norm = counts.to(context.dtype) / float(MAX_INSTANCES_PER_TYPE)
            step_feat = self.token_emb(cur_tok) + self.pos_emb(pos) + self.count_proj(cnt_norm)
            gru_in = torch.cat([step_feat, context], dim=-1).unsqueeze(1)
            out, h = self.seq_gru(gru_in, h)
            logits = self.seq_out(out.squeeze(1))

            mask_exceed = counts >= MAX_INSTANCES_PER_TYPE
            logits[:, :NUM_EFFECT_TYPES] = logits[:, :NUM_EFFECT_TYPES].masked_fill(mask_exceed, -1e9)

            if sample and exp_val > 0.15:
                if CREATIVE_EFFECT_INDICES:
                    c_idx = torch.tensor(CREATIVE_EFFECT_INDICES, dtype=torch.long, device=device)
                    logits[:, c_idx] = logits[:, c_idx] + (0.45 * exp_val)
                if exp_val >= 0.65:
                    has_one = counts == 1
                    logits[:, :NUM_EFFECT_TYPES] = logits[:, :NUM_EFFECT_TYPES] + has_one.to(logits.dtype) * (0.35 * (exp_val - 0.5))
                if step < 2:
                    logits[:, STOP_TOKEN] = logits[:, STOP_TOKEN] - (0.75 * exp_val)

            if sample:
                scaled = logits / max(0.05, eff_temp)
                probs = F.softmax(scaled, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > eff_top_p
                remove[:, 0] = False
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                sampled_pos = torch.multinomial(sorted_probs, 1)
                next_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
            else:
                next_tok = logits.argmax(dim=-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, STOP_TOKEN), next_tok)
            for b in range(bsz):
                if finished[b]:
                    continue
                t_id = int(next_tok[b].item())
                if t_id == STOP_TOKEN:
                    finished[b] = True
                else:
                    seqs[b].append(IDX_TO_EFFECT[t_id])
                    counts[b, t_id] += 1
            cur_tok = next_tok
            if finished.all():
                break

        return seqs, counts.to(context.dtype)

    @staticmethod
    def _counts_and_order_for_effects(
        effs: Sequence[str],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        counts = torch.zeros((1, NUM_EFFECT_TYPES), device=device, dtype=dtype)
        for e in effs:
            if e in EFFECT_TO_IDX:
                counts[0, EFFECT_TO_IDX[e]] = min(
                    float(MAX_INSTANCES_PER_TYPE),
                    float(counts[0, EFFECT_TO_IDX[e]].item()) + 1.0,
                )
        ord_pos = compute_order_positions(effs).unsqueeze(0).to(device=device, dtype=dtype)
        return counts, ord_pos

    @torch.no_grad()
    def predict_instant(
        self,
        text_emb: torch.Tensor,
        dry_emb: torch.Tensor,
        dry_stats: torch.Tensor,
        forced_effects: Optional[Sequence[str]] = None,
        explore: float = 0.0,
    ) -> Dict[str, Any]:
        if text_emb.ndim == 1:
            text_emb = text_emb.unsqueeze(0)
        if dry_emb.ndim == 1:
            dry_emb = dry_emb.unsqueeze(0)
        if dry_stats.ndim == 1:
            dry_stats = dry_stats.unsqueeze(0)
        exp_val = max(0.0, min(1.0, float(explore)))
        ctx = self.encode_context(text_emb, dry_emb, dry_stats)
        if forced_effects is not None:
            effs = [e for e in forced_effects if e in EFFECT_TO_IDX][:MAX_PRIOR_SLOTS]
            counts, ord_pos = self._counts_and_order_for_effects(effs, ctx.device, ctx.dtype)
        else:
            use_sample = exp_val > 0.05
            seqs, counts = self.decode_sequence(
                ctx,
                sample=use_sample,
                temperature=0.75 + 0.70 * exp_val,
                top_p=0.88 + 0.11 * exp_val,
                max_steps=8 if exp_val < 0.7 else 10,
                explore=exp_val,
            )
            effs = seqs[0]
            ord_pos = compute_order_positions(effs).unsqueeze(0).to(device=ctx.device, dtype=ctx.dtype)
        pi_logits, mu, log_sigma = self.forward_params(ctx, counts, ord_pos)
        if exp_val > 0.05:
            probs = F.softmax(pi_logits[0] / (1.0 + 1.2 * exp_val), dim=-1)
            best_mode = int(torch.multinomial(probs, 1).item())
            noise = torch.randn_like(mu[0, best_mode]) * log_sigma[0, best_mode].exp() * (0.45 * exp_val)
            best_vec = torch.clamp(mu[0, best_mode] + noise, 0.0, 1.0)
        else:
            probs = F.softmax(pi_logits[0], dim=-1)
            best_mode = int(probs.argmax().item())
            best_vec = mu[0, best_mode]
        chain = decode_chain(effs, best_vec)
        return {
            "chain": chain,
            "effect_types": effs,
            "mode_weights": [float(x) for x in probs.cpu().tolist()],
            "best_mode": best_mode,
            "mu": mu[0].cpu(),
            "sigma": log_sigma[0].exp().cpu(),
        }

    @torch.no_grad()
    def sample_candidates(
        self,
        text_emb: torch.Tensor,
        dry_emb: torch.Tensor,
        dry_stats: torch.Tensor,
        k: int = 8,
        forced_effects: Optional[Sequence[str]] = None,
        explore: float = 0.0,
    ) -> List[List[Dict[str, Any]]]:
        if text_emb.ndim == 1:
            text_emb = text_emb.unsqueeze(0)
        if dry_emb.ndim == 1:
            dry_emb = dry_emb.unsqueeze(0)
        if dry_stats.ndim == 1:
            dry_stats = dry_stats.unsqueeze(0)
        exp_val = max(0.0, min(1.0, float(explore)))
        ctx = self.encode_context(text_emb, dry_emb, dry_stats)
        if forced_effects is not None:
            base_effs = [e for e in forced_effects if e in EFFECT_TO_IDX][:MAX_PRIOR_SLOTS]
            base_counts, base_ord = self._counts_and_order_for_effects(base_effs, ctx.device, ctx.dtype)
        else:
            seqs, base_counts = self.decode_sequence(ctx, sample=False, max_steps=8)
            base_effs = seqs[0]
            base_ord = compute_order_positions(base_effs).unsqueeze(0).to(device=ctx.device, dtype=ctx.dtype)

        pi_logits, mu, log_sigma = self.forward_params(ctx, base_counts, base_ord)
        probs = F.softmax(pi_logits[0], dim=-1)
        order = torch.argsort(probs, descending=True).tolist()
        sigma = log_sigma[0].exp()

        candidates: List[List[Dict[str, Any]]] = []
        n_greedy_keep = self.num_modes if exp_val <= 0.15 else (2 if exp_val < 0.75 else 1)
        for mode_idx in order[:n_greedy_keep]:
            candidates.append(decode_chain(base_effs, mu[0, mode_idx]))
            if len(candidates) >= k:
                return candidates[:k]

        if forced_effects is None and len(candidates) < k:
            n_extra = k - len(candidates)
            ctx_rep = ctx.expand(n_extra, -1)
            temp = 0.85 + 0.65 * exp_val
            top_p = min(0.99, 0.92 + 0.07 * exp_val)
            max_st = 8 if exp_val < 0.7 else 10
            samp_seqs, samp_counts = self.decode_sequence(
                ctx_rep,
                sample=True,
                temperature=temp,
                top_p=top_p,
                max_steps=max_st,
                explore=exp_val,
            )
            samp_ord = torch.stack(
                [compute_order_positions(s) for s in samp_seqs], dim=0
            ).to(device=ctx.device, dtype=ctx.dtype)
            s_pi, s_mu, s_log_sig = self.forward_params(ctx_rep, samp_counts, samp_ord)
            s_probs = F.softmax(s_pi / (1.0 + 0.8 * exp_val), dim=-1)
            noise_scale = 0.45 + 0.55 * exp_val
            for i in range(n_extra):
                m_idx = int(torch.multinomial(s_probs[i], 1).item())
                noise = torch.randn_like(s_mu[i, m_idx]) * s_log_sig[i, m_idx].exp() * noise_scale
                vec = torch.clamp(s_mu[i, m_idx] + noise, 0.0, 1.0)
                candidates.append(decode_chain(samp_seqs[i], vec))
        else:
            top_m = order[0]
            noise_scale = 0.50 + 0.60 * exp_val
            while len(candidates) < k:
                m_pick = order[len(candidates) % len(order)] if exp_val > 0.25 else top_m
                noise = torch.randn_like(mu[0, m_pick]) * sigma[m_pick] * noise_scale
                vec = torch.clamp(mu[0, m_pick] + noise, 0.0, 1.0)
                candidates.append(decode_chain(base_effs, vec))
        return candidates[:k]

    def save_checkpoint(self, path: str | Path, extra_meta: Optional[Mapping[str, Any]] = None) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "config": {
                "text_dim": self.text_dim,
                "audio_dim": self.audio_dim,
                "stats_dim": self.stats_dim,
                "d_model": self.d_model,
                "ff_dim": self.ff_dim,
                "num_modes": self.num_modes,
                "num_effect_types": self.num_effect_types,
                "param_dim": self.param_dim,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        if extra_meta:
            payload["meta"] = dict(extra_meta)
        torch.save(payload, out_p)
        return out_p

    @classmethod
    def load_checkpoint(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "FXPriorNet":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        cfg = payload["config"]
        model = cls(
            text_dim=int(cfg["text_dim"]),
            audio_dim=int(cfg["audio_dim"]),
            stats_dim=int(cfg["stats_dim"]),
            d_model=int(cfg["d_model"]),
            ff_dim=int(cfg["ff_dim"]),
            num_modes=int(cfg["num_modes"]),
        )
        model.load_state_dict(payload["state_dict"])
        model.to(map_location)
        model.eval()
        return model
