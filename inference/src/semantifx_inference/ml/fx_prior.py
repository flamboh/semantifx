import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._generated_effects import MAX_INSTANCES_PER_TYPE
from .param_codec import (
    BOS_TOKEN,
    EFFECT_ORDER,
    EFFECT_TO_IDX,
    IDX_TO_EFFECT,
    MAX_PRIOR_SLOTS,
    NUM_EFFECT_TYPES,
    PAD_TOKEN,
    PARAM_DIM,
    SEQ_INPUT_VOCAB,
    SEQ_OUTPUT_VOCAB,
    STOP_TOKEN,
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
            nn.Linear(self.d_model + NUM_EFFECT_TYPES, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.param_block = ResMLPBlock(self.d_model, self.ff_dim, dropout=dropout)
        self.pi_head = nn.Linear(self.d_model, self.num_modes)
        self.mu_head = nn.Linear(self.d_model, self.num_modes * PARAM_DIM)
        self.log_sigma_head = nn.Linear(self.d_model, self.num_modes * PARAM_DIM)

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
        s = self.stats_proj(torch.nan_to_num(dry_stats.to(device=dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0))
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
        effect_multihot: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = context.shape[0]
        h = self.param_block(self.param_cond(torch.cat([context, effect_multihot.to(context.dtype)], dim=-1)))
        pi_logits = self.pi_head(h)
        mu = torch.sigmoid(self.mu_head(h)).view(bsz, self.num_modes, PARAM_DIM)
        log_sigma = torch.clamp(self.log_sigma_head(h).view(bsz, self.num_modes, PARAM_DIM), -2.8, -0.5)
        return pi_logits, mu, log_sigma

    def forward(
        self,
        text_emb: torch.Tensor,
        dry_emb: torch.Tensor,
        dry_stats: torch.Tensor,
        target_seq: torch.Tensor,
        effect_multihot: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        ctx = self.encode_context(text_emb, dry_emb, dry_stats)
        seq_logits = self.forward_sequence(ctx, target_seq)
        pi_logits, mu, log_sigma = self.forward_params(ctx, effect_multihot)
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
        max_steps: int = MAX_PRIOR_SLOTS,
    ) -> Tuple[List[List[str]], torch.Tensor]:
        bsz = context.shape[0]
        device = context.device
        h = self.gru_init(context).view(bsz, 2, self.gru_hidden).transpose(0, 1).contiguous()
        cur_tok = torch.full((bsz,), BOS_TOKEN, dtype=torch.long, device=device)
        counts = torch.zeros((bsz, NUM_EFFECT_TYPES), dtype=torch.long, device=device)
        finished = torch.zeros((bsz,), dtype=torch.bool, device=device)
        seqs: List[List[str]] = [[] for _ in range(bsz)]

        for step in range(max_steps):
            pos = torch.full((bsz,), step, dtype=torch.long, device=device)
            cnt_norm = counts.to(context.dtype) / float(MAX_INSTANCES_PER_TYPE)
            step_feat = self.token_emb(cur_tok) + self.pos_emb(pos) + self.count_proj(cnt_norm)
            gru_in = torch.cat([step_feat, context], dim=-1).unsqueeze(1)
            out, h = self.seq_gru(gru_in, h)
            logits = self.seq_out(out.squeeze(1))

            mask_exceed = counts >= MAX_INSTANCES_PER_TYPE
            logits[:, :NUM_EFFECT_TYPES] = logits[:, :NUM_EFFECT_TYPES].masked_fill(mask_exceed, -1e9)

            if sample:
                scaled = logits / max(0.05, float(temperature))
                probs = F.softmax(scaled, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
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

        multihot = (counts > 0).to(context.dtype)
        return seqs, multihot

    @torch.no_grad()
    def predict_instant(
        self,
        text_emb: torch.Tensor,
        dry_emb: torch.Tensor,
        dry_stats: torch.Tensor,
        forced_effects: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        if text_emb.ndim == 1:
            text_emb = text_emb.unsqueeze(0)
        if dry_emb.ndim == 1:
            dry_emb = dry_emb.unsqueeze(0)
        if dry_stats.ndim == 1:
            dry_stats = dry_stats.unsqueeze(0)
        ctx = self.encode_context(text_emb, dry_emb, dry_stats)
        if forced_effects is not None:
            effs = [e for e in forced_effects if e in EFFECT_TO_IDX][:MAX_PRIOR_SLOTS]
            multihot = torch.zeros((1, NUM_EFFECT_TYPES), device=ctx.device, dtype=ctx.dtype)
            for e in effs:
                multihot[0, EFFECT_TO_IDX[e]] = 1.0
        else:
            seqs, multihot = self.decode_sequence(ctx, sample=False)
            effs = seqs[0]
        pi_logits, mu, log_sigma = self.forward_params(ctx, multihot)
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
    ) -> List[List[Dict[str, Any]]]:
        if text_emb.ndim == 1:
            text_emb = text_emb.unsqueeze(0)
        if dry_emb.ndim == 1:
            dry_emb = dry_emb.unsqueeze(0)
        if dry_stats.ndim == 1:
            dry_stats = dry_stats.unsqueeze(0)
        ctx = self.encode_context(text_emb, dry_emb, dry_stats)
        if forced_effects is not None:
            base_effs = [e for e in forced_effects if e in EFFECT_TO_IDX][:MAX_PRIOR_SLOTS]
            base_mh = torch.zeros((1, NUM_EFFECT_TYPES), device=ctx.device, dtype=ctx.dtype)
            for e in base_effs:
                base_mh[0, EFFECT_TO_IDX[e]] = 1.0
        else:
            seqs, base_mh = self.decode_sequence(ctx, sample=False)
            base_effs = seqs[0]

        pi_logits, mu, log_sigma = self.forward_params(ctx, base_mh)
        probs = F.softmax(pi_logits[0], dim=-1)
        order = torch.argsort(probs, descending=True).tolist()
        sigma = log_sigma[0].exp()

        candidates: List[List[Dict[str, Any]]] = []
        for mode_idx in order:
            candidates.append(decode_chain(base_effs, mu[0, mode_idx]))
            if len(candidates) >= k:
                return candidates[:k]

        if forced_effects is None and len(candidates) < k:
            n_extra = k - len(candidates)
            ctx_rep = ctx.expand(n_extra, -1)
            samp_seqs, samp_mh = self.decode_sequence(ctx_rep, sample=True, temperature=0.85, top_p=0.92)
            s_pi, s_mu, s_log_sig = self.forward_params(ctx_rep, samp_mh)
            s_probs = F.softmax(s_pi, dim=-1)
            for i in range(n_extra):
                m_idx = int(torch.multinomial(s_probs[i], 1).item())
                noise = torch.randn_like(s_mu[i, m_idx]) * s_log_sig[i, m_idx].exp() * 0.45
                vec = torch.clamp(s_mu[i, m_idx] + noise, 0.0, 1.0)
                candidates.append(decode_chain(samp_seqs[i], vec))
        else:
            top_m = order[0]
            while len(candidates) < k:
                noise = torch.randn_like(mu[0, top_m]) * sigma[top_m] * 0.5
                vec = torch.clamp(mu[0, top_m] + noise, 0.0, 1.0)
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
