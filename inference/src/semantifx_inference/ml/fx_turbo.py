import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._generated_effects import MAX_INSTANCES_PER_TYPE
from .param_codec import (
    CLAP_OPT_MASK,
    EFFECT_PARAM_SLICES,
    EFFECT_TO_IDX,
    INSTANCE_CLAP_OPT_MASK,
    INSTANCE_PARAM_DIM,
    NEUTRAL_NORM_VEC,
    NUM_EFFECT_TYPES,
    PARAM_DIM,
    decode_chain,
    encode_chain,
)


def _build_effect_param_matrix() -> torch.Tensor:
    mat = torch.zeros((NUM_EFFECT_TYPES, PARAM_DIM), dtype=torch.float32)
    for eff, (start, end) in EFFECT_PARAM_SLICES.items():
        mat[EFFECT_TO_IDX[eff], start:end] = 1.0
    return mat


class FiLMResMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.film = nn.Linear(dim, dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm(x) * (1.0 + gamma) + beta
        h = self.drop(self.fc2(self.drop(self.act(self.fc1(h)))))
        return x + h


class FXTurboNet(nn.Module):
    def __init__(
        self,
        text_dim: int = 512,
        audio_dim: int = 512,
        stats_dim: int = 10,
        d_model: int = 512,
        ff_dim: int = 512,
        num_blocks: int = 4,
        num_candidates: int = 8,
        max_delta: float = 3.5,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.text_dim = int(text_dim)
        self.audio_dim = int(audio_dim)
        self.stats_dim = int(stats_dim)
        self.d_model = int(d_model)
        self.ff_dim = int(ff_dim)
        self.num_blocks = int(num_blocks)
        self.num_candidates = int(num_candidates)
        self.max_delta = float(max_delta)
        self.num_effect_types = int(NUM_EFFECT_TYPES)
        self.param_dim = int(INSTANCE_PARAM_DIM)

        self.text_norm = nn.LayerNorm(self.text_dim)
        self.dry_fx_norm = nn.LayerNorm(self.audio_dim)
        self.dry_van_norm = nn.LayerNorm(self.audio_dim)
        self.stats_proj = nn.Sequential(
            nn.Linear(self.stats_dim, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )
        cond_in_dim = self.text_dim + self.audio_dim + self.audio_dim + 64
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        state_in_dim = INSTANCE_PARAM_DIM + NUM_EFFECT_TYPES + NUM_EFFECT_TYPES + self.d_model
        self.state_proj = nn.Sequential(
            nn.Linear(state_in_dim, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.blocks = nn.ModuleList(
            [FiLMResMLPBlock(self.d_model, self.ff_dim, dropout=dropout) for _ in range(self.num_blocks)]
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.delta_head = nn.Linear(self.d_model, self.num_candidates * INSTANCE_PARAM_DIM)
        nn.init.normal_(self.delta_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.delta_head.bias)
        self.score_head = nn.Linear(self.d_model, self.num_candidates)
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)

        self.register_buffer("clap_opt_mask", torch.tensor(INSTANCE_CLAP_OPT_MASK, dtype=torch.float32), persistent=False)
        self.register_buffer("effect_param_matrix", _build_effect_param_matrix(), persistent=False)
        self.register_buffer("neutral_norm_vec", torch.tensor(NEUTRAL_NORM_VEC, dtype=torch.float32), persistent=False)

    def _active_param_mask(self, effect_counts: torch.Tensor) -> torch.Tensor:
        inst1 = (effect_counts >= 0.5).to(effect_counts.dtype)
        inst2 = (effect_counts >= 1.5).to(effect_counts.dtype)
        m1 = (torch.matmul(inst1, self.effect_param_matrix) > 0.5).to(effect_counts.dtype)
        m2 = (torch.matmul(inst2, self.effect_param_matrix) > 0.5).to(effect_counts.dtype)
        eff_mask = torch.cat([m1, m2], dim=-1)
        return eff_mask * self.clap_opt_mask.unsqueeze(0)

    def _normalize_u_prior(self, u_prior: torch.Tensor, dev: torch.device) -> torch.Tensor:
        u_raw = u_prior.to(device=dev, dtype=torch.float32)
        if u_raw.shape[-1] == INSTANCE_PARAM_DIM:
            return u_raw
        if u_raw.shape[-1] == PARAM_DIM:
            neut = self.neutral_norm_vec.unsqueeze(0).expand(u_raw.shape[0], -1)
            return torch.cat([u_raw, neut], dim=-1)
        raise ValueError("Expected u_prior dim %d or %d, got %d" % (PARAM_DIM, INSTANCE_PARAM_DIM, u_raw.shape[-1]))

    def forward(
        self,
        z_text: torch.Tensor,
        z_dry_fx: torch.Tensor,
        z_dry_van: torch.Tensor,
        dry_stats: torch.Tensor,
        active_multihot: torch.Tensor,
        u_prior: torch.Tensor,
        order_positions: Optional[torch.Tensor] = None,
        explore: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        dev = self.text_norm.weight.device
        t = self.text_norm(F.normalize(z_text.to(device=dev, dtype=torch.float32), dim=-1))
        dfx = self.dry_fx_norm(F.normalize(z_dry_fx.to(device=dev, dtype=torch.float32), dim=-1))
        dvan = self.dry_van_norm(F.normalize(z_dry_van.to(device=dev, dtype=torch.float32), dim=-1))
        s = self.stats_proj(
            torch.nan_to_num(dry_stats.to(device=dev, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        )
        counts = active_multihot.to(device=dev, dtype=torch.float32)
        counts_norm = counts / float(MAX_INSTANCES_PER_TYPE)
        if order_positions is None:
            ord_pos = torch.zeros_like(counts_norm)
        else:
            ord_pos = order_positions.to(device=dev, dtype=torch.float32)
        u_raw = self._normalize_u_prior(u_prior, dev)
        u0 = torch.clamp(u_raw, 1e-4, 1.0 - 1e-4)

        cond = self.cond_proj(torch.cat([t, dfx, dvan, s], dim=-1))
        h = self.state_proj(torch.cat([u0, counts_norm, ord_pos, cond], dim=-1))
        for block in self.blocks:
            h = block(h, cond)
        h = self.out_norm(h)

        bsz = h.shape[0]
        raw_delta = self.delta_head(h).view(bsz, self.num_candidates, INSTANCE_PARAM_DIM)
        exp_val = max(0.0, min(1.0, float(explore)))
        if (not self.training) and exp_val > 0.0:
            noise = torch.randn_like(raw_delta) * (1.15 * exp_val)
            if self.num_candidates > 1:
                noise[:, 0, :] = noise[:, 0, :] * (0.25 if exp_val >= 0.7 else 0.0)
            raw_delta = raw_delta + noise

        delta_cap = self.max_delta * (1.0 + 0.35 * exp_val)
        delta = delta_cap * torch.tanh(raw_delta / delta_cap)

        param_mask = self._active_param_mask(counts)
        masked_delta = delta * param_mask.unsqueeze(1)
        u0_logit = torch.log(u0 / (1.0 - u0))
        u_candidates = torch.sigmoid(u0_logit.unsqueeze(1) + masked_delta)
        u_candidates = torch.where(
            param_mask.unsqueeze(1) > 0.5,
            u_candidates,
            u_raw.unsqueeze(1).expand_as(u_candidates),
        )

        pred_scores = self.score_head(h.detach())
        return {
            "u_candidates": u_candidates,
            "delta": masked_delta,
            "pred_scores": pred_scores,
            "active_param_mask": param_mask,
        }

    @torch.no_grad()
    def refine_seed_chains(
        self,
        z_text: torch.Tensor,
        z_dry_fx: torch.Tensor,
        z_dry_van: torch.Tensor,
        dry_stats: torch.Tensor,
        seed_chains: Sequence[Sequence[Mapping[str, Any]]],
        top_k_per_seed: Optional[int] = None,
        explore: float = 0.0,
    ) -> Tuple[List[List[Dict[str, Any]]], List[float]]:
        if not seed_chains:
            return [], []
        n_seeds = len(seed_chains)
        exp_val = max(0.0, min(1.0, float(explore)))
        dev = self.text_norm.weight.device
        t = z_text.to(device=dev, dtype=torch.float32).reshape(1, -1).expand(n_seeds, -1)
        dfx = z_dry_fx.to(device=dev, dtype=torch.float32).reshape(1, -1).expand(n_seeds, -1)
        dvan = z_dry_van.to(device=dev, dtype=torch.float32).reshape(1, -1).expand(n_seeds, -1)
        st = dry_stats.to(device=dev, dtype=torch.float32).reshape(1, -1).expand(n_seeds, -1)

        eff_lists: List[List[str]] = []
        inst_id_lists: List[List[str]] = []
        cnt_rows: List[torch.Tensor] = []
        ord_rows: List[torch.Tensor] = []
        u_rows: List[torch.Tensor] = []
        for ch in seed_chains:
            enc = encode_chain(ch)
            eff_lists.append(list(enc["effect_types"]))
            inst_id_lists.append(list(enc["instance_ids"]))
            cnt_rows.append(enc["effect_counts"])
            ord_rows.append(enc["order_positions"])
            u_rows.append(enc["instance_param_vec"])
        counts_t = torch.stack(cnt_rows, dim=0).to(dev)
        ord_t = torch.stack(ord_rows, dim=0).to(dev)
        u0 = torch.stack(u_rows, dim=0).to(dev)

        out = self.forward(t, dfx, dvan, st, counts_t, u0, order_positions=ord_t, explore=exp_val)
        u_cands = out["u_candidates"].cpu()
        scores = out["pred_scores"].cpu()

        k_take = self.num_candidates if top_k_per_seed is None else max(1, min(self.num_candidates, int(top_k_per_seed)))
        chains_out: List[List[Dict[str, Any]]] = []
        scores_out: List[float] = []
        for s_idx in range(n_seeds):
            if exp_val >= 0.45 and k_take < self.num_candidates:
                perm = [0] + [int(x) + 1 for x in torch.randperm(self.num_candidates - 1).tolist()]
                order = perm[:k_take]
            else:
                order = list(range(k_take))
            effs = eff_lists[s_idx]
            inst_ids = inst_id_lists[s_idx]
            for m_idx in order:
                chains_out.append(decode_chain(effs, u_cands[s_idx, m_idx], instance_ids=inst_ids))
                scores_out.append(float(scores[s_idx, m_idx].item()))
        return chains_out, scores_out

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
                "num_blocks": self.num_blocks,
                "num_candidates": self.num_candidates,
                "max_delta": self.max_delta,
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
    def load_checkpoint(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "FXTurboNet":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        cfg = payload["config"]
        model = cls(
            text_dim=int(cfg["text_dim"]),
            audio_dim=int(cfg["audio_dim"]),
            stats_dim=int(cfg["stats_dim"]),
            d_model=int(cfg["d_model"]),
            ff_dim=int(cfg["ff_dim"]),
            num_blocks=int(cfg["num_blocks"]),
            num_candidates=int(cfg["num_candidates"]),
            max_delta=float(cfg.get("max_delta", 3.5)),
        )
        model.load_state_dict(payload["state_dict"])
        model.to(map_location)
        model.eval()
        return model
