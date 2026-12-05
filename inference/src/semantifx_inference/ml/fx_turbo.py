import hashlib
import json
import os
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
    PARAM_LIST,
    decode_chain,
    encode_chain,
)
from .taste_store import compute_schema_fingerprint


def _build_effect_param_matrix() -> torch.Tensor:
    mat = torch.zeros((NUM_EFFECT_TYPES, PARAM_DIM), dtype=torch.float32)
    for eff, (start, end) in EFFECT_PARAM_SLICES.items():
        mat[EFFECT_TO_IDX[eff], start:end] = 1.0
    return mat


def _current_param_keys() -> List[List[str]]:
    return [
        [str(eff), str(pname), str(inst_idx)]
        for inst_idx in range(1, MAX_INSTANCES_PER_TYPE + 1)
        for eff, pname, _spec in PARAM_LIST
    ]


class PersonalTasteAdapter(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        param_dim: int = INSTANCE_PARAM_DIM,
        rank: int = 32,
        max_taste_delta: float = 1.8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.param_dim = int(param_dim)
        self.rank = int(rank)
        self.max_taste_delta = float(max_taste_delta)

        self.in_proj = nn.Linear(self.d_model, self.rank)
        self.in_norm = nn.LayerNorm(self.rank)
        self.cond_proj = nn.Linear(self.d_model, self.rank)
        self.mid = nn.Linear(self.rank, self.rank)
        self.out_delta = nn.Linear(self.rank, self.param_dim)
        self.param_bias = nn.Parameter(torch.zeros(self.param_dim, dtype=torch.float32))

        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)
        nn.init.zeros_(self.out_delta.weight)
        nn.init.zeros_(self.out_delta.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h_low = F.gelu(self.in_norm(self.in_proj(h)))
        c_low = torch.tanh(self.cond_proj(cond))
        z = h_low * (1.0 + c_low) + self.mid(F.gelu(h_low))
        raw = self.out_delta(z) + self.param_bias.unsqueeze(0)
        return self.max_taste_delta * torch.tanh(raw / self.max_taste_delta)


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

        self.taste_adapter: Optional[PersonalTasteAdapter] = None
        self.taste_strength: float = 1.0
        self.taste_adapter_meta: Dict[str, Any] = {}
        self.taste_adapter_needs_retrain: bool = False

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

    def base_fingerprint(self) -> str:
        hasher = hashlib.sha256()
        cfg = {
            "text_dim": self.text_dim,
            "audio_dim": self.audio_dim,
            "stats_dim": self.stats_dim,
            "d_model": self.d_model,
            "ff_dim": self.ff_dim,
            "num_blocks": self.num_blocks,
            "num_candidates": self.num_candidates,
            "max_delta": self.max_delta,
            "param_dim": self.param_dim,
            "num_effects": self.num_effect_types,
        }
        hasher.update(json.dumps(cfg, sort_keys=True).encode("utf-8"))
        for key in sorted(self.state_dict().keys()):
            if key.startswith("taste_adapter."):
                continue
            t = self.state_dict()[key].detach().cpu().float().reshape(-1)
            hasher.update(key.encode("utf-8"))
            hasher.update(str(tuple(t.shape)).encode("utf-8"))
            if t.numel() > 0:
                step = max(1, t.numel() // 16)
                sample = [round(float(x), 5) for x in t[::step][:16].tolist()]
                hasher.update(json.dumps(sample).encode("utf-8"))
        return hasher.hexdigest()[:16]

    def has_active_taste_adapter(self) -> bool:
        return self.taste_adapter is not None and float(self.taste_strength) > 0.0

    def set_taste_adapter(
        self,
        adapter: Optional[PersonalTasteAdapter],
        strength: float = 1.0,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if adapter is not None:
            if int(adapter.param_dim) != self.param_dim:
                raise ValueError("Adapter param_dim %d does not match FXTurboNet param_dim %d" % (adapter.param_dim, self.param_dim))
            dev = self.text_norm.weight.device
            adapter.to(dev)
            adapter.eval()
        self.taste_strength = max(0.0, float(strength))
        self.taste_adapter_meta = dict(meta) if meta else {}
        self.taste_adapter_needs_retrain = False
        self.taste_adapter = adapter

    def clear_taste_adapter(self) -> None:
        self.taste_adapter = None
        self.taste_adapter_meta = {}
        self.taste_adapter_needs_retrain = False

    def save_taste_adapter(
        self,
        path: str | Path,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        if self.taste_adapter is None:
            raise ValueError("No personal taste adapter attached")
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().float() for k, v in self.taste_adapter.state_dict().items()}
        id_hash = hashlib.sha256()
        for k in sorted(sd.keys()):
            t = sd[k].reshape(-1)
            step = max(1, t.numel() // 16)
            id_hash.update(k.encode("utf-8"))
            id_hash.update(json.dumps([round(float(x), 5) for x in t[::step][:16].tolist()]).encode("utf-8"))
        adapter_id = id_hash.hexdigest()[:16]

        safe_meta: Dict[str, Any] = {}
        if meta:
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    safe_meta[str(k)] = v
        safe_meta["adapter_id"] = adapter_id

        payload: Dict[str, Any] = {
            "schema_version": 1,
            "config": {
                "d_model": int(self.taste_adapter.d_model),
                "param_dim": int(self.taste_adapter.param_dim),
                "rank": int(self.taste_adapter.rank),
                "max_taste_delta": float(self.taste_adapter.max_taste_delta),
            },
            "param_keys": _current_param_keys(),
            "base_turbo_fingerprint": self.base_fingerprint(),
            "schema_fingerprint": compute_schema_fingerprint(),
            "adapter_id": adapter_id,
            "meta": safe_meta,
            "state_dict": sd,
        }
        tmp_p = out_p.with_suffix(".tmp.%d" % os.getpid())
        torch.save(payload, tmp_p)
        try:
            os.chmod(tmp_p, 0o600)
        except OSError:
            pass
        os.replace(tmp_p, out_p)
        try:
            os.chmod(out_p, 0o600)
        except OSError:
            pass
        self.taste_adapter_meta = safe_meta
        return out_p

    def load_taste_adapter(
        self,
        path: str | Path,
        strength: float = 1.0,
        verify_fingerprint: bool = True,
    ) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        try:
            payload = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:
            self.taste_adapter_needs_retrain = True
            return False
        if not isinstance(payload, dict):
            self.taste_adapter_needs_retrain = True
            return False
        cfg = payload.get("config")
        sd = payload.get("state_dict")
        saved_keys = payload.get("param_keys")
        saved_fp = str(payload.get("base_turbo_fingerprint", ""))
        if not isinstance(cfg, dict) or not isinstance(sd, dict):
            self.taste_adapter_needs_retrain = True
            return False
        if verify_fingerprint and saved_fp != self.base_fingerprint():
            self.taste_adapter_needs_retrain = True
            return False
        if int(cfg.get("d_model", -1)) != self.d_model:
            self.taste_adapter_needs_retrain = True
            return False
        if int(cfg.get("param_dim", -1)) != self.param_dim or saved_keys != _current_param_keys():
            self.taste_adapter_needs_retrain = True
            return False

        adapter = PersonalTasteAdapter(
            d_model=int(cfg["d_model"]),
            param_dim=int(cfg["param_dim"]),
            rank=int(cfg["rank"]),
            max_taste_delta=float(cfg.get("max_taste_delta", 1.8)),
        )
        try:
            adapter.load_state_dict(sd, strict=True)
        except Exception:
            self.taste_adapter_needs_retrain = True
            return False
        meta = dict(payload.get("meta") or {})
        if "adapter_id" not in meta and payload.get("adapter_id"):
            meta["adapter_id"] = str(payload["adapter_id"])
        self.set_taste_adapter(adapter, strength=strength, meta=meta)
        return True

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
        taste_strength_override: Optional[float] = None,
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
        raw_delta = self.delta_head(h).view(bsz, self.num_candidates, self.param_dim)
        exp_val = max(0.0, min(1.0, float(explore)))
        if (not self.training) and exp_val > 0.0:
            noise = torch.randn_like(raw_delta) * (1.15 * exp_val)
            if self.num_candidates > 1:
                noise[:, 0, :] = noise[:, 0, :] * (0.25 if exp_val >= 0.7 else 0.0)
            raw_delta = raw_delta + noise

        delta_cap = self.max_delta * (1.0 + 0.35 * exp_val)
        base_delta = delta_cap * torch.tanh(raw_delta / delta_cap)

        param_mask = self._active_param_mask(counts)
        masked_base_delta = base_delta * param_mask.unsqueeze(1)
        u0_logit = torch.log(u0 / (1.0 - u0))
        base_logits = u0_logit.unsqueeze(1) + masked_base_delta

        adapter = self.taste_adapter
        strength = float(self.taste_strength if taste_strength_override is None else taste_strength_override)
        if adapter is not None and strength > 0.0:
            t_delta = adapter(h, cond).to(device=dev, dtype=torch.float32)
            masked_taste_delta = (strength * t_delta).unsqueeze(1) * param_mask.unsqueeze(1)
            masked_delta = masked_base_delta + masked_taste_delta
        else:
            masked_taste_delta = torch.zeros_like(masked_base_delta)
            masked_delta = masked_base_delta

        u_logits = u0_logit.unsqueeze(1) + masked_delta
        u_candidates = torch.sigmoid(u_logits)
        u_candidates = torch.where(
            param_mask.unsqueeze(1) > 0.5,
            u_candidates,
            u_raw.unsqueeze(1).expand_as(u_candidates),
        )

        pred_scores = self.score_head(h.detach())
        return {
            "u_candidates": u_candidates,
            "u_logits": u_logits,
            "base_logits": base_logits,
            "delta": masked_delta,
            "taste_delta": masked_taste_delta,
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
        taste_strength_override: Optional[float] = None,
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

        out = self.forward(
            t,
            dfx,
            dvan,
            st,
            counts_t,
            u0,
            order_positions=ord_t,
            explore=exp_val,
            taste_strength_override=taste_strength_override,
        )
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
            "state_dict": {
                k: v.detach().cpu()
                for k, v in self.state_dict().items()
                if not k.startswith("taste_adapter.")
            },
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
        base_sd = {k: v for k, v in payload["state_dict"].items() if not k.startswith("taste_adapter.")}
        model.load_state_dict(base_sd)
        model.to(map_location)
        model.eval()
        return model
