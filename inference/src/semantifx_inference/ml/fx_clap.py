import contextlib
import json
import math
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clap_frontend import DEFAULT_CLAP_MODEL_ID, DifferentiableClapFrontend

LORA_TARGET_SUFFIXES: Tuple[str, ...] = ("query", "key", "value", "dense")
PROJECTION_TARGET_NAMES: Tuple[str, ...] = ("linear1", "linear2")


class LoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Linear(base_layer.in_features, self.r, bias=False)
        self.lora_b = nn.Linear(self.r, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_b.weight)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = self.lora_b(self.lora_a(self.dropout(x))) * self.scaling
        return out + delta.to(out.dtype)


class ResidualDeltaFXHead(nn.Module):
    def __init__(self, embed_dim: int = 512, hidden_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim * 2)
        self.fc1 = nn.Linear(embed_dim * 2, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.alpha = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(self, z_wet: torch.Tensor, z_dry: torch.Tensor) -> torch.Tensor:
        diff = z_wet - z_dry.detach()
        feat = torch.cat([z_wet, diff], dim=-1)
        delta = self.fc2(self.drop(self.act(self.fc1(self.norm(feat)))))
        return F.normalize(z_wet + self.alpha * delta, dim=-1)


def _inject_lora_modules(
    root: nn.Module,
    target_names: Tuple[str, ...],
    r: int,
    alpha: float,
    dropout: float,
) -> int:
    replaced = 0
    for name, child in list(root.named_children()):
        if isinstance(child, nn.Linear) and name in target_names:
            setattr(root, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += _inject_lora_modules(child, target_names, r=r, alpha=alpha, dropout=dropout)
    return replaced


class FXClapModel(nn.Module):
    def __init__(
        self,
        clap_model: nn.Module,
        tokenizer=None,
        frontend: Optional[DifferentiableClapFrontend] = None,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.1,
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        self.frontend = frontend if frontend is not None else DifferentiableClapFrontend(high_precision=False)
        self.clap = clap_model
        self.tokenizer = tokenizer
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.embed_dim = int(embed_dim)

        for p in self.clap.parameters():
            p.requires_grad_(False)
        self.clap.eval()

        self.num_audio_lora = _inject_lora_modules(
            self.clap.audio_model,
            LORA_TARGET_SUFFIXES,
            r=self.lora_r,
            alpha=self.lora_alpha,
            dropout=self.lora_dropout,
        )
        self.num_proj_lora = _inject_lora_modules(
            self.clap.audio_projection,
            PROJECTION_TARGET_NAMES,
            r=self.lora_r,
            alpha=self.lora_alpha,
            dropout=self.lora_dropout,
        )
        self.delta_head = ResidualDeltaFXHead(embed_dim=self.embed_dim, hidden_dim=self.embed_dim, dropout=0.1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))
        self._lora_layers: Tuple[LoRALinear, ...] = tuple(
            m for m in self.modules() if isinstance(m, LoRALinear)
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_CLAP_MODEL_ID,
        adapter_dir: Optional[str | Path] = None,
        device: Optional[str | torch.device] = None,
        local_files_only: bool = False,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.1,
        high_precision: bool = False,
    ) -> "FXClapModel":
        from transformers import AutoTokenizer, ClapModel

        cfg_r = lora_r
        cfg_alpha = lora_alpha
        cfg_dropout = lora_dropout
        if adapter_dir is not None:
            cfg_path = Path(adapter_dir) / "config.json"
            if cfg_path.exists():
                with open(cfg_path, "r") as f:
                    cfg = json.load(f)
                cfg_r = int(cfg.get("lora_r", cfg_r))
                cfg_alpha = float(cfg.get("lora_alpha", cfg_alpha))
                cfg_dropout = float(cfg.get("lora_dropout", cfg_dropout))

        clap = ClapModel.from_pretrained(model_id, local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        frontend = DifferentiableClapFrontend(high_precision=high_precision)
        instance = cls(
            clap_model=clap,
            tokenizer=tokenizer,
            frontend=frontend,
            lora_r=cfg_r,
            lora_alpha=cfg_alpha,
            lora_dropout=cfg_dropout,
        )
        if adapter_dir is not None:
            instance.load_adapter(adapter_dir, map_location="cpu")
        if device is not None:
            instance = instance.to(device)
        return instance

    @property
    def device(self) -> torch.device:
        return next(self.delta_head.parameters()).device

    def set_lora_enabled(self, enabled: bool) -> None:
        for layer in self._lora_layers:
            layer.enabled = enabled

    @contextlib.contextmanager
    def vanilla_mode(self) -> Iterator[None]:
        prev = [layer.enabled for layer in self._lora_layers]
        self.set_lora_enabled(False)
        try:
            yield
        finally:
            for layer, state in zip(self._lora_layers, prev):
                layer.enabled = state

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def train(self, mode: bool = True) -> "FXClapModel":
        super().train(mode)
        self.clap.text_model.eval()
        self.clap.text_projection.eval()
        self.clap.audio_model.eval()
        self.clap.audio_projection.eval()
        for layer in self._lora_layers:
            layer.dropout.train(mode)
        self.delta_head.train(mode)
        return self

    def encode_mel_wet(self, input_features: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        model_dtype = next(self.clap.audio_model.parameters()).dtype
        feats = input_features.to(dtype=model_dtype)
        audio_out = self.clap.audio_model(input_features=feats)
        proj = self.clap.audio_projection(audio_out.pooler_output)
        if normalize:
            return F.normalize(proj.float(), dim=-1)
        return proj.float()

    def encode_mel_delta(
        self,
        wet_mels: torch.Tensor,
        dry_mels: Optional[torch.Tensor] = None,
        dry_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_wet = self.encode_mel_wet(wet_mels, normalize=True)
        if dry_emb is None:
            if dry_mels is None:
                raise ValueError("Either dry_mels or dry_emb must be provided.")
            with torch.no_grad():
                z_dry = self.encode_mel_wet(dry_mels, normalize=True).detach()
        else:
            z_dry = F.normalize(dry_emb.float(), dim=-1).detach()
        z_fx = self.delta_head(z_wet, z_dry)
        return z_fx, z_wet

    def encode_audio_wet(self, audio: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        mels = self.frontend(audio)
        return self.encode_mel_wet(mels, normalize=normalize)

    def encode_audio_delta(
        self,
        wet_audio: torch.Tensor,
        dry_audio: Optional[torch.Tensor] = None,
        dry_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        wet_mels = self.frontend(wet_audio)
        dry_mels = None
        if dry_emb is None:
            if dry_audio is None:
                raise ValueError("Either dry_audio or dry_emb must be provided.")
            with torch.no_grad():
                dry_mels = self.frontend(dry_audio)
        return self.encode_mel_delta(wet_mels, dry_mels=dry_mels, dry_emb=dry_emb)

    def encode_audio_vanilla(self, audio: torch.Tensor) -> torch.Tensor:
        with self.vanilla_mode():
            mels = self.frontend(audio)
            return self.encode_mel_wet(mels, normalize=True)

    def encode_mel_vanilla(self, mels: torch.Tensor) -> torch.Tensor:
        with self.vanilla_mode():
            return self.encode_mel_wet(mels, normalize=True)

    @torch.no_grad()
    def encode_text(self, texts: str | Sequence[str], normalize: bool = True) -> torch.Tensor:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded on FXClapModel.")
        text_list = [texts] if isinstance(texts, str) else list(texts)
        encoded = self.tokenizer(text_list, padding=True, truncation=True, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        text_out = self.clap.text_model(**encoded)
        proj = self.clap.text_projection(text_out.pooler_output).float()
        if normalize:
            return F.normalize(proj, dim=-1)
        return proj

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        state: Dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                state[name] = param.detach().cpu()
        return state

    def save_adapter(self, save_dir: str | Path, extra_meta: Optional[Mapping[str, object]] = None) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "fx_clap_adapter.pt"
        torch.save(self.adapter_state_dict(), ckpt_path)
        cfg: Dict[str, object] = {
            "model_id": DEFAULT_CLAP_MODEL_ID,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "embed_dim": self.embed_dim,
            "num_audio_lora": self.num_audio_lora,
            "num_proj_lora": self.num_proj_lora,
        }
        if extra_meta:
            cfg.update(extra_meta)
        with open(out_dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)
        return ckpt_path

    def load_adapter(self, save_dir: str | Path, map_location: str | torch.device = "cpu") -> None:
        ckpt_path = Path(save_dir) / "fx_clap_adapter.pt"
        state = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        own = dict(self.named_parameters())
        missing = []
        for k, v in state.items():
            if k in own:
                own[k].data.copy_(v.to(device=own[k].device, dtype=own[k].dtype))
            else:
                missing.append(k)
        if missing:
            raise KeyError("Unexpected adapter keys: %r" % (missing[:5],))
