import contextlib
import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple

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


def _replace_lora_with_linear(root: nn.Module, merge: bool) -> None:
    for name, child in list(root.named_children()):
        if isinstance(child, LoRALinear):
            base = child.base
            merged = nn.Linear(
                base.in_features,
                base.out_features,
                bias=(base.bias is not None),
            )
            with torch.no_grad():
                w = base.weight.detach().float()
                if merge:
                    delta = child.scaling * (child.lora_b.weight.detach().float() @ child.lora_a.weight.detach().float())
                    w = w + delta
                merged.weight.copy_(w)
                if base.bias is not None and merged.bias is not None:
                    merged.bias.copy_(base.bias.detach().float())
            setattr(root, name, merged)
        else:
            _replace_lora_with_linear(child, merge=merge)


def _clone_and_merge_lora(module: nn.Module, merge: bool, device: torch.device, dtype: torch.dtype) -> nn.Module:
    cloned = copy.deepcopy(module)
    _replace_lora_with_linear(cloned, merge=merge)
    cloned = cloned.to(device=device, dtype=dtype)
    for p in cloned.parameters():
        p.requires_grad_(False)
    cloned.eval()
    return cloned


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
        self._lora_active: bool = True
        self._fast_clones: Optional[Dict[str, Any]] = None
        self.auto_fast_clones: bool = True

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

    def _apply(self, fn):
        res = super()._apply(fn)
        self._fast_clones = None
        return res

    def clear_fast_inference_clones(self) -> None:
        self._fast_clones = None

    def build_fast_inference_clones(
        self,
        dtype: Optional[torch.dtype] = None,
        vanilla_device: Optional[str | torch.device] = None,
        compile_audio: bool = False,
    ) -> None:
        fx_dev = self.device
        van_dev = torch.device(vanilla_device) if vanilla_device is not None else fx_dev
        fx_dtype = dtype if dtype is not None else (torch.bfloat16 if fx_dev.type in ("cuda", "mps") else torch.float32)
        van_dtype = dtype if dtype is not None else (torch.bfloat16 if van_dev.type in ("cuda", "mps") else torch.float32)

        fx_audio = _clone_and_merge_lora(self.clap.audio_model, merge=True, device=fx_dev, dtype=fx_dtype)
        fx_proj = _clone_and_merge_lora(self.clap.audio_projection, merge=True, device=fx_dev, dtype=fx_dtype)
        van_audio = _clone_and_merge_lora(self.clap.audio_model, merge=False, device=van_dev, dtype=van_dtype)
        van_proj = _clone_and_merge_lora(self.clap.audio_projection, merge=False, device=van_dev, dtype=van_dtype)

        text_model = copy.deepcopy(self.clap.text_model).to(device=fx_dev, dtype=fx_dtype).eval()
        text_proj = copy.deepcopy(self.clap.text_projection).to(device=fx_dev, dtype=fx_dtype).eval()
        for p in text_model.parameters():
            p.requires_grad_(False)
        for p in text_proj.parameters():
            p.requires_grad_(False)

        if compile_audio and fx_dev.type == "cuda" and hasattr(torch, "compile"):
            fx_audio = torch.compile(fx_audio, mode="default")
            if van_dev.type == "cuda":
                van_audio = torch.compile(van_audio, mode="default")

        self._fast_clones = {
            "fx_audio": fx_audio,
            "fx_proj": fx_proj,
            "fx_device": fx_dev,
            "fx_dtype": fx_dtype,
            "van_audio": van_audio,
            "van_proj": van_proj,
            "van_device": van_dev,
            "van_dtype": van_dtype,
            "text_model": text_model,
            "text_proj": text_proj,
        }

    def _get_fast_clones(self) -> Optional[Dict[str, Any]]:
        if self.training:
            return None
        if self._fast_clones is not None:
            return self._fast_clones
        if self.auto_fast_clones and self.device.type in ("cuda", "mps"):
            self.build_fast_inference_clones()
            return self._fast_clones
        return None

    def set_lora_enabled(self, enabled: bool) -> None:
        self._lora_active = bool(enabled)
        for layer in self._lora_layers:
            layer.enabled = enabled

    @contextlib.contextmanager
    def vanilla_mode(self) -> Iterator[None]:
        prev = [layer.enabled for layer in self._lora_layers]
        prev_active = self._lora_active
        self.set_lora_enabled(False)
        try:
            yield
        finally:
            self._lora_active = prev_active
            for layer, state in zip(self._lora_layers, prev):
                layer.enabled = state

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def train(self, mode: bool = True) -> "FXClapModel":
        super().train(mode)
        if mode:
            self._fast_clones = None
        self.clap.text_model.eval()
        self.clap.text_projection.eval()
        self.clap.audio_model.eval()
        self.clap.audio_projection.eval()
        for layer in self._lora_layers:
            layer.dropout.train(mode)
        self.delta_head.train(mode)
        return self

    def encode_mel_wet(self, input_features: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        clones = self._get_fast_clones()
        if clones is not None:
            if self._lora_active:
                feats = input_features.to(device=clones["fx_device"], dtype=clones["fx_dtype"])
                audio_out = clones["fx_audio"](input_features=feats)
                proj = clones["fx_proj"](audio_out.pooler_output).float()
            else:
                feats = input_features.to(device=clones["van_device"], dtype=clones["van_dtype"])
                audio_out = clones["van_audio"](input_features=feats)
                proj = clones["van_proj"](audio_out.pooler_output).float().to(self.device)
            if normalize:
                return F.normalize(proj, dim=-1)
            return proj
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

    def encode_mel_both(
        self,
        wet_mels: torch.Tensor,
        dry_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        clones = self._get_fast_clones()
        z_dry = F.normalize(dry_emb.float(), dim=-1).detach()
        if (
            clones is not None
            and clones["fx_device"].type == "cuda"
            and clones["van_device"].type == "cuda"
            and clones["fx_device"] != clones["van_device"]
        ):
            van_feats = wet_mels.to(device=clones["van_device"], dtype=clones["van_dtype"], non_blocking=True)
            fx_feats = wet_mels.to(device=clones["fx_device"], dtype=clones["fx_dtype"])
            van_out = clones["van_audio"](input_features=van_feats)
            van_proj = clones["van_proj"](van_out.pooler_output).float()
            fx_out = clones["fx_audio"](input_features=fx_feats)
            fx_proj = clones["fx_proj"](fx_out.pooler_output).float()
            z_wet = F.normalize(fx_proj, dim=-1)
            z_fx = self.delta_head(z_wet, z_dry)
            z_van = F.normalize(van_proj, dim=-1).to(self.device)
            return z_fx, z_wet, z_van
        z_fx, z_wet = self.encode_mel_delta(wet_mels, dry_emb=z_dry)
        z_van = self.encode_mel_vanilla(wet_mels)
        return z_fx, z_wet, z_van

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
        mels = self.frontend(audio)
        return self.encode_mel_vanilla(mels)

    def encode_mel_vanilla(self, mels: torch.Tensor) -> torch.Tensor:
        clones = self._get_fast_clones()
        if clones is not None:
            feats = mels.to(device=clones["van_device"], dtype=clones["van_dtype"])
            audio_out = clones["van_audio"](input_features=feats)
            proj = clones["van_proj"](audio_out.pooler_output).float()
            return F.normalize(proj, dim=-1).to(self.device)
        with self.vanilla_mode():
            return self.encode_mel_wet(mels, normalize=True)

    @torch.no_grad()
    def encode_text(self, texts: str | Sequence[str], normalize: bool = True) -> torch.Tensor:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded on FXClapModel.")
        text_list = [texts] if isinstance(texts, str) else list(texts)
        encoded = self.tokenizer(text_list, padding=True, truncation=True, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        clones = self._get_fast_clones()
        if clones is not None:
            text_out = clones["text_model"](**encoded)
            proj = clones["text_proj"](text_out.pooler_output).float()
        else:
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
        self._fast_clones = None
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
