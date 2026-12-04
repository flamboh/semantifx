import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn

from .._generated_effects import EFFECTS, MAX_CHAIN_SLOTS, MAX_INSTANCES_PER_TYPE
from . import compressor, delay, eq, filter as sculpting_filter, modulation, reverb, saturation
from .common import ensure_stereo_batch, restore_shape

RENDERERS: Dict[str, Callable[[torch.Tensor, float, Mapping[str, Any]], torch.Tensor]] = {
    "filter": sculpting_filter.render,
    "eq": eq.render,
    "saturation": saturation.render,
    "compressor": compressor.render,
    "modulation": modulation.render,
    "delay": delay.render,
    "reverb": reverb.render,
}

PARAM_SPECS: Dict[str, Dict[str, Dict[str, Any]]] = {
    effect_type: {
        entry[0]: {
            "name": entry[0],
            "unit": entry[1],
            "min": entry[2],
            "max": entry[3],
            "default": entry[4],
            "neutral": entry[5],
            "scale": entry[6],
            "morph": entry[7],
            "clap_optimizable": entry[8],
            "step": entry[9],
            "display_name": entry[10],
        }
        for entry in params
    }
    for effect_type, _desc, params in EFFECTS
}


def default_parameters(effect_type: str) -> Dict[str, float]:
    specs = PARAM_SPECS[effect_type]
    return {name: float(meta["default"]) for name, meta in specs.items()}


def neutral_parameters(effect_type: str) -> Dict[str, float]:
    specs = PARAM_SPECS[effect_type]
    return {name: float(meta["neutral"]) for name, meta in specs.items()}


def morph_parameter_value(effect_type: str, param_name: str, target_value: Any, amount: Any) -> Any:
    meta = PARAM_SPECS[effect_type][param_name]
    curve = meta["morph"]
    if curve == "none":
        return target_value
    neutral = meta["neutral"]
    if isinstance(target_value, torch.Tensor) or isinstance(amount, torch.Tensor):
        t_val = target_value if isinstance(target_value, torch.Tensor) else torch.as_tensor(float(target_value))
        amt = amount if isinstance(amount, torch.Tensor) else torch.as_tensor(float(amount), device=t_val.device, dtype=t_val.dtype)
        amt = torch.clamp(amt, 0.0, 1.0)
        if curve == "linear":
            return neutral + amt * (t_val - neutral)
        log_n = math.log(float(neutral))
        return torch.exp(log_n + amt * (torch.log(torch.clamp(t_val, min=1e-9)) - log_n))
    a = max(0.0, min(1.0, float(amount)))
    v = float(target_value)
    if curve == "linear":
        return neutral + a * (v - neutral)
    return neutral * ((v / neutral) ** a)


def apply_amount_morph(chain: Sequence[Mapping[str, Any]], amount: float) -> List[Dict[str, Any]]:
    morphed: List[Dict[str, Any]] = []
    for item in chain:
        effect_type = item["effect_type"]
        params = item.get("parameters", {})
        new_params = {
            name: morph_parameter_value(effect_type, name, val, amount)
            for name, val in params.items()
        }
        entry = dict(item)
        entry["parameters"] = new_params
        morphed.append(entry)
    return morphed


def validate_chain(chain: Sequence[Mapping[str, Any]]) -> None:
    if len(chain) > MAX_CHAIN_SLOTS:
        raise ValueError("Chain exceeds maximum slot count %d" % MAX_CHAIN_SLOTS)
    counts: Dict[str, int] = {}
    seen_ids = set()
    for item in chain:
        effect_type = item["effect_type"]
        if effect_type not in RENDERERS:
            raise ValueError("Unknown effect type: %r" % effect_type)
        counts[effect_type] = counts.get(effect_type, 0) + 1
        if counts[effect_type] > MAX_INSTANCES_PER_TYPE:
            raise ValueError("Effect type %r exceeds max instances %d" % (effect_type, MAX_INSTANCES_PER_TYPE))
        inst_id = item.get("instance_id")
        if inst_id is not None:
            if inst_id in seen_ids:
                raise ValueError("Duplicate instance_id: %r" % inst_id)
            seen_ids.add(inst_id)


def render_chain(
    audio: torch.Tensor,
    sample_rate: float,
    chain: Sequence[Mapping[str, Any]],
    amount: float = 1.0,
) -> torch.Tensor:
    validate_chain(chain)
    x, orig_shape = ensure_stereo_batch(audio)
    effective_chain = apply_amount_morph(chain, amount) if amount != 1.0 else chain
    for item in effective_chain:
        if item.get("bypassed", False):
            continue
        renderer = RENDERERS[item["effect_type"]]
        x = renderer(x, sample_rate, item.get("parameters", {}))
    return restore_shape(x, orig_shape)


class DifferentiableChain(nn.Module):
    def __init__(self, chain: Sequence[Mapping[str, Any]]):
        super().__init__()
        validate_chain(chain)
        self.slots: Tuple[Dict[str, Any], ...] = tuple(
            {
                "instance_id": item.get("instance_id", "%s-%d" % (item["effect_type"], idx + 1)),
                "effect_type": item["effect_type"],
                "bypassed": bool(item.get("bypassed", False)),
                "parameters": dict(item.get("parameters", default_parameters(item["effect_type"]))),
            }
            for idx, item in enumerate(chain)
        )

    def forward(
        self,
        audio: torch.Tensor,
        sample_rate: float,
        param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        amount: Any = 1.0,
    ) -> torch.Tensor:
        x, orig_shape = ensure_stereo_batch(audio)
        for slot in self.slots:
            if slot["bypassed"]:
                continue
            effect_type = slot["effect_type"]
            inst_id = slot["instance_id"]
            params = dict(slot["parameters"])
            if param_overrides is not None and inst_id in param_overrides:
                params.update(param_overrides[inst_id])
            if isinstance(amount, torch.Tensor) or float(amount) != 1.0:
                params = {
                    name: morph_parameter_value(effect_type, name, val, amount)
                    for name, val in params.items()
                }
            x = RENDERERS[effect_type](x, sample_rate, params)
        return restore_shape(x, orig_shape)
