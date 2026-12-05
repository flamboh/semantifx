import math
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn

from .._generated_effects import EFFECTS, MAX_CHAIN_SLOTS, MAX_INSTANCES_PER_TYPE
from . import (
    bitcrusher,
    compressor,
    delay,
    eq,
    filter as sculpting_filter,
    modulation,
    resonator,
    reverb,
    saturation,
    shifter,
    tremolo,
)
from .common import (
    ensure_stereo_batch,
    fft_device_and_dtype,
    from_fft_work,
    get_freq_grid,
    next_pow2,
    restore_shape,
    to_fft_work,
)

FUSABLE_LINEAR_TYPES = ("filter", "eq")

RENDERERS: Dict[str, Callable[..., torch.Tensor]] = {
    "filter": sculpting_filter.render,
    "eq": eq.render,
    "saturation": saturation.render,
    "compressor": compressor.render,
    "modulation": modulation.render,
    "delay": delay.render,
    "reverb": reverb.render,
    "bitcrusher": bitcrusher.render,
    "tremolo": tremolo.render,
    "resonator": resonator.render,
    "shifter": shifter.render,
}


def render_fused_filter_eq(
    audio: torch.Tensor,
    sample_rate: float,
    stages: Sequence[Tuple[str, Mapping[str, Any]]],
    fast: bool = True,
) -> torch.Tensor:
    x, orig_shape = ensure_stereo_batch(audio)
    batch_size, _, length = x.shape
    if length == 0 or not stages:
        return audio

    dev = x.device
    dtype = x.dtype
    fft_dev, work_dtype, complex_dtype = fft_device_and_dtype(dev, fast=fast)
    sr = float(sample_rate)
    pad_s = 0.5 if fast else 1.5
    n_fft = next_pow2(length + math.ceil(pad_s * sr))
    _omega, z_inv1, z_inv2, omz2, opz2, omz_opz = get_freq_grid(n_fft, sr, fft_dev, work_dtype)

    h_total = torch.ones((batch_size, z_inv1.shape[1]), device=fft_dev, dtype=complex_dtype)
    for effect_type, params in stages:
        if effect_type == "filter":
            h_stage = sculpting_filter.compute_response(
                sr,
                params,
                batch_size,
                fft_dev,
                work_dtype,
                z_inv1,
                z_inv2,
                omz2=omz2,
                opz2=opz2,
                omz_opz=omz_opz,
            )
        else:
            h_stage = eq.compute_response(
                sr,
                params,
                batch_size,
                fft_dev,
                work_dtype,
                z_inv1,
                z_inv2,
                omz2=omz2,
                opz2=opz2,
                omz_opz=omz_opz,
            )
        h_total = h_total * h_stage

    x_work = to_fft_work(x, fft_dev, work_dtype)
    y_work = torch.fft.irfft(torch.fft.rfft(x_work, n=n_fft) * h_total.unsqueeze(1), n=n_fft)[..., :length]
    return restore_shape(from_fft_work(y_work, dev, dtype), orig_shape)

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
    fast: bool = False,
) -> torch.Tensor:
    validate_chain(chain)
    x, orig_shape = ensure_stereo_batch(audio)
    effective_chain = apply_amount_morph(chain, amount) if amount != 1.0 else chain
    active_items = [item for item in effective_chain if not item.get("bypassed", False)]
    idx = 0
    n_items = len(active_items)
    while idx < n_items:
        item = active_items[idx]
        eff = item["effect_type"]
        if fast and eff in FUSABLE_LINEAR_TYPES:
            stages: List[Tuple[str, Mapping[str, Any]]] = [(eff, item.get("parameters", {}))]
            idx += 1
            while idx < n_items and active_items[idx]["effect_type"] in FUSABLE_LINEAR_TYPES:
                stages.append((active_items[idx]["effect_type"], active_items[idx].get("parameters", {})))
                idx += 1
            if len(stages) > 1:
                x = render_fused_filter_eq(x, sample_rate, stages, fast=True)
            else:
                x = RENDERERS[stages[0][0]](x, sample_rate, stages[0][1], fast=True)
            continue
        x = RENDERERS[eff](x, sample_rate, item.get("parameters", {}), fast=fast)
        idx += 1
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
        fast: bool = False,
    ) -> torch.Tensor:
        x, orig_shape = ensure_stereo_batch(audio)
        resolved: List[Tuple[str, Dict[str, Any]]] = []
        morph_needed = isinstance(amount, torch.Tensor) or float(amount) != 1.0
        for slot in self.slots:
            if slot["bypassed"]:
                continue
            effect_type = slot["effect_type"]
            inst_id = slot["instance_id"]
            params = dict(slot["parameters"])
            if param_overrides is not None and inst_id in param_overrides:
                params.update(param_overrides[inst_id])
            if morph_needed:
                params = {
                    name: morph_parameter_value(effect_type, name, val, amount)
                    for name, val in params.items()
                }
            resolved.append((effect_type, params))

        idx = 0
        n_items = len(resolved)
        while idx < n_items:
            eff, params = resolved[idx]
            if fast and eff in FUSABLE_LINEAR_TYPES:
                stages: List[Tuple[str, Mapping[str, Any]]] = [(eff, params)]
                idx += 1
                while idx < n_items and resolved[idx][0] in FUSABLE_LINEAR_TYPES:
                    stages.append(resolved[idx])
                    idx += 1
                if len(stages) > 1:
                    x = render_fused_filter_eq(x, sample_rate, stages, fast=True)
                else:
                    x = RENDERERS[stages[0][0]](x, sample_rate, stages[0][1], fast=True)
                continue
            x = RENDERERS[eff](x, sample_rate, params, fast=fast)
            idx += 1
        return restore_shape(x, orig_shape)
