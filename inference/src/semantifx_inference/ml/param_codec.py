import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch

from .._generated_effects import EFFECTS, MAX_INSTANCES_PER_TYPE
from ..dsp.chain import PARAM_SPECS, default_parameters, neutral_parameters, validate_chain

EFFECT_ORDER: Tuple[str, ...] = tuple(entry[0] for entry in EFFECTS)
EFFECT_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(EFFECT_ORDER)}
IDX_TO_EFFECT: Dict[int, str] = {idx: name for idx, name in enumerate(EFFECT_ORDER)}

NUM_EFFECT_TYPES: int = len(EFFECT_ORDER)
STOP_TOKEN: int = NUM_EFFECT_TYPES
BOS_TOKEN: int = NUM_EFFECT_TYPES + 1
PAD_TOKEN: int = NUM_EFFECT_TYPES + 2
SEQ_OUTPUT_VOCAB: int = NUM_EFFECT_TYPES + 1
SEQ_INPUT_VOCAB: int = NUM_EFFECT_TYPES + 3
MAX_PRIOR_SLOTS: int = 7

PARAM_LIST: Tuple[Tuple[str, str, Dict[str, Any]], ...] = tuple(
    (effect_type, param_entry[0], PARAM_SPECS[effect_type][param_entry[0]])
    for effect_type, _desc, params in EFFECTS
    for param_entry in params
)

PARAM_DIM: int = len(PARAM_LIST)

PARAM_INDEX: Dict[Tuple[str, str], int] = {
    (eff, pname): idx for idx, (eff, pname, _spec) in enumerate(PARAM_LIST)
}

EFFECT_PARAM_SLICES: Dict[str, Tuple[int, int]] = {}
_cursor = 0
for _effect_type, _desc, _params in EFFECTS:
    EFFECT_PARAM_SLICES[_effect_type] = (_cursor, _cursor + len(_params))
    _cursor += len(_params)

EQ_BAND_NAMES: Tuple[Tuple[str, str, str], ...] = (
    ("low_shelf_gain_db", "low_shelf_cutoff_freq", "low_shelf_q_factor"),
    ("band0_gain_db", "band0_cutoff_freq", "band0_q_factor"),
    ("band1_gain_db", "band1_cutoff_freq", "band1_q_factor"),
    ("band2_gain_db", "band2_cutoff_freq", "band2_q_factor"),
    ("band3_gain_db", "band3_cutoff_freq", "band3_q_factor"),
    ("high_shelf_gain_db", "high_shelf_cutoff_freq", "high_shelf_q_factor"),
)

EQ_BAND_INDICES: Tuple[Tuple[int, int, int], ...] = tuple(
    (
        PARAM_INDEX[("eq", g)],
        PARAM_INDEX[("eq", f)],
        PARAM_INDEX[("eq", q)],
    )
    for g, f, q in EQ_BAND_NAMES
)


def normalize_scalar(value: float, spec: Mapping[str, Any]) -> float:
    lo = float(spec["min"])
    hi = float(spec["max"])
    v = max(lo, min(hi, float(value)))
    if spec["scale"] == "log":
        log_lo = math.log(max(lo, 1e-9))
        log_hi = math.log(max(hi, 1e-9))
        return max(0.0, min(1.0, (math.log(max(v, 1e-9)) - log_lo) / (log_hi - log_lo)))
    return max(0.0, min(1.0, (v - lo) / (hi - lo)))


def denormalize_scalar(norm: float, spec: Mapping[str, Any]) -> float:
    lo = float(spec["min"])
    hi = float(spec["max"])
    u = max(0.0, min(1.0, float(norm)))
    if spec["scale"] == "log":
        log_lo = math.log(max(lo, 1e-9))
        log_hi = math.log(max(hi, 1e-9))
        return math.exp(log_lo + u * (log_hi - log_lo))
    return lo + u * (hi - lo)


def denormalize_tensor(norm: torch.Tensor, spec: Mapping[str, Any]) -> torch.Tensor:
    lo = float(spec["min"])
    hi = float(spec["max"])
    u = torch.clamp(norm, 0.0, 1.0)
    if spec["scale"] == "log":
        log_lo = math.log(max(lo, 1e-9))
        log_hi = math.log(max(hi, 1e-9))
        return torch.exp(log_lo + u * (log_hi - log_lo))
    return lo + u * (hi - lo)


def normalize_tensor(val: torch.Tensor, spec: Mapping[str, Any]) -> torch.Tensor:
    lo = float(spec["min"])
    hi = float(spec["max"])
    v = torch.clamp(val, lo, hi)
    if spec["scale"] == "log":
        log_lo = math.log(max(lo, 1e-9))
        log_hi = math.log(max(hi, 1e-9))
        return torch.clamp((torch.log(torch.clamp_min(v, 1e-9)) - log_lo) / (log_hi - log_lo), 0.0, 1.0)
    return torch.clamp((v - lo) / (hi - lo), 0.0, 1.0)


DEFAULT_NORM_VEC: Tuple[float, ...] = tuple(
    normalize_scalar(float(spec["default"]), spec) for _eff, _name, spec in PARAM_LIST
)

NEUTRAL_NORM_VEC: Tuple[float, ...] = tuple(
    normalize_scalar(float(spec["neutral"]), spec) for _eff, _name, spec in PARAM_LIST
)

CLAP_OPT_MASK: Tuple[bool, ...] = tuple(bool(spec["clap_optimizable"]) for _eff, _name, spec in PARAM_LIST)


def encode_chain(
    chain: Sequence[Mapping[str, Any]],
    eq_unity_threshold_db: float = 0.5,
) -> Dict[str, torch.Tensor]:
    seq = torch.full((MAX_PRIOR_SLOTS + 1,), PAD_TOKEN, dtype=torch.long)
    param_vec = torch.tensor(NEUTRAL_NORM_VEC, dtype=torch.float32)
    active_mask = torch.zeros(PARAM_DIM, dtype=torch.float32)
    loss_mask = torch.zeros(PARAM_DIM, dtype=torch.float32)
    effect_multihot = torch.zeros(NUM_EFFECT_TYPES, dtype=torch.float32)

    valid_slots = [item for item in chain if not item.get("bypassed", False)][:MAX_PRIOR_SLOTS]
    for step_idx, item in enumerate(valid_slots):
        eff = item["effect_type"]
        seq[step_idx] = EFFECT_TO_IDX[eff]
        effect_multihot[EFFECT_TO_IDX[eff]] = 1.0
        start, end = EFFECT_PARAM_SLICES[eff]
        if active_mask[start] < 0.5:
            params = item.get("parameters", default_parameters(eff))
            defaults = default_parameters(eff)
            for idx in range(start, end):
                _e, pname, spec = PARAM_LIST[idx]
                val = float(params.get(pname, defaults[pname]))
                param_vec[idx] = normalize_scalar(val, spec)
                active_mask[idx] = 1.0
                loss_mask[idx] = 1.0
            if eff == "eq":
                for g_idx, f_idx, q_idx in EQ_BAND_INDICES:
                    g_name = PARAM_LIST[g_idx][1]
                    gain_db = float(params.get(g_name, 0.0))
                    if abs(gain_db) < eq_unity_threshold_db:
                        loss_mask[f_idx] = 0.0
                        loss_mask[q_idx] = 0.0
    seq[len(valid_slots)] = STOP_TOKEN
    return {
        "seq_tokens": seq,
        "seq_len": torch.tensor(len(valid_slots), dtype=torch.long),
        "effect_multihot": effect_multihot,
        "param_vec": param_vec,
        "active_mask": active_mask,
        "loss_mask": loss_mask,
    }


def decode_chain(
    effect_types: Sequence[str],
    param_vec: Sequence[float] | torch.Tensor,
) -> List[Dict[str, Any]]:
    if isinstance(param_vec, torch.Tensor):
        vec = [float(x) for x in param_vec.detach().cpu().reshape(-1).tolist()]
    else:
        vec = [float(x) for x in param_vec]
    if len(vec) != PARAM_DIM:
        raise ValueError("Expected param_vec length %d, got %d" % (PARAM_DIM, len(vec)))

    counts: Dict[str, int] = {}
    chain: List[Dict[str, Any]] = []
    for eff in effect_types:
        if eff not in EFFECT_TO_IDX:
            continue
        c = counts.get(eff, 0) + 1
        if c > MAX_INSTANCES_PER_TYPE:
            continue
        counts[eff] = c
        start, end = EFFECT_PARAM_SLICES[eff]
        params: Dict[str, float] = {}
        for idx in range(start, end):
            _e, pname, spec = PARAM_LIST[idx]
            val = denormalize_scalar(vec[idx], spec)
            if c == 2:
                neutral = float(spec["neutral"])
                if spec["morph"] == "linear":
                    val = neutral + 0.55 * (val - neutral)
                elif spec["morph"] == "log":
                    val = neutral * ((val / max(neutral, 1e-9)) ** 0.55)
            params[pname] = float(val)
        chain.append(
            {
                "instance_id": "%s-%d" % (eff, c),
                "effect_type": eff,
                "parameters": params,
            }
        )
    validate_chain(chain)
    return chain


def _parse_valid_instance_id(instance_id: Any, effect_type: str) -> int | None:
    if not isinstance(instance_id, str):
        return None
    prefix = effect_type + "-"
    if not instance_id.startswith(prefix):
        return None
    tail = instance_id[len(prefix) :]
    if not tail.isdigit():
        return None
    ordinal = int(tail)
    if 1 <= ordinal <= MAX_INSTANCES_PER_TYPE:
        return ordinal
    return None


def normalize_chain_params(chain: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = {}
    filtered: List[Mapping[str, Any]] = []
    for item in chain:
        eff = item["effect_type"]
        if eff not in EFFECT_TO_IDX:
            continue
        c = counts.get(eff, 0) + 1
        if c > MAX_INSTANCES_PER_TYPE:
            continue
        counts[eff] = c
        filtered.append(item)

    used_ordinals: Dict[str, set[int]] = {}
    assigned_ordinals: List[int | None] = [None] * len(filtered)
    for idx, item in enumerate(filtered):
        eff = item["effect_type"]
        ordinal = _parse_valid_instance_id(item.get("instance_id"), eff)
        if ordinal is not None:
            used = used_ordinals.setdefault(eff, set())
            if ordinal not in used:
                used.add(ordinal)
                assigned_ordinals[idx] = ordinal

    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(filtered):
        eff = item["effect_type"]
        ordinal = assigned_ordinals[idx]
        if ordinal is None:
            used = used_ordinals.setdefault(eff, set())
            for cand in range(1, MAX_INSTANCES_PER_TYPE + 1):
                if cand not in used:
                    ordinal = cand
                    used.add(cand)
                    break
        defaults = default_parameters(eff)
        raw_params = item.get("parameters", {})
        clean_params: Dict[str, float] = {}
        for pname, spec in PARAM_SPECS[eff].items():
            raw = float(raw_params.get(pname, defaults[pname]))
            clean_params[pname] = max(float(spec["min"]), min(float(spec["max"]), raw))
        out.append(
            {
                "instance_id": "%s-%d" % (eff, ordinal),
                "effect_type": eff,
                "bypassed": bool(item.get("bypassed", False)),
                "parameters": clean_params,
            }
        )
    validate_chain(out)
    return out


def chain_effect_types(chain: Sequence[Mapping[str, Any]]) -> List[str]:
    return [item["effect_type"] for item in chain if not item.get("bypassed", False)]


def is_neutral_chain(chain: Sequence[Mapping[str, Any]]) -> bool:
    if not chain:
        return True
    for item in chain:
        if item.get("bypassed", False):
            continue
        eff = item["effect_type"]
        neut = neutral_parameters(eff)
        params = item.get("parameters", {})
        for pname, nval in neut.items():
            spec = PARAM_SPECS[eff][pname]
            if abs(normalize_scalar(float(params.get(pname, nval)), spec) - normalize_scalar(nval, spec)) > 0.03:
                return False
    return True
