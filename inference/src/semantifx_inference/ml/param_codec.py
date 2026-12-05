import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .._generated_effects import EFFECTS, MAX_CHAIN_SLOTS, MAX_INSTANCES_PER_TYPE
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
MAX_PRIOR_SLOTS: int = MAX_CHAIN_SLOTS

CREATIVE_EFFECT_TYPES: Tuple[str, ...] = ("bitcrusher", "tremolo", "resonator", "shifter")
CREATIVE_EFFECT_INDICES: Tuple[int, ...] = tuple(
    EFFECT_TO_IDX[e] for e in CREATIVE_EFFECT_TYPES if e in EFFECT_TO_IDX
)

PARAM_LIST: Tuple[Tuple[str, str, Dict[str, Any]], ...] = tuple(
    (effect_type, param_entry[0], PARAM_SPECS[effect_type][param_entry[0]])
    for effect_type, _desc, params in EFFECTS
    for param_entry in params
)

PARAM_DIM: int = len(PARAM_LIST)
INSTANCE_PARAM_DIM: int = MAX_INSTANCES_PER_TYPE * PARAM_DIM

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

DEFAULT_INSTANCE_NORM_VEC: Tuple[float, ...] = DEFAULT_NORM_VEC * MAX_INSTANCES_PER_TYPE
NEUTRAL_INSTANCE_NORM_VEC: Tuple[float, ...] = NEUTRAL_NORM_VEC * MAX_INSTANCES_PER_TYPE
INSTANCE_CLAP_OPT_MASK: Tuple[bool, ...] = CLAP_OPT_MASK * MAX_INSTANCES_PER_TYPE


def compute_order_positions(effect_types: Sequence[str]) -> torch.Tensor:
    pos_sum = torch.zeros(NUM_EFFECT_TYPES, dtype=torch.float32)
    counts = torch.zeros(NUM_EFFECT_TYPES, dtype=torch.float32)
    n = len(effect_types)
    if n == 0:
        return pos_sum
    denom = float(max(1, n))
    for idx, eff in enumerate(effect_types):
        e_idx = EFFECT_TO_IDX.get(eff)
        if e_idx is None:
            continue
        pos_sum[e_idx] += float(idx + 1) / denom
        counts[e_idx] += 1.0
    return torch.where(counts > 0.0, pos_sum / counts.clamp_min(1.0), torch.zeros_like(pos_sum))


def compute_order_positions_from_seq(seq_tokens: torch.Tensor) -> torch.Tensor:
    bsz, seq_len = seq_tokens.shape
    device = seq_tokens.device
    out = torch.zeros((bsz, NUM_EFFECT_TYPES), device=device, dtype=torch.float32)
    for b in range(bsz):
        valid_effs: List[int] = []
        for s in range(seq_len):
            tok = int(seq_tokens[b, s].item())
            if 0 <= tok < NUM_EFFECT_TYPES:
                valid_effs.append(tok)
            else:
                break
        n = len(valid_effs)
        if n == 0:
            continue
        sums = [0.0] * NUM_EFFECT_TYPES
        cnts = [0] * NUM_EFFECT_TYPES
        denom = float(n)
        for pos_i, tok in enumerate(valid_effs):
            sums[tok] += float(pos_i + 1) / denom
            cnts[tok] += 1
        for tok in range(NUM_EFFECT_TYPES):
            if cnts[tok] > 0:
                out[b, tok] = sums[tok] / float(cnts[tok])
    return out


def encode_chain(
    chain: Sequence[Mapping[str, Any]],
    eq_unity_threshold_db: float = 0.5,
) -> Dict[str, Any]:
    seq = torch.full((MAX_PRIOR_SLOTS + 1,), PAD_TOKEN, dtype=torch.long)
    inst_param_vec = torch.tensor(NEUTRAL_INSTANCE_NORM_VEC, dtype=torch.float32)
    inst_active_mask = torch.zeros(INSTANCE_PARAM_DIM, dtype=torch.float32)
    inst_loss_mask = torch.zeros(INSTANCE_PARAM_DIM, dtype=torch.float32)
    effect_multihot = torch.zeros(NUM_EFFECT_TYPES, dtype=torch.float32)
    effect_counts = torch.zeros(NUM_EFFECT_TYPES, dtype=torch.float32)

    valid_slots: List[Mapping[str, Any]] = []
    occ_seen: Dict[str, int] = {}
    for item in chain:
        if item.get("bypassed", False):
            continue
        eff = item.get("effect_type", "")
        if eff not in EFFECT_TO_IDX:
            continue
        c = occ_seen.get(eff, 0)
        if c >= MAX_INSTANCES_PER_TYPE:
            continue
        occ_seen[eff] = c + 1
        valid_slots.append(item)
        if len(valid_slots) >= MAX_PRIOR_SLOTS:
            break

    occ_cursor: Dict[str, int] = {}
    eff_names: List[str] = []
    inst_ids: List[str] = []
    for step_idx, item in enumerate(valid_slots):
        eff = item["effect_type"]
        e_idx = EFFECT_TO_IDX[eff]
        occ = occ_cursor.get(eff, 0)
        occ_cursor[eff] = occ + 1

        seq[step_idx] = e_idx
        eff_names.append(eff)
        raw_id = item.get("instance_id")
        if _parse_valid_instance_id(raw_id, eff) is not None:
            inst_ids.append(str(raw_id))
        else:
            inst_ids.append("%s-%d" % (eff, occ + 1))

        effect_multihot[e_idx] = 1.0
        effect_counts[e_idx] += 1.0

        start, end = EFFECT_PARAM_SLICES[eff]
        offset = occ * PARAM_DIM
        params = item.get("parameters", default_parameters(eff))
        defaults = default_parameters(eff)
        for idx in range(start, end):
            _e, pname, spec = PARAM_LIST[idx]
            val = float(params.get(pname, defaults[pname]))
            inst_param_vec[offset + idx] = normalize_scalar(val, spec)
            inst_active_mask[offset + idx] = 1.0
            inst_loss_mask[offset + idx] = 1.0
        if eff == "eq":
            for g_idx, f_idx, q_idx in EQ_BAND_INDICES:
                g_name = PARAM_LIST[g_idx][1]
                gain_db = float(params.get(g_name, 0.0))
                if abs(gain_db) < eq_unity_threshold_db:
                    inst_loss_mask[offset + f_idx] = 0.0
                    inst_loss_mask[offset + q_idx] = 0.0

    seq[len(valid_slots)] = STOP_TOKEN
    order_positions = compute_order_positions(eff_names)
    return {
        "seq_tokens": seq,
        "seq_len": torch.tensor(len(valid_slots), dtype=torch.long),
        "effect_multihot": effect_multihot,
        "effect_counts": effect_counts,
        "order_positions": order_positions,
        "param_vec": inst_param_vec[:PARAM_DIM].clone(),
        "active_mask": inst_active_mask[:PARAM_DIM].clone(),
        "loss_mask": inst_loss_mask[:PARAM_DIM].clone(),
        "instance_param_vec": inst_param_vec,
        "instance_active_mask": inst_active_mask,
        "instance_loss_mask": inst_loss_mask,
        "effect_types": eff_names,
        "instance_ids": inst_ids,
    }


def decode_chain(
    effect_types: Sequence[str],
    param_vec: Sequence[float] | torch.Tensor,
    instance_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    if isinstance(param_vec, torch.Tensor):
        vec = [float(x) for x in param_vec.detach().cpu().reshape(-1).tolist()]
    else:
        vec = [float(x) for x in param_vec]
    if len(vec) not in (PARAM_DIM, INSTANCE_PARAM_DIM):
        raise ValueError(
            "Expected param_vec length %d or %d, got %d" % (PARAM_DIM, INSTANCE_PARAM_DIM, len(vec))
        )
    has_per_instance = len(vec) == INSTANCE_PARAM_DIM

    counts: Dict[str, int] = {}
    used_ids: set[str] = set()
    chain: List[Dict[str, Any]] = []
    for pos_i, eff in enumerate(effect_types):
        if eff not in EFFECT_TO_IDX:
            continue
        c = counts.get(eff, 0) + 1
        if c > MAX_INSTANCES_PER_TYPE:
            continue
        counts[eff] = c
        start, end = EFFECT_PARAM_SLICES[eff]
        offset = (c - 1) * PARAM_DIM if has_per_instance else 0
        params: Dict[str, float] = {}
        for idx in range(start, end):
            _e, pname, spec = PARAM_LIST[idx]
            val = denormalize_scalar(vec[offset + idx], spec)
            if c == 2 and not has_per_instance:
                neutral = float(spec["neutral"])
                if spec["morph"] == "linear":
                    val = neutral + 0.55 * (val - neutral)
                elif spec["morph"] == "log":
                    val = neutral * ((val / max(neutral, 1e-9)) ** 0.55)
            params[pname] = float(val)

        inst_id: Optional[str] = None
        if instance_ids is not None and pos_i < len(instance_ids):
            cand_id = instance_ids[pos_i]
            if _parse_valid_instance_id(cand_id, eff) is not None and cand_id not in used_ids:
                inst_id = str(cand_id)
        if inst_id is None:
            for cand_ord in range(1, MAX_INSTANCES_PER_TYPE + 1):
                cand = "%s-%d" % (eff, cand_ord)
                if cand not in used_ids:
                    inst_id = cand
                    break
        used_ids.add(inst_id or ("%s-%d" % (eff, c)))
        chain.append(
            {
                "instance_id": inst_id or ("%s-%d" % (eff, c)),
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


def _levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    la = len(seq_a)
    lb = len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = seq_a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _slot_audible_param_distance(
    eff: str,
    params_a: Mapping[str, Any],
    params_b: Mapping[str, Any],
    eq_unity_threshold_db: float = 0.5,
) -> float:
    specs = PARAM_SPECS[eff]
    defaults = default_parameters(eff)
    if "mix" in specs:
        mix_a = float(params_a.get("mix", defaults["mix"]))
        mix_b = float(params_b.get("mix", defaults["mix"]))
        if mix_a < 0.03 and mix_b < 0.03:
            return abs(mix_a - mix_b)
    if eff == "tremolo":
        dep_a = float(params_a.get("depth", defaults["depth"]))
        dep_b = float(params_b.get("depth", defaults["depth"]))
        if dep_a < 0.03 and dep_b < 0.03:
            return abs(dep_a - dep_b)

    inactive_eq_params: set[str] = set()
    if eff == "eq":
        for g_name, f_name, q_name in EQ_BAND_NAMES:
            ga = float(params_a.get(g_name, 0.0))
            gb = float(params_b.get(g_name, 0.0))
            if abs(ga) < eq_unity_threshold_db and abs(gb) < eq_unity_threshold_db:
                inactive_eq_params.add(f_name)
                inactive_eq_params.add(q_name)

    sq_sum = 0.0
    count = 0
    for pname, spec in specs.items():
        if pname in inactive_eq_params:
            continue
        ua = normalize_scalar(float(params_a.get(pname, defaults[pname])), spec)
        ub = normalize_scalar(float(params_b.get(pname, defaults[pname])), spec)
        d = ua - ub
        sq_sum += d * d
        count += 1
    if count == 0:
        return 0.0
    return math.sqrt(sq_sum / float(count))


def chain_distance(
    chain_a: Sequence[Mapping[str, Any]],
    chain_b: Sequence[Mapping[str, Any]],
) -> float:
    active_a = [item for item in chain_a if not item.get("bypassed", False) and item.get("effect_type") in EFFECT_TO_IDX]
    active_b = [item for item in chain_b if not item.get("bypassed", False) and item.get("effect_type") in EFFECT_TO_IDX]
    if not active_a and not active_b:
        return 0.0
    if not active_a or not active_b:
        return 1.0

    types_a = [item["effect_type"] for item in active_a]
    types_b = [item["effect_type"] for item in active_b]
    edit_dist = float(_levenshtein_distance(types_a, types_b)) / float(max(len(types_a), len(types_b)))

    by_type_a: Dict[str, List[Mapping[str, Any]]] = {}
    by_type_b: Dict[str, List[Mapping[str, Any]]] = {}
    for item in active_a:
        by_type_a.setdefault(item["effect_type"], []).append(item)
    for item in active_b:
        by_type_b.setdefault(item["effect_type"], []).append(item)

    param_dists: List[float] = []
    for eff in set(by_type_a.keys()) & set(by_type_b.keys()):
        list_a = by_type_a[eff]
        list_b = by_type_b[eff]
        for sa, sb in zip(list_a, list_b):
            param_dists.append(
                _slot_audible_param_distance(eff, sa.get("parameters", {}), sb.get("parameters", {}))
            )

    if param_dists:
        mean_param_dist = sum(param_dists) / float(len(param_dists))
    else:
        mean_param_dist = 1.0

    if edit_dist == 0.0:
        return max(0.0, min(1.0, mean_param_dist))
    return max(0.0, min(1.0, 0.55 * edit_dist + 0.45 * mean_param_dist))
