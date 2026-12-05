import copy
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..dsp.chain import PARAM_SPECS, default_parameters, neutral_parameters
from ..ml.param_codec import EFFECT_ORDER, normalize_chain_params


_STRUCTURAL_CHANGE_PATTERNS = (
    r"\badd\s+(?:a\s+|an\s+|some\s+|the\s+)?(?:filter|eq|equalizer|saturation|distortion|overdrive|fuzz|drive|compressor|compression|comp|modulation|chorus|flanger|vibrato|warble|delay|echo|slapback|reverb|hall|room|plate|cathedral|bitcrusher|crush|bitcrush|tremolo|chop|stutter|resonator|bell|formant|shifter|freq(?:uency)?\s*shifter)\b",
    r"\binsert\s+(?:a\s+|an\s+|some\s+)?(?:filter|eq|saturation|distortion|compressor|modulation|chorus|delay|echo|reverb|bitcrusher|tremolo|resonator|shifter)\b",
    r"\b(?:remove|delete|drop|strip|kill|bypass|without)\s+(?:the\s+|all\s+)?(?:filter|eq|equalizer|saturation|distortion|overdrive|fuzz|drive|compressor|compression|comp|modulation|chorus|flanger|delay|echo|reverb|bitcrusher|crush|tremolo|resonator|shifter)\b",
    r"\bno\s+(?:filter|eq|equalizer|saturation|distortion|overdrive|fuzz|compressor|compression|modulation|chorus|flanger|delay|echo|reverb|bitcrusher|tremolo|resonator|shifter)\b",
    r"\b(?:swap|replace|reorder|move)\b",
)


def prompt_requests_structure_change(prompt: str) -> bool:
    p = prompt.lower().strip()
    return any(re.search(pat, p) is not None for pat in _STRUCTURAL_CHANGE_PATTERNS)


def project_params_onto_structure(
    template_chain: Sequence[Mapping[str, Any]],
    candidate_chain: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    template = normalize_chain_params(copy.deepcopy(list(template_chain)))
    cand_by_id = {c["instance_id"]: c for c in candidate_chain if "instance_id" in c}
    cand_by_type: Dict[str, List[Mapping[str, Any]]] = {}
    for c in candidate_chain:
        if not c.get("bypassed", False):
            cand_by_type.setdefault(c["effect_type"], []).append(c)
    type_cursor: Dict[str, int] = {}
    projected: List[Dict[str, Any]] = []
    for item in template:
        out_item = copy.deepcopy(item)
        if not out_item.get("bypassed", False):
            inst_id = out_item["instance_id"]
            eff = out_item["effect_type"]
            src = cand_by_id.get(inst_id)
            if src is None or src.get("effect_type") != eff:
                cands = cand_by_type.get(eff, [])
                idx = type_cursor.get(eff, 0)
                if idx < len(cands):
                    src = cands[idx]
                    type_cursor[eff] = idx + 1
                elif cands:
                    src = cands[-1]
            if src is not None:
                out_item["parameters"] = dict(src.get("parameters", out_item["parameters"]))
        projected.append(out_item)
    return normalize_chain_params(projected)


def _clamp_param(effect_type: str, pname: str, val: float) -> float:
    spec = PARAM_SPECS[effect_type][pname]
    return max(float(spec["min"]), min(float(spec["max"]), float(val)))


def _ensure_slot(
    chain: List[Dict[str, Any]],
    effect_type: str,
    allow_add: bool,
) -> Optional[Dict[str, Any]]:
    for item in chain:
        if item["effect_type"] == effect_type and not item.get("bypassed", False):
            return item
    if not allow_add:
        return None
    params = neutral_parameters(effect_type)
    if effect_type == "reverb":
        params = default_parameters("reverb")
        params["mix"] = 0.22
    elif effect_type == "delay":
        params = default_parameters("delay")
        params["mix"] = 0.22
    elif effect_type == "saturation":
        params = default_parameters("saturation")
        params["drive_db"] = 7.0
        params["mix"] = 0.45
    elif effect_type == "modulation":
        params = default_parameters("modulation")
        params["mix"] = 0.35
    elif effect_type == "compressor":
        params = default_parameters("compressor")
        params["mix"] = 0.80
    elif effect_type == "bitcrusher":
        params = default_parameters("bitcrusher")
        params["mix"] = 0.65
    elif effect_type == "tremolo":
        params = default_parameters("tremolo")
        params["depth"] = 0.60
    elif effect_type == "resonator":
        params = default_parameters("resonator")
        params["mix"] = 0.50
    elif effect_type == "shifter":
        params = default_parameters("shifter")
        params["mix"] = 0.50
    used = {item.get("instance_id") for item in chain}
    inst_id = "%s-1" % effect_type if ("%s-1" % effect_type) not in used else "%s-2" % effect_type
    slot = {
        "instance_id": inst_id,
        "effect_type": effect_type,
        "bypassed": False,
        "parameters": params,
    }
    order_rank = {eff: idx for idx, eff in enumerate(EFFECT_ORDER)}
    target_rank = order_rank.get(effect_type, len(order_rank))
    insert_at = len(chain)
    for idx, existing in enumerate(chain):
        if order_rank.get(existing["effect_type"], len(order_rank)) > target_rank:
            insert_at = idx
            break
    chain.insert(insert_at, slot)
    return slot


def _find_slot(chain: List[Dict[str, Any]], effect_type: str) -> Dict[str, Any] | None:
    for item in chain:
        if item["effect_type"] == effect_type and not item.get("bypassed", False):
            return item
    return None


def _scale_strength(prompt_lower: str) -> float:
    if any(k in prompt_lower for k in ("much ", "way ", "a lot ", "heavily", "dramatically", "significantly")):
        return 1.5
    if any(k in prompt_lower for k in ("slightly", "a bit", "a little", "subtle", "touch", "gently")):
        return 0.55
    return 1.0


def apply_refine_heuristics(
    current_chain: Sequence[Mapping[str, Any]],
    prompt: str,
    allow_structure_change: Optional[bool] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    chain = normalize_chain_params(copy.deepcopy(list(current_chain)))
    p = prompt.lower().strip()
    s = _scale_strength(p)
    allow_struct = prompt_requests_structure_change(p) if allow_structure_change is None else bool(allow_structure_change)
    applied: List[str] = []

    if any(k in p for k in ("warmer", "more warm", "add warmth", "cozier", "fatter")):
        eq = _ensure_slot(chain, "eq", allow_struct)
        if eq is not None:
            eq["parameters"]["low_shelf_gain_db"] = _clamp_param("eq", "low_shelf_gain_db", eq["parameters"]["low_shelf_gain_db"] + 2.5 * s)
            eq["parameters"]["high_shelf_gain_db"] = _clamp_param("eq", "high_shelf_gain_db", eq["parameters"]["high_shelf_gain_db"] - 2.0 * s)
        sat = _find_slot(chain, "saturation")
        if sat is not None:
            sat["parameters"]["drive_db"] = _clamp_param("saturation", "drive_db", sat["parameters"]["drive_db"] + 3.0 * s)
            sat["parameters"]["tone_hz"] = _clamp_param("saturation", "tone_hz", sat["parameters"]["tone_hz"] * (0.82 ** s))
        if eq is not None or sat is not None:
            applied.append("warmer tonal balance")

    if any(k in p for k in ("brighter", "more air", "more sparkle", "crisper", "more bright", "less dark", "less muffled")):
        eq = _ensure_slot(chain, "eq", allow_struct)
        if eq is not None:
            eq["parameters"]["high_shelf_gain_db"] = _clamp_param("eq", "high_shelf_gain_db", eq["parameters"]["high_shelf_gain_db"] + 3.2 * s)
            eq["parameters"]["band2_gain_db"] = _clamp_param("eq", "band2_gain_db", eq["parameters"]["band2_gain_db"] + 1.5 * s)
        flt = _find_slot(chain, "filter")
        if flt is not None and flt["parameters"]["lpf_freq_hz"] < 14000.0:
            flt["parameters"]["lpf_freq_hz"] = _clamp_param("filter", "lpf_freq_hz", flt["parameters"]["lpf_freq_hz"] * (1.6 ** s))
        rev = _find_slot(chain, "reverb")
        if rev is not None:
            rev["parameters"]["damping"] = _clamp_param("reverb", "damping", rev["parameters"]["damping"] - 0.18 * s)
        if eq is not None or flt is not None or rev is not None:
            applied.append("brighter top end")

    if any(k in p for k in ("darker", "more dark", "muffled", "less bright", "less harsh", "softer highs", "tame highs")):
        eq = _ensure_slot(chain, "eq", allow_struct)
        if eq is not None:
            eq["parameters"]["high_shelf_gain_db"] = _clamp_param("eq", "high_shelf_gain_db", eq["parameters"]["high_shelf_gain_db"] - 3.5 * s)
            eq["parameters"]["band2_gain_db"] = _clamp_param("eq", "band2_gain_db", eq["parameters"]["band2_gain_db"] - 2.0 * s)
        flt = _find_slot(chain, "filter")
        if flt is not None:
            flt["parameters"]["lpf_freq_hz"] = _clamp_param("filter", "lpf_freq_hz", flt["parameters"]["lpf_freq_hz"] * (0.65 ** s))
        rev = _find_slot(chain, "reverb")
        if rev is not None:
            rev["parameters"]["damping"] = _clamp_param("reverb", "damping", rev["parameters"]["damping"] + 0.20 * s)
        if eq is not None or flt is not None or rev is not None:
            applied.append("darker high-frequency rolloff")

    if any(k in p for k in ("less reverb", "drier", "dryer", "remove reverb", "no reverb", "shorter reverb", "smaller room", "tighter space")):
        rev = _find_slot(chain, "reverb")
        if rev is not None:
            if allow_struct and ("remove reverb" in p or "no reverb" in p):
                chain = [c for c in chain if c["effect_type"] != "reverb"]
            else:
                rev["parameters"]["mix"] = _clamp_param("reverb", "mix", rev["parameters"]["mix"] * (0.55 ** s))
                rev["parameters"]["decay_s"] = _clamp_param("reverb", "decay_s", rev["parameters"]["decay_s"] * (0.65 ** s))
            applied.append("reduced reverb")

    if any(k in p for k in ("more reverb", "add reverb", "wetter", "bigger room", "larger space", "longer reverb", "more space", "spacious")):
        rev = _ensure_slot(chain, "reverb", allow_struct)
        if rev is not None:
            rev["parameters"]["mix"] = _clamp_param("reverb", "mix", rev["parameters"]["mix"] + 0.18 * s)
            rev["parameters"]["decay_s"] = _clamp_param("reverb", "decay_s", rev["parameters"]["decay_s"] * (1.35 ** s))
            rev["parameters"]["size"] = _clamp_param("reverb", "size", rev["parameters"]["size"] + 0.14 * s)
            applied.append("expanded reverb space")

    if any(k in p for k in ("cleaner", "less drive", "less distortion", "less fuzz", "less grit", "no distortion", "remove distortion", "less saturation")):
        sat = _find_slot(chain, "saturation")
        if sat is not None:
            if allow_struct and ("no distortion" in p or "remove distortion" in p or "no saturation" in p):
                chain = [c for c in chain if c["effect_type"] != "saturation"]
            else:
                sat["parameters"]["drive_db"] = _clamp_param("saturation", "drive_db", sat["parameters"]["drive_db"] * (0.52 ** s))
                sat["parameters"]["grit"] = _clamp_param("saturation", "grit", sat["parameters"]["grit"] * (0.45 ** s))
                sat["parameters"]["mix"] = _clamp_param("saturation", "mix", sat["parameters"]["mix"] * (0.72 ** s))
            applied.append("cleaner drive stage")

    if any(k in p for k in ("more drive", "add drive", "add distortion", "add saturation", "more distortion", "crunchier", "grittier", "more fuzz", "heavier drive", "more saturation")):
        sat = _ensure_slot(chain, "saturation", allow_struct)
        if sat is not None:
            sat["parameters"]["drive_db"] = _clamp_param("saturation", "drive_db", sat["parameters"]["drive_db"] + 6.5 * s)
            sat["parameters"]["mix"] = _clamp_param("saturation", "mix", sat["parameters"]["mix"] + 0.16 * s)
            if "grittier" in p or "fuzz" in p:
                sat["parameters"]["grit"] = _clamp_param("saturation", "grit", sat["parameters"]["grit"] + 0.15 * s)
            applied.append("increased saturation drive")

    if any(k in p for k in ("less hiss", "no hiss", "less noise")):
        sat = _find_slot(chain, "saturation")
        if sat is not None:
            sat["parameters"]["hiss"] = _clamp_param("saturation", "hiss", sat["parameters"]["hiss"] * 0.25)
            applied.append("lowered analog hiss")

    if any(k in p for k in ("more bass", "more low end", "heavier bass", "thicker", "boomier")):
        eq = _ensure_slot(chain, "eq", allow_struct)
        if eq is not None:
            eq["parameters"]["low_shelf_gain_db"] = _clamp_param("eq", "low_shelf_gain_db", eq["parameters"]["low_shelf_gain_db"] + 3.5 * s)
            applied.append("boosted low end")

    if any(k in p for k in ("less bass", "less mud", "tighter low", "cleaner low", "thinner")):
        eq = _ensure_slot(chain, "eq", allow_struct)
        if eq is not None:
            eq["parameters"]["low_shelf_gain_db"] = _clamp_param("eq", "low_shelf_gain_db", eq["parameters"]["low_shelf_gain_db"] - 3.0 * s)
            eq["parameters"]["band0_gain_db"] = _clamp_param("eq", "band0_gain_db", eq["parameters"]["band0_gain_db"] - 2.5 * s)
            applied.append("tightened low end")

    if any(k in p for k in ("punchier", "more punch", "tighter", "snappier", "more glue", "add compression", "add compressor")):
        comp = _ensure_slot(chain, "compressor", allow_struct)
        if comp is not None:
            comp["parameters"]["threshold_db"] = _clamp_param("compressor", "threshold_db", comp["parameters"]["threshold_db"] - 4.0 * s)
            comp["parameters"]["ratio"] = _clamp_param("compressor", "ratio", comp["parameters"]["ratio"] * (1.3 ** s))
            comp["parameters"]["mix"] = _clamp_param("compressor", "mix", max(comp["parameters"]["mix"], 0.75))
            applied.append("tighter punch compression")

    if any(k in p for k in ("less compression", "more dynamic", "less squashed", "more open dynamics", "remove compressor", "no compression")):
        comp = _find_slot(chain, "compressor")
        if comp is not None:
            if allow_struct and ("remove compressor" in p or "no compression" in p):
                chain = [c for c in chain if c["effect_type"] != "compressor"]
            else:
                comp["parameters"]["threshold_db"] = _clamp_param("compressor", "threshold_db", comp["parameters"]["threshold_db"] + 5.0 * s)
                comp["parameters"]["ratio"] = _clamp_param("compressor", "ratio", comp["parameters"]["ratio"] * (0.65 ** s))
                comp["parameters"]["mix"] = _clamp_param("compressor", "mix", comp["parameters"]["mix"] * (0.72 ** s))
            applied.append("relaxed dynamics")

    if any(k in p for k in ("wider", "more stereo", "more chorus", "add chorus", "add modulation", "more shimmer", "more warble")):
        mod = _ensure_slot(chain, "modulation", allow_struct)
        if mod is not None:
            mod["parameters"]["stereo_phase"] = _clamp_param("modulation", "stereo_phase", max(mod["parameters"]["stereo_phase"], 0.80))
            mod["parameters"]["depth_cents"] = _clamp_param("modulation", "depth_cents", mod["parameters"]["depth_cents"] + 8.0 * s)
            mod["parameters"]["mix"] = _clamp_param("modulation", "mix", mod["parameters"]["mix"] + 0.16 * s)
        rev = _find_slot(chain, "reverb")
        if rev is not None:
            rev["parameters"]["width"] = _clamp_param("reverb", "width", rev["parameters"]["width"] + 0.15 * s)
        if mod is not None or rev is not None:
            applied.append("wider stereo modulation")

    if any(k in p for k in ("narrower", "more mono", "less chorus", "less warble", "less modulation", "no chorus", "remove chorus")):
        mod = _find_slot(chain, "modulation")
        if mod is not None:
            if allow_struct and ("no chorus" in p or "remove chorus" in p or "no modulation" in p):
                chain = [c for c in chain if c["effect_type"] != "modulation"]
            else:
                mod["parameters"]["mix"] = _clamp_param("modulation", "mix", mod["parameters"]["mix"] * (0.50 ** s))
                mod["parameters"]["depth_cents"] = _clamp_param("modulation", "depth_cents", mod["parameters"]["depth_cents"] * (0.55 ** s))
        rev = _find_slot(chain, "reverb")
        if rev is not None:
            rev["parameters"]["width"] = _clamp_param("reverb", "width", rev["parameters"]["width"] * (0.72 ** s))
        if mod is not None or rev is not None:
            applied.append("focused stereo width")

    if any(k in p for k in ("more echo", "more delay", "add delay", "add echo", "longer echo")):
        dly = _ensure_slot(chain, "delay", allow_struct)
        if dly is not None:
            dly["parameters"]["mix"] = _clamp_param("delay", "mix", dly["parameters"]["mix"] + 0.16 * s)
            dly["parameters"]["feedback"] = _clamp_param("delay", "feedback", dly["parameters"]["feedback"] + 0.12 * s)
            applied.append("increased echo level")

    if any(k in p for k in ("less echo", "less delay", "no delay", "no echo", "remove delay")):
        dly = _find_slot(chain, "delay")
        if dly is not None:
            if allow_struct and ("no delay" in p or "no echo" in p or "remove delay" in p):
                chain = [c for c in chain if c["effect_type"] != "delay"]
            else:
                dly["parameters"]["mix"] = _clamp_param("delay", "mix", dly["parameters"]["mix"] * (0.50 ** s))
                dly["parameters"]["feedback"] = _clamp_param("delay", "feedback", dly["parameters"]["feedback"] * (0.65 ** s))
            applied.append("reduced delay")

    if any(k in p for k in ("more crush", "more bitcrush", "add bitcrusher", "add crush", "more 8-bit", "crushed")):
        bc = _ensure_slot(chain, "bitcrusher", allow_struct)
        if bc is not None:
            bc["parameters"]["bit_depth"] = _clamp_param("bitcrusher", "bit_depth", bc["parameters"]["bit_depth"] - 2.0 * s)
            bc["parameters"]["downsample"] = _clamp_param("bitcrusher", "downsample", bc["parameters"]["downsample"] * (1.5 ** s))
            bc["parameters"]["mix"] = _clamp_param("bitcrusher", "mix", bc["parameters"]["mix"] + 0.15 * s)
            applied.append("deeper bitcrusher grit")

    if any(k in p for k in ("less crush", "less bitcrush", "remove bitcrusher", "no bitcrusher")):
        bc = _find_slot(chain, "bitcrusher")
        if bc is not None:
            if allow_struct and ("remove bitcrusher" in p or "no bitcrusher" in p):
                chain = [c for c in chain if c["effect_type"] != "bitcrusher"]
            else:
                bc["parameters"]["mix"] = _clamp_param("bitcrusher", "mix", bc["parameters"]["mix"] * (0.55 ** s))
                bc["parameters"]["bit_depth"] = _clamp_param("bitcrusher", "bit_depth", bc["parameters"]["bit_depth"] + 2.5 * s)
            applied.append("lighter bitcrush")

    if any(k in p for k in ("more tremolo", "add tremolo", "more chop", "more stutter", "faster tremolo")):
        tr = _ensure_slot(chain, "tremolo", allow_struct)
        if tr is not None:
            tr["parameters"]["depth"] = _clamp_param("tremolo", "depth", tr["parameters"]["depth"] + 0.18 * s)
            if "faster" in p or "chop" in p:
                tr["parameters"]["rate_hz"] = _clamp_param("tremolo", "rate_hz", tr["parameters"]["rate_hz"] * (1.35 ** s))
            applied.append("stronger tremolo modulation")

    if any(k in p for k in ("less tremolo", "less chop", "less stutter", "remove tremolo", "no tremolo")):
        tr = _find_slot(chain, "tremolo")
        if tr is not None:
            if allow_struct and ("remove tremolo" in p or "no tremolo" in p):
                chain = [c for c in chain if c["effect_type"] != "tremolo"]
            else:
                tr["parameters"]["depth"] = _clamp_param("tremolo", "depth", tr["parameters"]["depth"] * (0.55 ** s))
            applied.append("gentler tremolo")

    if any(k in p for k in ("more resonator", "add resonator", "more metallic", "more bell", "more resonant")):
        rs = _ensure_slot(chain, "resonator", allow_struct)
        if rs is not None:
            rs["parameters"]["mix"] = _clamp_param("resonator", "mix", rs["parameters"]["mix"] + 0.16 * s)
            rs["parameters"]["decay"] = _clamp_param("resonator", "decay", rs["parameters"]["decay"] + 0.10 * s)
            applied.append("stronger modal resonance")

    if any(k in p for k in ("less resonator", "less metallic", "remove resonator", "no resonator")):
        rs = _find_slot(chain, "resonator")
        if rs is not None:
            if allow_struct and ("remove resonator" in p or "no resonator" in p):
                chain = [c for c in chain if c["effect_type"] != "resonator"]
            else:
                rs["parameters"]["mix"] = _clamp_param("resonator", "mix", rs["parameters"]["mix"] * (0.55 ** s))
            applied.append("reduced resonance")

    if any(k in p for k in ("more shifter", "add shifter", "more alien", "shift higher", "shift lower")):
        sh = _ensure_slot(chain, "shifter", allow_struct)
        if sh is not None:
            sh["parameters"]["mix"] = _clamp_param("shifter", "mix", sh["parameters"]["mix"] + 0.16 * s)
            if "lower" in p:
                sh["parameters"]["shift_hz"] = _clamp_param("shifter", "shift_hz", sh["parameters"]["shift_hz"] - 55.0 * s)
            elif "higher" in p:
                sh["parameters"]["shift_hz"] = _clamp_param("shifter", "shift_hz", sh["parameters"]["shift_hz"] + 55.0 * s)
            applied.append("shifted frequency character")

    if any(k in p for k in ("less shifter", "remove shifter", "no shifter")):
        sh = _find_slot(chain, "shifter")
        if sh is not None:
            if allow_struct and ("remove shifter" in p or "no shifter" in p):
                chain = [c for c in chain if c["effect_type"] != "shifter"]
            else:
                sh["parameters"]["mix"] = _clamp_param("shifter", "mix", sh["parameters"]["mix"] * (0.55 ** s))
            applied.append("reduced frequency shift")

    return normalize_chain_params(chain), applied
