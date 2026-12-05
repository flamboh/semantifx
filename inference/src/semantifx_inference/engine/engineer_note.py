from typing import Any, Dict, List, Mapping, Optional, Sequence


def _describe_slot(slot: Mapping[str, Any]) -> Optional[str]:
    if slot.get("bypassed", False):
        return None
    eff = slot["effect_type"]
    p = slot.get("parameters", {})
    if eff == "filter":
        hpf = float(p.get("hpf_freq_hz", 20.0))
        lpf = float(p.get("lpf_freq_hz", 20000.0))
        parts: List[str] = []
        if hpf > 35.0:
            parts.append("HPF at %d Hz" % round(hpf))
        if lpf < 16000.0:
            parts.append("LPF at %d Hz" % round(lpf))
        if not parts:
            return None
        return "24 dB/oct filter (%s)" % ", ".join(parts)

    if eff == "eq":
        bands = [
            ("low shelf", float(p.get("low_shelf_gain_db", 0.0)), float(p.get("low_shelf_cutoff_freq", 120.0))),
            ("low-mids", float(p.get("band0_gain_db", 0.0)), float(p.get("band0_cutoff_freq", 300.0))),
            ("mids", float(p.get("band1_gain_db", 0.0)), float(p.get("band1_cutoff_freq", 1000.0))),
            ("presence", float(p.get("band2_gain_db", 0.0)), float(p.get("band2_cutoff_freq", 3000.0))),
            ("brilliance", float(p.get("band3_gain_db", 0.0)), float(p.get("band3_cutoff_freq", 7000.0))),
            ("high shelf", float(p.get("high_shelf_gain_db", 0.0)), float(p.get("high_shelf_cutoff_freq", 10000.0))),
        ]
        active = sorted([b for b in bands if abs(b[1]) >= 1.0], key=lambda x: abs(x[1]), reverse=True)[:3]
        if not active:
            return None
        desc = ", ".join("%+.1f dB %s (%d Hz)" % (g, label, round(f)) for label, g, f in active)
        return "EQ (%s)" % desc

    if eff == "saturation":
        drive = float(p.get("drive_db", 0.0))
        mix = float(p.get("mix", 0.0))
        if mix < 0.05 or (drive < 1.5 and float(p.get("grit", 0.0)) < 0.05 and float(p.get("hiss", 0.0)) < 0.05):
            return None
        topo = float(p.get("topology", 0.35))
        flavor = "tube" if topo < 0.33 else ("tape" if topo < 0.72 else "fuzz")
        extras: List[str] = ["%.1f dB %s drive" % (drive, flavor)]
        if float(p.get("hiss", 0.0)) >= 0.12:
            extras.append("analog hiss")
        if float(p.get("grit", 0.0)) >= 0.15:
            extras.append("grit")
        extras.append("%d%% mix" % round(mix * 100.0))
        return "Saturation (%s)" % ", ".join(extras)

    if eff == "compressor":
        mix = float(p.get("mix", 0.0))
        ratio = float(p.get("ratio", 1.0))
        if mix < 0.05 or ratio < 1.15:
            return None
        thr = float(p.get("threshold_db", -18.0))
        return "Compressor (%.1f:1 at %.0f dB, %d%% mix)" % (ratio, thr, round(mix * 100.0))

    if eff == "modulation":
        mix = float(p.get("mix", 0.0))
        depth = float(p.get("depth_cents", 0.0))
        if mix < 0.05 or depth < 1.0:
            return None
        base_ms = float(p.get("base_delay_ms", 10.0))
        drift = float(p.get("drift", 0.0))
        kind = "tape warble" if drift >= 0.6 else ("flange" if base_ms <= 4.0 else "stereo chorus")
        return "Modulation (%s, %.0f cents, %d%% mix)" % (kind, depth, round(mix * 100.0))

    if eff == "delay":
        mix = float(p.get("mix", 0.0))
        if mix < 0.04:
            return None
        t_ms = float(p.get("time_ms", 280.0))
        fb = float(p.get("feedback", 0.35))
        pp = float(p.get("ping_pong", 0.0))
        style = "ping-pong" if pp >= 0.55 else ("slapback" if t_ms <= 125.0 and fb <= 0.25 else "stereo")
        return "Delay (%d ms %s, %d%% feedback, %d%% mix)" % (round(t_ms), style, round(fb * 100.0), round(mix * 100.0))

    if eff == "reverb":
        mix = float(p.get("mix", 0.0))
        if mix < 0.04:
            return None
        decay = float(p.get("decay_s", 1.6))
        size = float(p.get("size", 0.55))
        damp = float(p.get("damping", 0.4))
        tone = "dark" if damp >= 0.65 else ("bright" if damp <= 0.25 else "balanced")
        space = "room" if size < 0.38 else ("hall" if size < 0.78 else "cavernous space")
        return "Reverb (%.1fs %s %s, %d%% mix)" % (decay, tone, space, round(mix * 100.0))

    if eff == "bitcrusher":
        mix = float(p.get("mix", 0.0))
        bits = float(p.get("bit_depth", 16.0))
        ds = float(p.get("downsample", 1.0))
        if mix < 0.04 or (bits > 15.2 and ds < 1.3):
            return None
        return "Bitcrusher (%.1f-bit, %.1fx crush, %d%% mix)" % (bits, ds, round(mix * 100.0))

    if eff == "tremolo":
        depth = float(p.get("depth", 0.0))
        if depth < 0.04:
            return None
        rate = float(p.get("rate_hz", 4.0))
        shape = float(p.get("shape", 0.35))
        phase = float(p.get("stereo_phase", 0.0))
        style = "auto-pan" if phase >= 135.0 else ("chopper" if shape >= 0.65 else "tremolo")
        return "Tremolo (%.1f Hz %s, %d%% depth)" % (rate, style, round(depth * 100.0))

    if eff == "resonator":
        mix = float(p.get("mix", 0.0))
        if mix < 0.04:
            return None
        root = float(p.get("root_hz", 220.0))
        char = float(p.get("character", 0.4))
        flavor = "string" if char < 0.33 else ("formant" if char < 0.68 else "bell")
        return "Resonator (%d Hz %s, %d%% mix)" % (round(root), flavor, round(mix * 100.0))

    if eff == "shifter":
        mix = float(p.get("mix", 0.0))
        shift = float(p.get("shift_hz", 0.0))
        fb = float(p.get("feedback", 0.0))
        if mix < 0.04 or (abs(shift) < 1.0 and fb < 0.05):
            return None
        return "Shifter (%+.0f Hz, %d%% feedback, %d%% mix)" % (shift, round(fb * 100.0), round(mix * 100.0))

    return None


def build_engineer_note(
    chain: Sequence[Mapping[str, Any]],
    mode: str = "shape",
    previous_chain: Optional[Sequence[Mapping[str, Any]]] = None,
    intent_hint: Optional[str] = None,
    ab_makeup_db: float = 0.0,
) -> str:
    descriptions = [d for s in chain if (d := _describe_slot(s)) is not None]
    if not descriptions:
        base = "Kept the signal clean and transparent with no active processing."
    elif mode == "refine" and previous_chain is not None:
        prev_types = [s["effect_type"] for s in previous_chain if not s.get("bypassed", False)]
        new_types = [s["effect_type"] for s in chain if not s.get("bypassed", False)]
        added = [e for e in new_types if e not in prev_types]
        removed = [e for e in prev_types if e not in new_types]
        prefix_bits: List[str] = []
        if added:
            prefix_bits.append("added %s" % ", ".join(added))
        if removed:
            prefix_bits.append("removed %s" % ", ".join(removed))
        if prefix_bits:
            base = "Refined chain (%s): %s." % ("; ".join(prefix_bits), " -> ".join(descriptions))
        else:
            base = "Refined parameters across %s." % " -> ".join(descriptions)
    else:
        base = "Signal chain: %s." % " -> ".join(descriptions)

    if intent_hint and intent_hint.strip():
        clean_hint = intent_hint.strip().rstrip(".")
        base = "%s. %s" % (clean_hint, base)

    if abs(ab_makeup_db) >= 0.5:
        base = "%s (A/B gain match %+.1f dB)" % (base, ab_makeup_db)
    return base
