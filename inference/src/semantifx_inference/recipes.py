from typing import Any, Dict, List, Mapping

from .dsp.chain import default_parameters, validate_chain


def _slot(effect_type: str, overrides: Mapping[str, float], instance_num: int = 1) -> Dict[str, Any]:
    params = default_parameters(effect_type)
    for key, value in overrides.items():
        if key not in params:
            raise ValueError("Unknown parameter %r for effect %r" % (key, effect_type))
        params[key] = float(value)
    return {
        "instance_id": "%s-%d" % (effect_type, instance_num),
        "effect_type": effect_type,
        "parameters": params,
    }


REFERENCE_RECIPES: Dict[str, List[Dict[str, Any]]] = {
    "telephone": [
        _slot(
            "saturation",
            {
                "drive_db": 14.0,
                "topology": 0.55,
                "asymmetry": 0.12,
                "tone_hz": 3800.0,
                "grit": 0.18,
                "hiss": 0.12,
                "mix": 0.65,
            },
        ),
        _slot("filter", {"hpf_freq_hz": 480.0, "hpf_q": 1.15, "lpf_freq_hz": 2800.0, "lpf_q": 1.25}),
        _slot("eq", {"band1_cutoff_freq": 1350.0, "band1_gain_db": 4.5, "band1_q_factor": 1.6}),
        _slot(
            "compressor",
            {
                "threshold_db": -26.0,
                "ratio": 6.0,
                "attack_ms": 8.0,
                "release_ms": 90.0,
                "knee_db": 4.0,
                "makeup_db": 3.0,
                "mix": 1.0,
            },
        ),
    ],
    "worn_cassette": [
        _slot("filter", {"hpf_freq_hz": 85.0, "hpf_q": 0.7071, "lpf_freq_hz": 7200.0, "lpf_q": 0.85}),
        _slot(
            "saturation",
            {
                "drive_db": 11.0,
                "topology": 0.48,
                "asymmetry": 0.06,
                "tone_hz": 6800.0,
                "grit": 0.06,
                "hiss": 0.38,
                "mix": 0.78,
            },
        ),
        _slot(
            "modulation",
            {
                "base_delay_ms": 7.5,
                "rate_hz": 1.35,
                "depth_cents": 20.0,
                "drift": 0.85,
                "stereo_phase": 0.22,
                "mix": 0.88,
            },
        ),
        _slot(
            "compressor",
            {
                "threshold_db": -20.0,
                "ratio": 2.8,
                "attack_ms": 18.0,
                "release_ms": 160.0,
                "knee_db": 8.0,
                "makeup_db": 1.5,
                "mix": 0.85,
            },
        ),
    ],
    "cathedral": [
        _slot(
            "eq",
            {
                "band0_cutoff_freq": 280.0,
                "band0_gain_db": -2.5,
                "band0_q_factor": 1.0,
                "high_shelf_cutoff_freq": 9000.0,
                "high_shelf_gain_db": 2.0,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 48.0,
                "size": 0.96,
                "decay_s": 4.2,
                "damping": 0.32,
                "width": 0.96,
                "mix": 0.58,
            },
        ),
    ],
    "small_jazz_club": [
        _slot(
            "eq",
            {
                "low_shelf_cutoff_freq": 140.0,
                "low_shelf_gain_db": 2.0,
                "band2_cutoff_freq": 4500.0,
                "band2_gain_db": -1.5,
                "band2_q_factor": 0.9,
            },
        ),
        _slot(
            "saturation",
            {
                "drive_db": 6.5,
                "topology": 0.15,
                "asymmetry": 0.08,
                "tone_hz": 12500.0,
                "grit": 0.0,
                "hiss": 0.04,
                "mix": 0.45,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 11.0,
                "size": 0.32,
                "decay_s": 0.68,
                "damping": 0.58,
                "width": 0.72,
                "mix": 0.30,
            },
        ),
    ],
    "crunchy_overdrive": [
        _slot("filter", {"hpf_freq_hz": 90.0, "hpf_q": 0.75, "lpf_freq_hz": 6200.0, "lpf_q": 0.85}),
        _slot(
            "eq",
            {
                "low_shelf_cutoff_freq": 110.0,
                "low_shelf_gain_db": -2.0,
                "band1_cutoff_freq": 1600.0,
                "band1_gain_db": 4.5,
                "band1_q_factor": 1.2,
                "band2_cutoff_freq": 3200.0,
                "band2_gain_db": 2.5,
                "band2_q_factor": 1.4,
            },
        ),
        _slot(
            "saturation",
            {
                "drive_db": 22.0,
                "topology": 0.28,
                "asymmetry": 0.18,
                "tone_hz": 5200.0,
                "grit": 0.08,
                "hiss": 0.05,
                "mix": 0.92,
            },
        ),
        _slot(
            "compressor",
            {
                "threshold_db": -22.0,
                "ratio": 3.5,
                "attack_ms": 12.0,
                "release_ms": 110.0,
                "knee_db": 6.0,
                "makeup_db": 1.0,
                "mix": 0.75,
            },
        ),
    ],
    "fuzzy_garage": [
        _slot("filter", {"hpf_freq_hz": 110.0, "hpf_q": 0.8, "lpf_freq_hz": 5200.0, "lpf_q": 1.1}),
        _slot(
            "saturation",
            {
                "drive_db": 33.0,
                "topology": 0.95,
                "asymmetry": -0.26,
                "tone_hz": 3800.0,
                "grit": 0.32,
                "hiss": 0.10,
                "mix": 0.96,
            },
        ),
        _slot(
            "eq",
            {
                "band0_cutoff_freq": 420.0,
                "band0_gain_db": -3.0,
                "band0_q_factor": 1.2,
                "band2_cutoff_freq": 2400.0,
                "band2_gain_db": 4.0,
                "band2_q_factor": 1.3,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 8.0,
                "size": 0.28,
                "decay_s": 0.55,
                "damping": 0.45,
                "width": 0.60,
                "mix": 0.20,
            },
        ),
    ],
    "bright_airy": [
        _slot("filter", {"hpf_freq_hz": 55.0, "hpf_q": 0.7071, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}),
        _slot(
            "eq",
            {
                "band0_cutoff_freq": 260.0,
                "band0_gain_db": -2.0,
                "band0_q_factor": 1.0,
                "band2_cutoff_freq": 3600.0,
                "band2_gain_db": 2.5,
                "band2_q_factor": 0.9,
                "band3_cutoff_freq": 8000.0,
                "band3_gain_db": 4.5,
                "band3_q_factor": 0.8,
                "high_shelf_cutoff_freq": 9500.0,
                "high_shelf_gain_db": 6.0,
            },
        ),
        _slot(
            "compressor",
            {
                "threshold_db": -16.0,
                "ratio": 2.2,
                "attack_ms": 22.0,
                "release_ms": 140.0,
                "knee_db": 8.0,
                "makeup_db": 1.0,
                "mix": 0.70,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 22.0,
                "size": 0.48,
                "decay_s": 1.25,
                "damping": 0.12,
                "width": 0.90,
                "mix": 0.20,
            },
        ),
    ],
    "warm_analog": [
        _slot(
            "eq",
            {
                "low_shelf_cutoff_freq": 130.0,
                "low_shelf_gain_db": 3.5,
                "band0_cutoff_freq": 280.0,
                "band0_gain_db": 2.0,
                "band0_q_factor": 0.8,
                "band2_cutoff_freq": 4800.0,
                "band2_gain_db": -2.5,
                "band2_q_factor": 0.9,
                "high_shelf_cutoff_freq": 8500.0,
                "high_shelf_gain_db": -4.0,
            },
        ),
        _slot(
            "saturation",
            {
                "drive_db": 10.5,
                "topology": 0.22,
                "asymmetry": 0.10,
                "tone_hz": 8200.0,
                "grit": 0.0,
                "hiss": 0.05,
                "mix": 0.68,
            },
        ),
        _slot(
            "compressor",
            {
                "threshold_db": -20.0,
                "ratio": 2.5,
                "attack_ms": 28.0,
                "release_ms": 220.0,
                "knee_db": 9.0,
                "makeup_db": 1.5,
                "mix": 0.80,
            },
        ),
    ],
    "underwater": [
        _slot("filter", {"hpf_freq_hz": 30.0, "hpf_q": 0.7071, "lpf_freq_hz": 480.0, "lpf_q": 1.35}),
        _slot(
            "modulation",
            {
                "base_delay_ms": 11.0,
                "rate_hz": 0.42,
                "depth_cents": 24.0,
                "drift": 0.65,
                "stereo_phase": 0.72,
                "mix": 0.62,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 14.0,
                "size": 0.62,
                "decay_s": 2.3,
                "damping": 0.92,
                "width": 0.80,
                "mix": 0.48,
            },
        ),
    ],
    "punchy_drums": [
        _slot(
            "eq",
            {
                "low_shelf_cutoff_freq": 95.0,
                "low_shelf_gain_db": 3.5,
                "band0_cutoff_freq": 380.0,
                "band0_gain_db": -3.0,
                "band0_q_factor": 1.4,
                "band2_cutoff_freq": 3500.0,
                "band2_gain_db": 3.5,
                "band2_q_factor": 1.1,
                "high_shelf_cutoff_freq": 10000.0,
                "high_shelf_gain_db": 2.0,
            },
        ),
        _slot(
            "compressor",
            {
                "threshold_db": -24.0,
                "ratio": 5.5,
                "attack_ms": 26.0,
                "release_ms": 75.0,
                "knee_db": 4.0,
                "makeup_db": 3.5,
                "mix": 0.85,
            },
        ),
        _slot(
            "saturation",
            {
                "drive_db": 7.5,
                "topology": 0.45,
                "asymmetry": 0.05,
                "tone_hz": 14000.0,
                "grit": 0.0,
                "hiss": 0.0,
                "mix": 0.40,
            },
        ),
    ],
    "dreamy_shoegaze": [
        _slot(
            "saturation",
            {
                "drive_db": 16.0,
                "topology": 0.62,
                "asymmetry": 0.08,
                "tone_hz": 6800.0,
                "grit": 0.05,
                "hiss": 0.06,
                "mix": 0.62,
            },
        ),
        _slot(
            "modulation",
            {
                "base_delay_ms": 13.0,
                "rate_hz": 0.55,
                "depth_cents": 28.0,
                "drift": 0.45,
                "stereo_phase": 0.85,
                "mix": 0.60,
            },
        ),
        _slot(
            "delay",
            {
                "time_ms": 360.0,
                "feedback": 0.48,
                "ping_pong": 0.75,
                "damping_hz": 3200.0,
                "highpass_hz": 260.0,
                "mix": 0.32,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 32.0,
                "size": 0.90,
                "decay_s": 3.8,
                "damping": 0.45,
                "width": 0.98,
                "mix": 0.62,
            },
        ),
    ],
    "dub_tape_echo": [
        _slot(
            "delay",
            {
                "time_ms": 330.0,
                "feedback": 0.68,
                "ping_pong": 0.72,
                "damping_hz": 2200.0,
                "highpass_hz": 340.0,
                "mix": 0.48,
            },
        ),
        _slot(
            "saturation",
            {
                "drive_db": 12.0,
                "topology": 0.50,
                "asymmetry": 0.05,
                "tone_hz": 7600.0,
                "grit": 0.04,
                "hiss": 0.14,
                "mix": 0.55,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 20.0,
                "size": 0.42,
                "decay_s": 1.45,
                "damping": 0.52,
                "width": 0.78,
                "mix": 0.28,
            },
        ),
    ],
    "slapback": [
        _slot(
            "delay",
            {
                "time_ms": 95.0,
                "feedback": 0.12,
                "ping_pong": 0.15,
                "damping_hz": 4800.0,
                "highpass_hz": 240.0,
                "mix": 0.42,
            },
        ),
        _slot(
            "saturation",
            {
                "drive_db": 8.0,
                "topology": 0.25,
                "asymmetry": 0.08,
                "tone_hz": 11000.0,
                "grit": 0.0,
                "hiss": 0.03,
                "mix": 0.45,
            },
        ),
    ],
    "am_radio_megaphone": [
        _slot(
            "saturation",
            {
                "drive_db": 24.0,
                "topology": 0.82,
                "asymmetry": 0.24,
                "tone_hz": 3600.0,
                "grit": 0.28,
                "hiss": 0.18,
                "mix": 0.88,
            },
        ),
        _slot("filter", {"hpf_freq_hz": 680.0, "hpf_q": 1.8, "lpf_freq_hz": 2400.0, "lpf_q": 1.9}),
        _slot("eq", {"band1_cutoff_freq": 1500.0, "band1_gain_db": 6.5, "band1_q_factor": 1.8}),
        _slot(
            "compressor",
            {
                "threshold_db": -30.0,
                "ratio": 10.0,
                "attack_ms": 4.0,
                "release_ms": 70.0,
                "knee_db": 2.5,
                "makeup_db": 4.5,
                "mix": 1.0,
            },
        ),
    ],
    "dark_ambient": [
        _slot("filter", {"hpf_freq_hz": 40.0, "hpf_q": 0.7071, "lpf_freq_hz": 2600.0, "lpf_q": 0.85}),
        _slot(
            "modulation",
            {
                "base_delay_ms": 14.0,
                "rate_hz": 0.24,
                "depth_cents": 22.0,
                "drift": 0.75,
                "stereo_phase": 0.90,
                "mix": 0.50,
            },
        ),
        _slot(
            "delay",
            {
                "time_ms": 520.0,
                "feedback": 0.56,
                "ping_pong": 0.82,
                "damping_hz": 1600.0,
                "highpass_hz": 180.0,
                "mix": 0.38,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 55.0,
                "size": 0.98,
                "decay_s": 4.4,
                "damping": 0.86,
                "width": 0.95,
                "mix": 0.68,
            },
        ),
    ],
    "studio_vocal_polish": [
        _slot("filter", {"hpf_freq_hz": 85.0, "hpf_q": 0.7071, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}),
        _slot(
            "eq",
            {
                "band0_cutoff_freq": 250.0,
                "band0_gain_db": -2.2,
                "band0_q_factor": 1.2,
                "band2_cutoff_freq": 3200.0,
                "band2_gain_db": 2.4,
                "band2_q_factor": 1.1,
                "high_shelf_cutoff_freq": 10500.0,
                "high_shelf_gain_db": 3.2,
                "high_shelf_q_factor": 0.7071,
            },
        ),
        _slot(
            "compressor",
            {
                "threshold_db": -21.0,
                "ratio": 3.2,
                "attack_ms": 10.0,
                "release_ms": 95.0,
                "knee_db": 6.0,
                "makeup_db": 2.0,
                "mix": 0.92,
            },
        ),
        _slot(
            "saturation",
            {
                "drive_db": 5.5,
                "topology": 0.18,
                "asymmetry": 0.04,
                "tone_hz": 15500.0,
                "grit": 0.0,
                "hiss": 0.0,
                "mix": 0.32,
            },
        ),
        _slot(
            "reverb",
            {
                "predelay_ms": 32.0,
                "size": 0.50,
                "decay_s": 1.35,
                "damping": 0.38,
                "width": 0.88,
                "mix": 0.22,
            },
        ),
    ],
}


def get_recipe(name: str) -> List[Dict[str, Any]]:
    if name not in REFERENCE_RECIPES:
        raise KeyError("Unknown recipe: %r" % name)
    chain = [
        {
            "instance_id": item["instance_id"],
            "effect_type": item["effect_type"],
            "parameters": dict(item["parameters"]),
        }
        for item in REFERENCE_RECIPES[name]
    ]
    validate_chain(chain)
    return chain


def list_recipes() -> List[str]:
    return list(REFERENCE_RECIPES.keys())
