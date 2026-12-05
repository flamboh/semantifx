import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..dsp.chain import (
    PARAM_SPECS,
    apply_amount_morph,
    default_parameters,
    neutral_parameters,
    validate_chain,
)
from ..recipes import REFERENCE_RECIPES, _slot
from .param_codec import normalize_chain_params

CONCEPT_FAMILIES: Dict[str, str] = {
    "clean_transparent": "clean",
    "telephone": "lofi_band",
    "am_radio": "lofi_band",
    "am_radio_megaphone": "lofi_band",
    "megaphone": "lofi_band",
    "walkie_talkie": "lofi_band",
    "shortwave_radio": "lofi_band",
    "broken_speaker": "lofi_band",
    "worn_cassette": "lofi_tape",
    "vintage_vinyl": "lofi_tape",
    "lo_fi_dusty": "lofi_tape",
    "lo_fi_bedroom": "lofi_tape",
    "warm_analog": "drive_warm",
    "tube_warmth": "drive_warm",
    "tape_saturation": "drive_warm",
    "soft_clip_glue": "drive_warm",
    "crunchy_overdrive": "drive_heavy",
    "fuzzy_garage": "drive_heavy",
    "metal_distortion": "drive_heavy",
    "gritty_industrial": "drive_heavy",
    "bright_airy": "tone_bright",
    "crisp_modern": "tone_bright",
    "sparkling_top": "tone_bright",
    "presence_boost": "tone_bright",
    "de_mud_clear": "tone_bright",
    "dark_muffled": "tone_dark",
    "underwater": "tone_dark",
    "through_a_wall": "tone_dark",
    "distant_memory": "tone_dark",
    "boomy_bass": "tone_shape",
    "warm_sub_boom": "tone_shape",
    "sub_tight_clean": "tone_shape",
    "thin_tinny": "tone_shape",
    "hollow_scooped": "tone_shape",
    "nasal_honky": "tone_shape",
    "radio_broadcast": "dynamics",
    "punchy_drums": "dynamics",
    "punchy_tight": "dynamics",
    "heavy_squashed": "dynamics",
    "parallel_glue": "dynamics",
    "mastering_polish": "dynamics",
    "studio_vocal_polish": "dynamics",
    "lush_80s_chorus": "modulation",
    "subtle_vibrato": "modulation",
    "jet_flange": "modulation",
    "stereo_widener": "modulation",
    "psychedelic_swirl": "modulation",
    "vocal_doubler": "modulation",
    "slapback": "delay",
    "slapback_echo": "delay",
    "dub_tape_echo": "delay",
    "ping_pong_space": "delay",
    "rhythmic_delay": "delay",
    "small_room": "reverb_small",
    "small_jazz_club": "reverb_small",
    "warm_jazz_club": "reverb_small",
    "tiled_bathroom": "reverb_small",
    "concrete_hallway": "reverb_small",
    "acoustic_intimacy": "reverb_small",
    "bright_plate": "reverb_large",
    "vintage_spring": "reverb_large",
    "concert_hall": "reverb_large",
    "cathedral": "reverb_large",
    "huge_cathedral": "reverb_large",
    "stadium_arena": "reverb_large",
    "dark_ambient": "ambient",
    "dark_ambient_wash": "ambient",
    "dreamy_shoegaze": "ambient",
    "ethereal_shimmer": "ambient",
    "ambient_swell": "ambient",
    "cinematic_trailer": "ambient",
    "arcade_8bit": "bitcrusher",
    "lofi_dac_12bit": "bitcrusher",
    "crushed_sampler": "bitcrusher",
    "aliased_chiptune": "bitcrusher",
    "jittery_glitch_crush": "bitcrusher",
    "warm_mpc_crunch": "bitcrusher",
    "vintage_amp_tremolo": "tremolo",
    "rhythmic_stutter_chop": "tremolo",
    "helicopter_chop": "tremolo",
    "auto_pan_swirl": "tremolo",
    "trance_gate_pulse": "tremolo",
    "skewed_lopsided_trem": "tremolo",
    "metallic_bell_resonator": "resonator",
    "hollow_pipe_resonator": "resonator",
    "vocal_formant_filter": "resonator",
    "sympathetic_string_drone": "resonator",
    "tubular_chime_ring": "resonator",
    "resonant_glass_body": "resonator",
    "alien_sci_fi_shifter": "shifter",
    "bode_shimmer_shift": "shifter",
    "barber_pole_spiral": "shifter",
    "metallic_ring_detune": "shifter",
    "sub_octave_darken_shift": "shifter",
    "ethereal_upward_drift": "shifter",
    "reverb_into_fuzz": "creative_weird",
    "crushed_bell_alien": "creative_weird",
    "stutter_dub_cavern": "creative_weird",
    "haunted_melting_tape": "creative_weird",
    "dual_resonator_chord": "creative_weird",
    "dual_delay_polyrhythm": "creative_weird",
    "reverb_into_bitcrusher": "creative_weird",
    "shifter_into_resonator_cavern": "creative_weird",
    "chopped_fuzz_radio": "creative_weird",
    "dual_shifter_vortex": "creative_weird",
}

CREATIVE_FAMILIES: Tuple[str, ...] = (
    "bitcrusher",
    "tremolo",
    "resonator",
    "shifter",
    "creative_weird",
)


def _extra_concepts() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "clean_transparent": [],
        "am_radio": [
            _slot("saturation", {"drive_db": 15.0, "topology": 0.60, "asymmetry": 0.14, "tone_hz": 3400.0, "grit": 0.16, "hiss": 0.24, "mix": 0.72}),
            _slot("filter", {"hpf_freq_hz": 420.0, "hpf_q": 1.3, "lpf_freq_hz": 3200.0, "lpf_q": 1.4}),
            _slot("eq", {"band1_cutoff_freq": 1450.0, "band1_gain_db": 5.0, "band1_q_factor": 1.5}),
            _slot("compressor", {"threshold_db": -25.0, "ratio": 7.0, "attack_ms": 6.0, "release_ms": 80.0, "knee_db": 3.0, "makeup_db": 3.5, "mix": 1.0}),
        ],
        "megaphone": [
            _slot("saturation", {"drive_db": 26.0, "topology": 0.88, "asymmetry": 0.26, "tone_hz": 3800.0, "grit": 0.30, "hiss": 0.12, "mix": 0.92}),
            _slot("filter", {"hpf_freq_hz": 760.0, "hpf_q": 1.9, "lpf_freq_hz": 2500.0, "lpf_q": 2.0}),
            _slot("eq", {"band1_cutoff_freq": 1650.0, "band1_gain_db": 7.5, "band1_q_factor": 2.0}),
            _slot("compressor", {"threshold_db": -32.0, "ratio": 12.0, "attack_ms": 3.5, "release_ms": 65.0, "knee_db": 2.0, "makeup_db": 5.0, "mix": 1.0}),
        ],
        "walkie_talkie": [
            _slot("saturation", {"drive_db": 20.0, "topology": 0.76, "asymmetry": 0.18, "tone_hz": 3000.0, "grit": 0.42, "hiss": 0.34, "mix": 0.85}),
            _slot("filter", {"hpf_freq_hz": 620.0, "hpf_q": 1.5, "lpf_freq_hz": 2300.0, "lpf_q": 1.7}),
            _slot("compressor", {"threshold_db": -30.0, "ratio": 14.0, "attack_ms": 3.0, "release_ms": 60.0, "knee_db": 2.0, "makeup_db": 4.0, "mix": 1.0}),
        ],
        "shortwave_radio": [
            _slot("saturation", {"drive_db": 16.0, "topology": 0.65, "asymmetry": 0.15, "tone_hz": 2800.0, "grit": 0.25, "hiss": 0.48, "mix": 0.78}),
            _slot("filter", {"hpf_freq_hz": 520.0, "hpf_q": 1.6, "lpf_freq_hz": 2600.0, "lpf_q": 1.8}),
            _slot("modulation", {"base_delay_ms": 6.0, "rate_hz": 0.65, "depth_cents": 15.0, "drift": 0.90, "stereo_phase": 0.15, "mix": 0.55}),
        ],
        "broken_speaker": [
            _slot("saturation", {"drive_db": 31.0, "topology": 0.96, "asymmetry": -0.34, "tone_hz": 3200.0, "grit": 0.55, "hiss": 0.22, "mix": 0.94}),
            _slot("filter", {"hpf_freq_hz": 260.0, "hpf_q": 1.4, "lpf_freq_hz": 3400.0, "lpf_q": 1.5}),
            _slot("eq", {"band0_cutoff_freq": 450.0, "band0_gain_db": -5.0, "band0_q_factor": 1.3, "band1_cutoff_freq": 1700.0, "band1_gain_db": 6.0, "band1_q_factor": 2.2}),
        ],
        "vintage_vinyl": [
            _slot("filter", {"hpf_freq_hz": 65.0, "hpf_q": 0.75, "lpf_freq_hz": 9500.0, "lpf_q": 0.8}),
            _slot("eq", {"low_shelf_cutoff_freq": 130.0, "low_shelf_gain_db": 2.5, "band2_cutoff_freq": 4200.0, "band2_gain_db": -2.5, "high_shelf_cutoff_freq": 8500.0, "high_shelf_gain_db": -4.5}),
            _slot("saturation", {"drive_db": 9.0, "topology": 0.36, "asymmetry": 0.08, "tone_hz": 8500.0, "grit": 0.10, "hiss": 0.44, "mix": 0.68}),
            _slot("modulation", {"base_delay_ms": 5.5, "rate_hz": 0.55, "depth_cents": 9.0, "drift": 0.78, "stereo_phase": 0.18, "mix": 0.55}),
        ],
        "lo_fi_dusty": [
            _slot("filter", {"hpf_freq_hz": 120.0, "hpf_q": 0.85, "lpf_freq_hz": 4800.0, "lpf_q": 1.0}),
            _slot("saturation", {"drive_db": 13.0, "topology": 0.55, "asymmetry": 0.09, "tone_hz": 4400.0, "grit": 0.24, "hiss": 0.46, "mix": 0.80}),
            _slot("modulation", {"base_delay_ms": 8.0, "rate_hz": 1.1, "depth_cents": 18.0, "drift": 0.88, "stereo_phase": 0.30, "mix": 0.72}),
            _slot("compressor", {"threshold_db": -22.0, "ratio": 3.5, "attack_ms": 14.0, "release_ms": 140.0, "knee_db": 7.0, "makeup_db": 2.0, "mix": 0.88}),
        ],
        "lo_fi_bedroom": [
            _slot("filter", {"hpf_freq_hz": 110.0, "hpf_q": 0.8, "lpf_freq_hz": 6200.0, "lpf_q": 0.9}),
            _slot("saturation", {"drive_db": 10.0, "topology": 0.45, "asymmetry": 0.06, "tone_hz": 6400.0, "grit": 0.10, "hiss": 0.30, "mix": 0.65}),
            _slot("modulation", {"base_delay_ms": 9.0, "rate_hz": 0.85, "depth_cents": 14.0, "drift": 0.72, "stereo_phase": 0.45, "mix": 0.52}),
            _slot("reverb", {"predelay_ms": 10.0, "size": 0.30, "decay_s": 0.75, "damping": 0.65, "width": 0.65, "mix": 0.26}),
        ],
        "tube_warmth": [
            _slot("saturation", {"drive_db": 11.5, "topology": 0.08, "asymmetry": 0.16, "tone_hz": 10500.0, "grit": 0.0, "hiss": 0.03, "mix": 0.72}),
            _slot("eq", {"low_shelf_cutoff_freq": 140.0, "low_shelf_gain_db": 3.0, "band0_cutoff_freq": 320.0, "band0_gain_db": 1.8, "band0_q_factor": 0.8, "high_shelf_cutoff_freq": 9500.0, "high_shelf_gain_db": -2.5}),
        ],
        "tape_saturation": [
            _slot("saturation", {"drive_db": 13.0, "topology": 0.50, "asymmetry": 0.04, "tone_hz": 9000.0, "grit": 0.02, "hiss": 0.14, "mix": 0.80}),
            _slot("compressor", {"threshold_db": -19.0, "ratio": 2.4, "attack_ms": 20.0, "release_ms": 160.0, "knee_db": 9.0, "makeup_db": 1.2, "mix": 0.75}),
        ],
        "soft_clip_glue": [
            _slot("saturation", {"drive_db": 8.5, "topology": 0.42, "asymmetry": 0.02, "tone_hz": 15000.0, "grit": 0.0, "hiss": 0.0, "mix": 0.55}),
            _slot("compressor", {"threshold_db": -18.0, "ratio": 3.0, "attack_ms": 18.0, "release_ms": 110.0, "knee_db": 8.0, "makeup_db": 1.5, "mix": 0.70}),
        ],
        "metal_distortion": [
            _slot("filter", {"hpf_freq_hz": 105.0, "hpf_q": 0.85, "lpf_freq_hz": 6800.0, "lpf_q": 1.0}),
            _slot("eq", {"low_shelf_cutoff_freq": 100.0, "low_shelf_gain_db": 2.5, "band0_cutoff_freq": 520.0, "band0_gain_db": -5.5, "band0_q_factor": 1.4, "band2_cutoff_freq": 3400.0, "band2_gain_db": 4.5, "band2_q_factor": 1.2}),
            _slot("saturation", {"drive_db": 35.0, "topology": 0.92, "asymmetry": 0.22, "tone_hz": 5800.0, "grit": 0.14, "hiss": 0.04, "mix": 1.0}),
            _slot("compressor", {"threshold_db": -26.0, "ratio": 6.5, "attack_ms": 5.0, "release_ms": 70.0, "knee_db": 3.0, "makeup_db": 2.0, "mix": 0.90}),
        ],
        "gritty_industrial": [
            _slot("saturation", {"drive_db": 30.0, "topology": 0.95, "asymmetry": -0.30, "tone_hz": 6200.0, "grit": 0.65, "hiss": 0.20, "mix": 0.95}),
            _slot("eq", {"low_shelf_cutoff_freq": 110.0, "low_shelf_gain_db": 4.0, "band1_cutoff_freq": 1400.0, "band1_gain_db": 3.5, "band1_q_factor": 1.5}),
            _slot("compressor", {"threshold_db": -30.0, "ratio": 12.0, "attack_ms": 4.0, "release_ms": 60.0, "knee_db": 2.0, "makeup_db": 4.0, "mix": 1.0}),
            _slot("reverb", {"predelay_ms": 14.0, "size": 0.52, "decay_s": 1.4, "damping": 0.25, "width": 0.78, "mix": 0.24}),
        ],
        "crisp_modern": [
            _slot("filter", {"hpf_freq_hz": 65.0, "hpf_q": 0.7071, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}),
            _slot("eq", {"band0_cutoff_freq": 300.0, "band0_gain_db": -3.0, "band0_q_factor": 1.2, "band2_cutoff_freq": 4200.0, "band2_gain_db": 3.8, "band2_q_factor": 1.0, "high_shelf_cutoff_freq": 10000.0, "high_shelf_gain_db": 5.0}),
            _slot("compressor", {"threshold_db": -20.0, "ratio": 3.4, "attack_ms": 12.0, "release_ms": 85.0, "knee_db": 5.0, "makeup_db": 2.0, "mix": 0.90}),
        ],
        "sparkling_top": [
            _slot("eq", {"band3_cutoff_freq": 8500.0, "band3_gain_db": 5.5, "band3_q_factor": 0.9, "high_shelf_cutoff_freq": 11000.0, "high_shelf_gain_db": 7.0}),
            _slot("reverb", {"predelay_ms": 20.0, "size": 0.45, "decay_s": 1.3, "damping": 0.08, "width": 0.92, "mix": 0.22}),
        ],
        "presence_boost": [
            _slot("eq", {"band0_cutoff_freq": 280.0, "band0_gain_db": -2.0, "band0_q_factor": 1.1, "band2_cutoff_freq": 3100.0, "band2_gain_db": 5.5, "band2_q_factor": 1.2, "high_shelf_cutoff_freq": 10000.0, "high_shelf_gain_db": 2.0}),
        ],
        "de_mud_clear": [
            _slot("filter", {"hpf_freq_hz": 80.0, "hpf_q": 0.7071, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}),
            _slot("eq", {"band0_cutoff_freq": 290.0, "band0_gain_db": -6.0, "band0_q_factor": 1.3, "band2_cutoff_freq": 3600.0, "band2_gain_db": 2.8, "band2_q_factor": 1.0, "high_shelf_cutoff_freq": 9500.0, "high_shelf_gain_db": 2.5}),
        ],
        "dark_muffled": [
            _slot("filter", {"hpf_freq_hz": 28.0, "hpf_q": 0.7071, "lpf_freq_hz": 1200.0, "lpf_q": 0.95}),
            _slot("eq", {"low_shelf_cutoff_freq": 180.0, "low_shelf_gain_db": 3.5, "high_shelf_cutoff_freq": 4500.0, "high_shelf_gain_db": -8.0}),
        ],
        "through_a_wall": [
            _slot("filter", {"hpf_freq_hz": 45.0, "hpf_q": 0.75, "lpf_freq_hz": 680.0, "lpf_q": 1.1}),
            _slot("eq", {"low_shelf_cutoff_freq": 150.0, "low_shelf_gain_db": 4.0, "band0_cutoff_freq": 320.0, "band0_gain_db": 2.5, "band0_q_factor": 0.9}),
            _slot("reverb", {"predelay_ms": 16.0, "size": 0.45, "decay_s": 1.2, "damping": 0.95, "width": 0.45, "mix": 0.35}),
        ],
        "distant_memory": [
            _slot("filter", {"hpf_freq_hz": 280.0, "hpf_q": 0.8, "lpf_freq_hz": 2400.0, "lpf_q": 0.95}),
            _slot("modulation", {"base_delay_ms": 10.0, "rate_hz": 0.48, "depth_cents": 16.0, "drift": 0.85, "stereo_phase": 0.65, "mix": 0.55}),
            _slot("reverb", {"predelay_ms": 38.0, "size": 0.78, "decay_s": 3.1, "damping": 0.78, "width": 0.82, "mix": 0.62}),
        ],
        "boomy_bass": [
            _slot("eq", {"low_shelf_cutoff_freq": 115.0, "low_shelf_gain_db": 9.5, "band0_cutoff_freq": 180.0, "band0_gain_db": 4.5, "band0_q_factor": 1.1, "high_shelf_cutoff_freq": 8000.0, "high_shelf_gain_db": -3.0}),
            _slot("saturation", {"drive_db": 9.0, "topology": 0.25, "asymmetry": 0.08, "tone_hz": 7500.0, "grit": 0.0, "hiss": 0.0, "mix": 0.45}),
        ],
        "warm_sub_boom": [
            _slot("filter", {"hpf_freq_hz": 24.0, "hpf_q": 1.1, "lpf_freq_hz": 5500.0, "lpf_q": 0.75}),
            _slot("eq", {"low_shelf_cutoff_freq": 90.0, "low_shelf_gain_db": 10.5, "band0_cutoff_freq": 220.0, "band0_gain_db": 2.5, "band0_q_factor": 0.9, "high_shelf_cutoff_freq": 6500.0, "high_shelf_gain_db": -4.5}),
            _slot("compressor", {"threshold_db": -22.0, "ratio": 3.5, "attack_ms": 25.0, "release_ms": 160.0, "knee_db": 8.0, "makeup_db": 2.0, "mix": 0.85}),
        ],
        "sub_tight_clean": [
            _slot("filter", {"hpf_freq_hz": 95.0, "hpf_q": 0.75, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}),
            _slot("eq", {"band0_cutoff_freq": 240.0, "band0_gain_db": -3.5, "band0_q_factor": 1.4, "band2_cutoff_freq": 3000.0, "band2_gain_db": 1.8, "band2_q_factor": 1.0}),
            _slot("compressor", {"threshold_db": -20.0, "ratio": 3.2, "attack_ms": 16.0, "release_ms": 90.0, "knee_db": 5.0, "makeup_db": 1.5, "mix": 0.85}),
        ],
        "thin_tinny": [
            _slot("filter", {"hpf_freq_hz": 620.0, "hpf_q": 1.1, "lpf_freq_hz": 9500.0, "lpf_q": 0.85}),
            _slot("eq", {"low_shelf_cutoff_freq": 240.0, "low_shelf_gain_db": -10.0, "band2_cutoff_freq": 3800.0, "band2_gain_db": 6.5, "band2_q_factor": 1.6}),
        ],
        "hollow_scooped": [
            _slot("eq", {"low_shelf_cutoff_freq": 130.0, "low_shelf_gain_db": 5.0, "band1_cutoff_freq": 850.0, "band1_gain_db": -10.5, "band1_q_factor": 1.2, "high_shelf_cutoff_freq": 7500.0, "high_shelf_gain_db": 5.5}),
        ],
        "nasal_honky": [
            _slot("filter", {"hpf_freq_hz": 220.0, "hpf_q": 0.85, "lpf_freq_hz": 5500.0, "lpf_q": 0.9}),
            _slot("eq", {"band1_cutoff_freq": 1150.0, "band1_gain_db": 9.5, "band1_q_factor": 2.4, "low_shelf_cutoff_freq": 150.0, "low_shelf_gain_db": -4.0}),
        ],
        "radio_broadcast": [
            _slot("filter", {"hpf_freq_hz": 75.0, "hpf_q": 0.7071, "lpf_freq_hz": 14500.0, "lpf_q": 0.75}),
            _slot("eq", {"low_shelf_cutoff_freq": 120.0, "low_shelf_gain_db": 3.0, "band0_cutoff_freq": 340.0, "band0_gain_db": -2.5, "band0_q_factor": 1.3, "band2_cutoff_freq": 3500.0, "band2_gain_db": 3.5, "band2_q_factor": 1.0}),
            _slot("compressor", {"threshold_db": -28.0, "ratio": 7.5, "attack_ms": 6.0, "release_ms": 90.0, "knee_db": 4.0, "makeup_db": 4.5, "mix": 1.0}),
            _slot("saturation", {"drive_db": 7.0, "topology": 0.30, "asymmetry": 0.05, "tone_hz": 13500.0, "grit": 0.0, "hiss": 0.0, "mix": 0.40}),
        ],
        "punchy_tight": [
            _slot("filter", {"hpf_freq_hz": 55.0, "hpf_q": 0.7071, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}),
            _slot("eq", {"low_shelf_cutoff_freq": 100.0, "low_shelf_gain_db": 2.8, "band0_cutoff_freq": 360.0, "band0_gain_db": -3.2, "band0_q_factor": 1.4, "band2_cutoff_freq": 3400.0, "band2_gain_db": 3.0, "band2_q_factor": 1.1}),
            _slot("compressor", {"threshold_db": -23.0, "ratio": 5.0, "attack_ms": 28.0, "release_ms": 70.0, "knee_db": 4.0, "makeup_db": 3.0, "mix": 0.88}),
        ],
        "heavy_squashed": [
            _slot("compressor", {"threshold_db": -35.0, "ratio": 14.0, "attack_ms": 3.0, "release_ms": 55.0, "knee_db": 2.0, "makeup_db": 7.5, "mix": 1.0}),
            _slot("saturation", {"drive_db": 10.0, "topology": 0.55, "asymmetry": 0.08, "tone_hz": 12000.0, "grit": 0.05, "hiss": 0.0, "mix": 0.55}),
        ],
        "parallel_glue": [
            _slot("compressor", {"threshold_db": -32.0, "ratio": 9.0, "attack_ms": 8.0, "release_ms": 80.0, "knee_db": 3.5, "makeup_db": 5.5, "mix": 0.42}),
            _slot("eq", {"low_shelf_cutoff_freq": 110.0, "low_shelf_gain_db": 1.8, "high_shelf_cutoff_freq": 10000.0, "high_shelf_gain_db": 2.2}),
        ],
        "mastering_polish": [
            _slot("filter", {"hpf_freq_hz": 30.0, "hpf_q": 0.7071, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}),
            _slot("eq", {"low_shelf_cutoff_freq": 95.0, "low_shelf_gain_db": 1.6, "band0_cutoff_freq": 310.0, "band0_gain_db": -1.4, "band0_q_factor": 1.0, "high_shelf_cutoff_freq": 11000.0, "high_shelf_gain_db": 2.4}),
            _slot("compressor", {"threshold_db": -17.0, "ratio": 2.0, "attack_ms": 28.0, "release_ms": 140.0, "knee_db": 9.0, "makeup_db": 1.2, "mix": 0.80}),
            _slot("saturation", {"drive_db": 4.5, "topology": 0.30, "asymmetry": 0.02, "tone_hz": 16500.0, "grit": 0.0, "hiss": 0.0, "mix": 0.30}),
        ],
        "lush_80s_chorus": [
            _slot("modulation", {"base_delay_ms": 12.5, "rate_hz": 0.65, "depth_cents": 28.0, "drift": 0.20, "stereo_phase": 0.92, "mix": 0.65}),
            _slot("eq", {"high_shelf_cutoff_freq": 8500.0, "high_shelf_gain_db": 3.0, "band0_cutoff_freq": 280.0, "band0_gain_db": -1.5, "band0_q_factor": 1.0}),
            _slot("reverb", {"predelay_ms": 28.0, "size": 0.58, "decay_s": 1.8, "damping": 0.22, "width": 0.95, "mix": 0.28}),
        ],
        "subtle_vibrato": [
            _slot("modulation", {"base_delay_ms": 6.5, "rate_hz": 4.2, "depth_cents": 16.0, "drift": 0.15, "stereo_phase": 0.35, "mix": 0.92}),
        ],
        "jet_flange": [
            _slot("modulation", {"base_delay_ms": 2.2, "rate_hz": 0.32, "depth_cents": 38.0, "drift": 0.10, "stereo_phase": 0.78, "mix": 0.72}),
            _slot("eq", {"band2_cutoff_freq": 3200.0, "band2_gain_db": 2.5, "band2_q_factor": 1.1}),
        ],
        "stereo_widener": [
            _slot("modulation", {"base_delay_ms": 14.5, "rate_hz": 0.28, "depth_cents": 11.0, "drift": 0.15, "stereo_phase": 0.98, "mix": 0.48}),
            _slot("reverb", {"predelay_ms": 18.0, "size": 0.35, "decay_s": 0.65, "damping": 0.30, "width": 1.0, "mix": 0.16}),
        ],
        "psychedelic_swirl": [
            _slot("modulation", {"base_delay_ms": 4.2, "rate_hz": 0.55, "depth_cents": 40.0, "drift": 0.65, "stereo_phase": 0.95, "mix": 0.75}),
            _slot("delay", {"time_ms": 380.0, "feedback": 0.54, "ping_pong": 0.90, "damping_hz": 3600.0, "highpass_hz": 220.0, "mix": 0.36}),
            _slot("reverb", {"predelay_ms": 24.0, "size": 0.72, "decay_s": 2.6, "damping": 0.35, "width": 0.96, "mix": 0.38}),
        ],
        "vocal_doubler": [
            _slot("modulation", {"base_delay_ms": 15.5, "rate_hz": 0.45, "depth_cents": 14.0, "drift": 0.35, "stereo_phase": 0.95, "mix": 0.52}),
            _slot("delay", {"time_ms": 48.0, "feedback": 0.05, "ping_pong": 0.80, "damping_hz": 6800.0, "highpass_hz": 240.0, "mix": 0.28}),
        ],
        "slapback_echo": [
            _slot("delay", {"time_ms": 92.0, "feedback": 0.14, "ping_pong": 0.18, "damping_hz": 4600.0, "highpass_hz": 240.0, "mix": 0.44}),
            _slot("saturation", {"drive_db": 7.5, "topology": 0.28, "asymmetry": 0.07, "tone_hz": 10500.0, "grit": 0.0, "hiss": 0.03, "mix": 0.42}),
        ],
        "ping_pong_space": [
            _slot("delay", {"time_ms": 310.0, "feedback": 0.52, "ping_pong": 0.96, "damping_hz": 5800.0, "highpass_hz": 240.0, "mix": 0.44}),
            _slot("reverb", {"predelay_ms": 24.0, "size": 0.56, "decay_s": 1.75, "damping": 0.30, "width": 0.96, "mix": 0.26}),
        ],
        "rhythmic_delay": [
            _slot("delay", {"time_ms": 240.0, "feedback": 0.58, "ping_pong": 0.65, "damping_hz": 5200.0, "highpass_hz": 300.0, "mix": 0.46}),
            _slot("compressor", {"threshold_db": -20.0, "ratio": 3.0, "attack_ms": 15.0, "release_ms": 95.0, "knee_db": 6.0, "makeup_db": 1.5, "mix": 0.75}),
        ],
        "small_room": [
            _slot("reverb", {"predelay_ms": 7.0, "size": 0.24, "decay_s": 0.48, "damping": 0.52, "width": 0.68, "mix": 0.28}),
        ],
        "warm_jazz_club": [
            _slot("eq", {"low_shelf_cutoff_freq": 140.0, "low_shelf_gain_db": 2.4, "band2_cutoff_freq": 4600.0, "band2_gain_db": -1.8, "band2_q_factor": 0.9}),
            _slot("saturation", {"drive_db": 6.5, "topology": 0.16, "asymmetry": 0.08, "tone_hz": 12000.0, "grit": 0.0, "hiss": 0.04, "mix": 0.44}),
            _slot("reverb", {"predelay_ms": 12.0, "size": 0.34, "decay_s": 0.72, "damping": 0.56, "width": 0.74, "mix": 0.32}),
        ],
        "tiled_bathroom": [
            _slot("eq", {"band1_cutoff_freq": 1100.0, "band1_gain_db": 3.0, "band1_q_factor": 1.4, "high_shelf_cutoff_freq": 7500.0, "high_shelf_gain_db": 2.5}),
            _slot("delay", {"time_ms": 42.0, "feedback": 0.22, "ping_pong": 0.35, "damping_hz": 8500.0, "highpass_hz": 300.0, "mix": 0.25}),
            _slot("reverb", {"predelay_ms": 5.0, "size": 0.26, "decay_s": 0.95, "damping": 0.14, "width": 0.65, "mix": 0.42}),
        ],
        "concrete_hallway": [
            _slot("delay", {"time_ms": 72.0, "feedback": 0.34, "ping_pong": 0.40, "damping_hz": 5200.0, "highpass_hz": 260.0, "mix": 0.30}),
            _slot("reverb", {"predelay_ms": 14.0, "size": 0.48, "decay_s": 1.65, "damping": 0.24, "width": 0.72, "mix": 0.48}),
        ],
        "acoustic_intimacy": [
            _slot("eq", {"low_shelf_cutoff_freq": 150.0, "low_shelf_gain_db": 2.0, "band2_cutoff_freq": 3200.0, "band2_gain_db": 1.6, "band2_q_factor": 0.9, "high_shelf_cutoff_freq": 10000.0, "high_shelf_gain_db": 2.0}),
            _slot("compressor", {"threshold_db": -19.0, "ratio": 2.4, "attack_ms": 18.0, "release_ms": 130.0, "knee_db": 8.0, "makeup_db": 1.5, "mix": 0.75}),
            _slot("reverb", {"predelay_ms": 9.0, "size": 0.22, "decay_s": 0.45, "damping": 0.60, "width": 0.62, "mix": 0.18}),
        ],
        "bright_plate": [
            _slot("eq", {"band0_cutoff_freq": 240.0, "band0_gain_db": -2.0, "band0_q_factor": 1.1, "high_shelf_cutoff_freq": 9000.0, "high_shelf_gain_db": 3.0}),
            _slot("reverb", {"predelay_ms": 26.0, "size": 0.56, "decay_s": 2.1, "damping": 0.14, "width": 0.92, "mix": 0.42}),
        ],
        "vintage_spring": [
            _slot("filter", {"hpf_freq_hz": 140.0, "hpf_q": 0.8, "lpf_freq_hz": 7200.0, "lpf_q": 0.9}),
            _slot("delay", {"time_ms": 58.0, "feedback": 0.26, "ping_pong": 0.20, "damping_hz": 4200.0, "highpass_hz": 360.0, "mix": 0.28}),
            _slot("reverb", {"predelay_ms": 12.0, "size": 0.40, "decay_s": 1.85, "damping": 0.35, "width": 0.55, "mix": 0.46}),
        ],
        "concert_hall": [
            _slot("eq", {"band0_cutoff_freq": 250.0, "band0_gain_db": -1.5, "band0_q_factor": 1.0, "high_shelf_cutoff_freq": 10000.0, "high_shelf_gain_db": 1.5}),
            _slot("reverb", {"predelay_ms": 34.0, "size": 0.76, "decay_s": 2.6, "damping": 0.36, "width": 0.94, "mix": 0.44}),
        ],
        "huge_cathedral": [
            _slot("eq", {"band0_cutoff_freq": 280.0, "band0_gain_db": -2.5, "band0_q_factor": 1.0, "high_shelf_cutoff_freq": 9000.0, "high_shelf_gain_db": 2.0}),
            _slot("reverb", {"predelay_ms": 52.0, "size": 0.98, "decay_s": 4.3, "damping": 0.34, "width": 0.98, "mix": 0.62}),
        ],
        "stadium_arena": [
            _slot("delay", {"time_ms": 165.0, "feedback": 0.36, "ping_pong": 0.65, "damping_hz": 3800.0, "highpass_hz": 220.0, "mix": 0.34}),
            _slot("reverb", {"predelay_ms": 68.0, "size": 0.95, "decay_s": 3.6, "damping": 0.48, "width": 0.96, "mix": 0.54}),
        ],
        "dark_ambient_wash": [
            _slot("filter", {"hpf_freq_hz": 40.0, "hpf_q": 0.7071, "lpf_freq_hz": 2400.0, "lpf_q": 0.9}),
            _slot("modulation", {"base_delay_ms": 14.0, "rate_hz": 0.25, "depth_cents": 22.0, "drift": 0.75, "stereo_phase": 0.92, "mix": 0.52}),
            _slot("delay", {"time_ms": 510.0, "feedback": 0.58, "ping_pong": 0.85, "damping_hz": 1650.0, "highpass_hz": 180.0, "mix": 0.40}),
            _slot("reverb", {"predelay_ms": 55.0, "size": 0.98, "decay_s": 4.4, "damping": 0.86, "width": 0.96, "mix": 0.70}),
        ],
        "ethereal_shimmer": [
            _slot("eq", {"band0_cutoff_freq": 280.0, "band0_gain_db": -2.5, "band0_q_factor": 1.0, "band3_cutoff_freq": 8000.0, "band3_gain_db": 4.5, "band3_q_factor": 0.9, "high_shelf_cutoff_freq": 10500.0, "high_shelf_gain_db": 6.0}),
            _slot("modulation", {"base_delay_ms": 13.0, "rate_hz": 0.45, "depth_cents": 24.0, "drift": 0.40, "stereo_phase": 0.95, "mix": 0.55}),
            _slot("delay", {"time_ms": 420.0, "feedback": 0.55, "ping_pong": 0.88, "damping_hz": 8500.0, "highpass_hz": 320.0, "mix": 0.36}),
            _slot("reverb", {"predelay_ms": 42.0, "size": 0.92, "decay_s": 4.1, "damping": 0.12, "width": 0.98, "mix": 0.64}),
        ],
        "ambient_swell": [
            _slot("modulation", {"base_delay_ms": 14.5, "rate_hz": 0.32, "depth_cents": 19.0, "drift": 0.60, "stereo_phase": 0.92, "mix": 0.50}),
            _slot("delay", {"time_ms": 460.0, "feedback": 0.64, "ping_pong": 0.86, "damping_hz": 3600.0, "highpass_hz": 220.0, "mix": 0.44}),
            _slot("reverb", {"predelay_ms": 48.0, "size": 0.94, "decay_s": 4.2, "damping": 0.40, "width": 0.96, "mix": 0.68}),
        ],
        "cinematic_trailer": [
            _slot("eq", {"low_shelf_cutoff_freq": 95.0, "low_shelf_gain_db": 5.5, "band0_cutoff_freq": 320.0, "band0_gain_db": -2.5, "band0_q_factor": 1.2, "high_shelf_cutoff_freq": 9500.0, "high_shelf_gain_db": 3.0}),
            _slot("saturation", {"drive_db": 12.0, "topology": 0.50, "asymmetry": 0.08, "tone_hz": 11500.0, "grit": 0.05, "hiss": 0.0, "mix": 0.52}),
            _slot("compressor", {"threshold_db": -26.0, "ratio": 5.5, "attack_ms": 22.0, "release_ms": 85.0, "knee_db": 4.5, "makeup_db": 3.5, "mix": 0.85}),
            _slot("reverb", {"predelay_ms": 58.0, "size": 0.94, "decay_s": 3.8, "damping": 0.42, "width": 0.98, "mix": 0.52}),
        ],
        "arcade_8bit": [
            _slot("bitcrusher", {"bit_depth": 4.5, "downsample": 11.0, "jitter": 0.12, "tone_hz": 9500.0, "mix": 0.92}),
            _slot("filter", {"hpf_freq_hz": 140.0, "hpf_q": 0.8, "lpf_freq_hz": 11000.0, "lpf_q": 0.9}),
        ],
        "lofi_dac_12bit": [
            _slot("bitcrusher", {"bit_depth": 9.5, "downsample": 4.5, "jitter": 0.08, "tone_hz": 6400.0, "mix": 0.78}),
            _slot("saturation", {"drive_db": 8.0, "topology": 0.45, "asymmetry": 0.06, "tone_hz": 7200.0, "grit": 0.06, "hiss": 0.14, "mix": 0.55}),
        ],
        "crushed_sampler": [
            _slot("bitcrusher", {"bit_depth": 6.5, "downsample": 16.0, "jitter": 0.22, "tone_hz": 5200.0, "mix": 0.88}),
            _slot("compressor", {"threshold_db": -22.0, "ratio": 5.0, "attack_ms": 14.0, "release_ms": 80.0, "knee_db": 4.0, "makeup_db": 2.5, "mix": 0.85}),
        ],
        "aliased_chiptune": [
            _slot("bitcrusher", {"bit_depth": 3.5, "downsample": 20.0, "jitter": 0.05, "tone_hz": 14500.0, "mix": 0.96}),
            _slot("eq", {"band2_cutoff_freq": 3200.0, "band2_gain_db": 3.5, "band2_q_factor": 1.2, "low_shelf_cutoff_freq": 120.0, "low_shelf_gain_db": -3.0}),
        ],
        "jittery_glitch_crush": [
            _slot("bitcrusher", {"bit_depth": 5.0, "downsample": 24.0, "jitter": 0.85, "tone_hz": 8400.0, "mix": 0.90}),
            _slot("saturation", {"drive_db": 14.0, "topology": 0.78, "asymmetry": -0.18, "tone_hz": 6800.0, "grit": 0.28, "hiss": 0.08, "mix": 0.65}),
        ],
        "warm_mpc_crunch": [
            _slot("bitcrusher", {"bit_depth": 10.5, "downsample": 3.2, "jitter": 0.10, "tone_hz": 7600.0, "mix": 0.68}),
            _slot("eq", {"low_shelf_cutoff_freq": 100.0, "low_shelf_gain_db": 3.5, "high_shelf_cutoff_freq": 8000.0, "high_shelf_gain_db": -2.5}),
            _slot("compressor", {"threshold_db": -21.0, "ratio": 4.2, "attack_ms": 22.0, "release_ms": 95.0, "knee_db": 5.0, "makeup_db": 2.0, "mix": 0.82}),
        ],
        "vintage_amp_tremolo": [
            _slot("tremolo", {"rate_hz": 4.5, "depth": 0.72, "shape": 0.15, "stereo_phase": 15.0, "symmetry": 0.50}),
            _slot("saturation", {"drive_db": 8.0, "topology": 0.14, "asymmetry": 0.12, "tone_hz": 9500.0, "grit": 0.0, "hiss": 0.04, "mix": 0.50}),
        ],
        "rhythmic_stutter_chop": [
            _slot("tremolo", {"rate_hz": 8.5, "depth": 0.94, "shape": 0.88, "stereo_phase": 40.0, "symmetry": 0.50}),
        ],
        "helicopter_chop": [
            _slot("tremolo", {"rate_hz": 14.5, "depth": 0.96, "shape": 0.92, "stereo_phase": 120.0, "symmetry": 0.35}),
            _slot("filter", {"hpf_freq_hz": 90.0, "hpf_q": 0.8, "lpf_freq_hz": 8500.0, "lpf_q": 1.1}),
        ],
        "auto_pan_swirl": [
            _slot("tremolo", {"rate_hz": 2.2, "depth": 0.85, "shape": 0.10, "stereo_phase": 180.0, "symmetry": 0.50}),
            _slot("reverb", {"predelay_ms": 18.0, "size": 0.45, "decay_s": 1.2, "damping": 0.35, "width": 0.95, "mix": 0.24}),
        ],
        "trance_gate_pulse": [
            _slot("tremolo", {"rate_hz": 6.0, "depth": 0.98, "shape": 0.95, "stereo_phase": 90.0, "symmetry": 0.38}),
            _slot("delay", {"time_ms": 250.0, "feedback": 0.38, "ping_pong": 0.82, "damping_hz": 6500.0, "highpass_hz": 260.0, "mix": 0.28}),
        ],
        "skewed_lopsided_trem": [
            _slot("tremolo", {"rate_hz": 3.4, "depth": 0.82, "shape": 0.60, "stereo_phase": 135.0, "symmetry": 0.22}),
        ],
        "metallic_bell_resonator": [
            _slot("resonator", {"root_hz": 330.0, "character": 0.95, "decay": 0.84, "brightness": 0.78, "stereo_spread": 0.65, "mix": 0.72}),
        ],
        "hollow_pipe_resonator": [
            _slot("resonator", {"root_hz": 165.0, "character": 0.12, "decay": 0.74, "brightness": 0.32, "stereo_spread": 0.40, "mix": 0.68}),
            _slot("reverb", {"predelay_ms": 12.0, "size": 0.42, "decay_s": 1.35, "damping": 0.45, "width": 0.76, "mix": 0.26}),
        ],
        "vocal_formant_filter": [
            _slot("resonator", {"root_hz": 240.0, "character": 0.50, "decay": 0.58, "brightness": 0.62, "stereo_spread": 0.35, "mix": 0.78}),
        ],
        "sympathetic_string_drone": [
            _slot("resonator", {"root_hz": 110.0, "character": 0.04, "decay": 0.88, "brightness": 0.55, "stereo_spread": 0.75, "mix": 0.64}),
            _slot("reverb", {"predelay_ms": 22.0, "size": 0.65, "decay_s": 2.2, "damping": 0.38, "width": 0.90, "mix": 0.32}),
        ],
        "tubular_chime_ring": [
            _slot("resonator", {"root_hz": 440.0, "character": 0.92, "decay": 0.80, "brightness": 0.84, "stereo_spread": 0.80, "mix": 0.66}),
            _slot("delay", {"time_ms": 280.0, "feedback": 0.42, "ping_pong": 0.75, "damping_hz": 7200.0, "highpass_hz": 300.0, "mix": 0.28}),
        ],
        "resonant_glass_body": [
            _slot("resonator", {"root_hz": 520.0, "character": 0.72, "decay": 0.70, "brightness": 0.88, "stereo_spread": 0.60, "mix": 0.62}),
            _slot("eq", {"high_shelf_cutoff_freq": 8000.0, "high_shelf_gain_db": 3.0}),
        ],
        "alien_sci_fi_shifter": [
            _slot("shifter", {"shift_hz": 145.0, "stereo_offset": 18.0, "feedback": 0.48, "tone_hz": 9200.0, "mix": 0.78}),
        ],
        "bode_shimmer_shift": [
            _slot("shifter", {"shift_hz": 220.0, "stereo_offset": 12.0, "feedback": 0.36, "tone_hz": 13500.0, "mix": 0.58}),
            _slot("reverb", {"predelay_ms": 30.0, "size": 0.84, "decay_s": 3.4, "damping": 0.20, "width": 0.96, "mix": 0.48}),
        ],
        "barber_pole_spiral": [
            _slot("shifter", {"shift_hz": 42.0, "stereo_offset": 24.0, "feedback": 0.62, "tone_hz": 7800.0, "mix": 0.72}),
            _slot("modulation", {"base_delay_ms": 8.0, "rate_hz": 0.45, "depth_cents": 20.0, "drift": 0.40, "stereo_phase": 0.90, "mix": 0.42}),
        ],
        "metallic_ring_detune": [
            _slot("shifter", {"shift_hz": -185.0, "stereo_offset": -16.0, "feedback": 0.40, "tone_hz": 6800.0, "mix": 0.82}),
        ],
        "sub_octave_darken_shift": [
            _slot("shifter", {"shift_hz": -95.0, "stereo_offset": 6.0, "feedback": 0.24, "tone_hz": 4200.0, "mix": 0.70}),
            _slot("filter", {"hpf_freq_hz": 30.0, "hpf_q": 0.75, "lpf_freq_hz": 5500.0, "lpf_q": 0.9}),
        ],
        "ethereal_upward_drift": [
            _slot("shifter", {"shift_hz": 14.0, "stereo_offset": 10.0, "feedback": 0.56, "tone_hz": 12000.0, "mix": 0.54}),
            _slot("delay", {"time_ms": 380.0, "feedback": 0.50, "ping_pong": 0.85, "damping_hz": 5400.0, "highpass_hz": 240.0, "mix": 0.34}),
            _slot("reverb", {"predelay_ms": 36.0, "size": 0.88, "decay_s": 3.6, "damping": 0.25, "width": 0.96, "mix": 0.50}),
        ],
        "reverb_into_fuzz": [
            _slot("reverb", {"predelay_ms": 22.0, "size": 0.82, "decay_s": 3.2, "damping": 0.35, "width": 0.92, "mix": 0.56}),
            _slot("saturation", {"drive_db": 26.0, "topology": 0.92, "asymmetry": -0.22, "tone_hz": 5200.0, "grit": 0.25, "hiss": 0.08, "mix": 0.86}),
            _slot("filter", {"hpf_freq_hz": 95.0, "hpf_q": 0.8, "lpf_freq_hz": 7200.0, "lpf_q": 0.9}),
        ],
        "crushed_bell_alien": [
            _slot("bitcrusher", {"bit_depth": 5.5, "downsample": 10.0, "jitter": 0.25, "tone_hz": 9800.0, "mix": 0.78}),
            _slot("resonator", {"root_hz": 310.0, "character": 0.90, "decay": 0.78, "brightness": 0.75, "stereo_spread": 0.70, "mix": 0.62}),
            _slot("shifter", {"shift_hz": 125.0, "stereo_offset": 14.0, "feedback": 0.42, "tone_hz": 9500.0, "mix": 0.65}),
        ],
        "stutter_dub_cavern": [
            _slot("tremolo", {"rate_hz": 7.5, "depth": 0.92, "shape": 0.85, "stereo_phase": 120.0, "symmetry": 0.45}),
            _slot("delay", {"time_ms": 340.0, "feedback": 0.62, "ping_pong": 0.86, "damping_hz": 2800.0, "highpass_hz": 280.0, "mix": 0.46}),
            _slot("reverb", {"predelay_ms": 28.0, "size": 0.84, "decay_s": 3.1, "damping": 0.55, "width": 0.94, "mix": 0.46}),
        ],
        "haunted_melting_tape": [
            _slot("shifter", {"shift_hz": -32.0, "stereo_offset": 16.0, "feedback": 0.52, "tone_hz": 5400.0, "mix": 0.62}),
            _slot("modulation", {"base_delay_ms": 9.5, "rate_hz": 1.25, "depth_cents": 32.0, "drift": 0.92, "stereo_phase": 0.68, "mix": 0.78}),
            _slot("reverb", {"predelay_ms": 34.0, "size": 0.88, "decay_s": 3.7, "damping": 0.68, "width": 0.90, "mix": 0.54}),
            _slot("saturation", {"drive_db": 15.0, "topology": 0.58, "asymmetry": 0.12, "tone_hz": 5800.0, "grit": 0.18, "hiss": 0.34, "mix": 0.70}),
        ],
        "dual_resonator_chord": [
            _slot("resonator", {"root_hz": 146.8, "character": 0.25, "decay": 0.78, "brightness": 0.52, "stereo_spread": 0.55, "mix": 0.55}, instance_num=1),
            _slot("resonator", {"root_hz": 329.6, "character": 0.88, "decay": 0.82, "brightness": 0.78, "stereo_spread": 0.75, "mix": 0.52}, instance_num=2),
            _slot("reverb", {"predelay_ms": 20.0, "size": 0.68, "decay_s": 2.4, "damping": 0.36, "width": 0.92, "mix": 0.36}),
        ],
        "dual_delay_polyrhythm": [
            _slot("delay", {"time_ms": 185.0, "feedback": 0.44, "ping_pong": 0.90, "damping_hz": 6400.0, "highpass_hz": 240.0, "mix": 0.36}, instance_num=1),
            _slot("tremolo", {"rate_hz": 5.5, "depth": 0.68, "shape": 0.55, "stereo_phase": 150.0, "symmetry": 0.50}),
            _slot("delay", {"time_ms": 390.0, "feedback": 0.58, "ping_pong": 0.65, "damping_hz": 3200.0, "highpass_hz": 300.0, "mix": 0.38}, instance_num=2),
            _slot("reverb", {"predelay_ms": 24.0, "size": 0.62, "decay_s": 2.1, "damping": 0.42, "width": 0.92, "mix": 0.28}),
        ],
        "reverb_into_bitcrusher": [
            _slot("reverb", {"predelay_ms": 26.0, "size": 0.86, "decay_s": 3.4, "damping": 0.32, "width": 0.94, "mix": 0.58}),
            _slot("bitcrusher", {"bit_depth": 5.0, "downsample": 12.0, "jitter": 0.30, "tone_hz": 7400.0, "mix": 0.82}),
            _slot("eq", {"low_shelf_cutoff_freq": 130.0, "low_shelf_gain_db": -2.5, "band2_cutoff_freq": 3600.0, "band2_gain_db": 2.5, "band2_q_factor": 1.1}),
        ],
        "shifter_into_resonator_cavern": [
            _slot("shifter", {"shift_hz": 85.0, "stereo_offset": 12.0, "feedback": 0.46, "tone_hz": 10500.0, "mix": 0.64}),
            _slot("resonator", {"root_hz": 220.0, "character": 0.82, "decay": 0.82, "brightness": 0.72, "stereo_spread": 0.72, "mix": 0.60}),
            _slot("delay", {"time_ms": 320.0, "feedback": 0.52, "ping_pong": 0.84, "damping_hz": 4800.0, "highpass_hz": 260.0, "mix": 0.34}),
            _slot("reverb", {"predelay_ms": 32.0, "size": 0.86, "decay_s": 3.5, "damping": 0.30, "width": 0.95, "mix": 0.48}),
        ],
        "chopped_fuzz_radio": [
            _slot("bitcrusher", {"bit_depth": 6.0, "downsample": 9.0, "jitter": 0.20, "tone_hz": 5800.0, "mix": 0.76}),
            _slot("saturation", {"drive_db": 24.0, "topology": 0.86, "asymmetry": 0.20, "tone_hz": 4200.0, "grit": 0.30, "hiss": 0.16, "mix": 0.84}),
            _slot("tremolo", {"rate_hz": 10.5, "depth": 0.88, "shape": 0.82, "stereo_phase": 90.0, "symmetry": 0.42}),
            _slot("filter", {"hpf_freq_hz": 440.0, "hpf_q": 1.3, "lpf_freq_hz": 3400.0, "lpf_q": 1.4}),
        ],
        "dual_shifter_vortex": [
            _slot("shifter", {"shift_hz": 55.0, "stereo_offset": 18.0, "feedback": 0.44, "tone_hz": 11000.0, "mix": 0.54}, instance_num=1),
            _slot("modulation", {"base_delay_ms": 11.0, "rate_hz": 0.55, "depth_cents": 24.0, "drift": 0.45, "stereo_phase": 0.95, "mix": 0.50}),
            _slot("shifter", {"shift_hz": -48.0, "stereo_offset": -20.0, "feedback": 0.48, "tone_hz": 8600.0, "mix": 0.50}, instance_num=2),
            _slot("reverb", {"predelay_ms": 28.0, "size": 0.80, "decay_s": 3.0, "damping": 0.34, "width": 0.96, "mix": 0.42}),
        ],
    }


ALL_CONCEPTS: Dict[str, List[Dict[str, Any]]] = {
    **{k: v for k, v in REFERENCE_RECIPES.items()},
    **_extra_concepts(),
}

CONCEPT_PHRASES: Dict[str, Tuple[str, ...]] = {
    "clean_transparent": ("clean and unchanged", "completely dry and transparent", "bypassed neutral sound", "natural unprocessed audio"),
    "telephone": ("old telephone line", "vintage telephone filter", "narrow band telephone voice", "landline phone call"),
    "am_radio": ("vintage AM radio", "old car AM broadcast", "crackly AM transistor radio", "midrange AM radio dial"),
    "am_radio_megaphone": ("distorted AM radio megaphone", "clipped bullhorn radio", "harsh loudspeaker radio", "megaphone broadcast"),
    "megaphone": ("loud distorted megaphone", "street protest bullhorn", "honky clipped PA megaphone", "raspy bullhorn speaker"),
    "walkie_talkie": ("gritty walkie talkie", "two-way police radio", "crackle intercom radio", "handheld transceiver"),
    "shortwave_radio": ("1970s shortwave radio", "drifting shortwave numbers station", "noisy vintage shortwave receiver", "hissy HF radio"),
    "broken_speaker": ("blown paper cone speaker", "torn ragged amp speaker", "broken rattling transistor speaker", "damaged buzzing speaker"),
    "worn_cassette": ("worn cassette tape", "warbly old cassette deck", "hissy 80s cassette recording", "degraded analog cassette"),
    "vintage_vinyl": ("dusty vintage vinyl record", "warm crackly LP record", "old turntable vinyl texture", "nostalgic vinyl warmth"),
    "lo_fi_dusty": ("dusty lo-fi tape", "gritty chilled lo-fi texture", "mellow lo-fi beat character", "fuzzy warm lo-fi"),
    "lo_fi_bedroom": ("intimate lo-fi bedroom recording", "home four-track indie tape", "cozy lo-fi room vibe", "diy bedroom tape"),
    "warm_analog": ("warm analog console", "rich rounded analog warmth", "smooth velvety analog tone", "cozy studio analog saturation"),
    "tube_warmth": ("glowing vacuum tube warmth", "silky tube preamp harmonics", "rich triode tube saturation", "warm valve amp glow"),
    "tape_saturation": ("fat magnetic tape saturation", "warm reel-to-reel tape drive", "glued analog studio tape", "saturated 2-inch tape"),
    "soft_clip_glue": ("subtle soft-clipping glue", "gentle analog bus saturation", "smooth rounded peak taming", "warm soft clip"),
    "crunchy_overdrive": ("crunchy guitar overdrive", "classic rock tube crunch", "bitey mid-forward overdrive", "punchy cranked amp crunch"),
    "fuzzy_garage": ("fuzzy garage rock distortion", "raw vintage fuzz pedal", "raspy gnarly garage fuzz", "thick aggressive fuzz"),
    "metal_distortion": ("heavy high-gain metal distortion", "scooped chugging metal amp", "aggressive saturated metal tone", "tight high-gain distortion"),
    "gritty_industrial": ("harsh gritty industrial distortion", "crushed metallic industrial grit", "brutal lo-fi industrial crunch", "abrasive industrial saturation"),
    "bright_airy": ("bright and airy sheen", "open shimmering high end", "silky airy top-end lift", "luminous crisp air"),
    "crisp_modern": ("crisp modern pop clarity", "clean detailed modern sheen", "sharp hi-fi contemporary tone", "articulate modern presence"),
    "sparkling_top": ("sparkling crystalline top end", "glossy shimmering highs", "glittering treble sparkle", "bright crystal highs"),
    "presence_boost": ("forward vocal presence boost", "cut-through midrange presence", "focused upper-mid clarity", "up-front articulate presence"),
    "de_mud_clear": ("clean de-muddied clarity", "tightened mud-free midrange", "clear scooped low-mids", "focused transparent cleanup"),
    "dark_muffled": ("dark muffled wooly tone", "dull muted low-pass sound", "blanketed dark low end", "heavy muffled darkness"),
    "underwater": ("submerged underwater sound", "deep muffled underwater wash", "sunken aquatic filter", "listening from beneath water"),
    "through_a_wall": ("heard through a thick wall", "muffled next-room club bass", "sound bleeding through drywall", "distant muffled next-door audio"),
    "distant_memory": ("faraway nostalgic memory", "hazy distant faded flashback", "washed-out dreamy distance", "echoing faded memory"),
    "boomy_bass": ("boomy heavy bass boost", "thick sub-heavy low end", "fat booming bass weight", "deep resonant bass lift"),
    "warm_sub_boom": ("warm deep sub-bass boom", "round chesty sub weight", "heavy warm bass rumble", "thick club sub warmth"),
    "sub_tight_clean": ("tight controlled low end", "cleaned-up punchy sub", "focused rumble-free bass", "tight studio low-cut"),
    "thin_tinny": ("thin tinny small-speaker tone", "bass-shy metallic tinny sound", "brittle laptop speaker tone", "hollow tinny treble"),
    "hollow_scooped": ("hollow scooped midrange", "smiley-face scooped EQ", "deeply recessed mids", "hollow V-shaped tone"),
    "nasal_honky": ("nasal honky midrange peak", "boxy horn-like honk", "pinched nasal 1kHz resonance", "barky honky mids"),
    "radio_broadcast": ("compressed FM radio broadcast", "polished radio announcer voice", "loud broadcast studio chain", "punchy podcast broadcast"),
    "punchy_drums": ("punchy slamming drum bus", "snappy energetic drum punch", "tight cracking studio drums", "impactful compressed drums"),
    "punchy_tight": ("punchy tight transient snap", "focused energetic compression", "snappy controlled impact", "tight forward punch"),
    "heavy_squashed": ("heavily squashed brickwall compression", "pumping crushed dynamics", "aggressively slammed compressor", "super squashed pumping squeeze"),
    "parallel_glue": ("parallel New York bus glue", "thick parallel compression density", "glued blended dynamic weight", "subtle parallel punch"),
    "mastering_polish": ("subtle mastering grade polish", "balanced finished master sheen", "cohesive studio master glue", "gentle hi-fi mastering chain"),
    "studio_vocal_polish": ("polished studio lead vocal", "radio-ready vocal chain", "silky professional vocal mix", "clean glossy studio vocal"),
    "lush_80s_chorus": ("lush 1980s stereo chorus", "dreamy wide retro chorus", "shimmering 80s synth chorus", "thick detuned stereo chorus"),
    "subtle_vibrato": ("gentle pitch vibrato wobble", "expressive subtle vibrato", "warm wavering pitch modulation", "soft vintage vibrato"),
    "jet_flange": ("sweeping jet-plane flanger", "metallic resonant flange sweep", "whooshing stereo flanger", "classic psychedelic flange"),
    "stereo_widener": ("wide expansive stereo image", "broad immersive stereo spread", "ultra-wide spacious width", "open panoramic stereo field"),
    "psychedelic_swirl": ("trippy psychedelic swirling modulation", "hypnotic stereo swirl and echo", "spacey swirling phaser-like wash", "dreamy psychedelic spin"),
    "vocal_doubler": ("thick stereo vocal doubler", "wide double-tracked spread", "rich studio ADT doubling", "lush doubled vocal width"),
    "slapback": ("vintage rockabilly slapback", "short crisp slapback delay", "classic 50s tape slapback", "tight single-repeat slap echo"),
    "slapback_echo": ("retro slapback tape echo", "punchy short slapback repeat", "classic rockabilly slapback echo", "warm short slap echo"),
    "dub_tape_echo": ("regenerating dub tape echo", "dark hypnotic reggae dub delay", "saturated feedback tape echo", "spacey dub echo repeats"),
    "ping_pong_space": ("wide ping-pong stereo delay", "bouncing left-right stereo echo", "spacious rhythmic ping-pong repeats", "panning stereo delay space"),
    "rhythmic_delay": ("tight rhythmic quarter-note delay", "pulsing groove echo repeats", "synced musical stereo delay", "energetic rhythmic echoes"),
    "small_room": ("tight natural small room", "dry-ish intimate wooden room", "close realistic room ambience", "compact studio room reflections"),
    "small_jazz_club": ("intimate smoky jazz club", "warm wooden basement jazz room", "cozy live jazz lounge ambience", "warm small club space"),
    "warm_jazz_club": ("warm intimate jazz club", "velvety small live club acoustics", "cozy vintage jazz room", "warm smoky lounge reverb"),
    "tiled_bathroom": ("bright reverberant tiled bathroom", "splashy small ceramic tile room", "live reflective bathroom echo", "clattering tile chamber"),
    "concrete_hallway": ("echoing concrete hallway", "hard reflective corridor reverb", "slappy industrial concrete tunnel", "cold concrete corridor space"),
    "acoustic_intimacy": ("close intimate acoustic presence", "warm near-field acoustic polish", "natural close-miked room air", "intimate living-room warmth"),
    "bright_plate": ("classic bright EMT studio plate", "silky gleaming vocal plate reverb", "lush sparkling metallic plate", "glossy studio plate tail"),
    "vintage_spring": ("surf-rock vintage spring reverb", "boingy retro guitar amp spring", "classic metallic spring tank", "drippy vintage spring reverb"),
    "concert_hall": ("grand classical concert hall", "rich symphonic wood hall reverb", "spacious acoustic concert stage", "natural large hall ambience"),
    "cathedral": ("massive stone cathedral reverb", "soaring gothic cathedral space", "vast echoing church acoustics", "immense sacred cathedral tail"),
    "huge_cathedral": ("huge cavernous cathedral space", "colossal stone abbey reverb", "endless soaring cathedral wash", "enormous resonant cathedral"),
    "stadium_arena": ("enormous open-air stadium arena", "distant PA arena rock echoes", "massive concert stadium wash", "booming arena crowd space"),
    "dark_ambient": ("dark cavernous ambient wash", "brooding shadowy deep reverb", "murky slow ambient drift", "haunting dark atmospheric space"),
    "dark_ambient_wash": ("deep dark ambient reverb wash", "somber moody atmospheric haze", "subterranean dark ambient tail", "vast shadowy ambient cavern"),
    "dreamy_shoegaze": ("dreamy washed-out shoegaze wall", "hazy swirling indie shoegaze guitar", "lush blurred shoegaze reverb", "floating dreamy shoegaze wash"),
    "ethereal_shimmer": ("ethereal heavenly shimmer reverb", "angelic glistening sky-high wash", "bright celestial ambient cloud", "floating crystalline shimmer"),
    "ambient_swell": ("slow blooming ambient swell", "endless drifting atmospheric clouds", "evolving spacious ambient echoes", "oceanic lush ambient bloom"),
    "cinematic_trailer": ("epic booming cinematic trailer", "massive blockbuster movie impact", "huge dramatic film-score space", "giant theatrical trailer punch"),
    "arcade_8bit": ("8-bit arcade video game bitcrusher", "retro chiptune arcade crunch", "crunchy NES arcade game DAC", "pixelated 8-bit sample-rate crush"),
    "lofi_dac_12bit": ("vintage 12-bit lo-fi sampler DAC", "gritty early digital converter warmth", "dusty 12-bit hip-hop drum sampler", "classic lo-fi digital bit reduction"),
    "crushed_sampler": ("heavily downsampled gritty sampler", "crunchy aliased drum machine crush", "low sample-rate digital crunch", "dirty crushed vintage sampler"),
    "aliased_chiptune": ("harsh aliased 4-bit chiptune", "metallic ringing sample-rate aliasing", "raw retro GameBoy bitcrush", "extreme quantized chiptune buzz"),
    "jittery_glitch_crush": ("glitchy clock-jitter bitcrusher", "broken digital stream glitch crunch", "unstable corrupted DAC bitcrush", "chaotic jittered digital crush"),
    "warm_mpc_crunch": ("warm chunky 12-bit MPC crunch", "punchy vintage sampler grit", "subtle lo-fi digital drum warmth", "fat classic beat-machine DAC"),
    "vintage_amp_tremolo": ("classic vintage guitar amp tremolo", "warm pulsing optical tube tremolo", "smooth swaying retro tremolo", "gentle sinusoidal amp tremolo"),
    "rhythmic_stutter_chop": ("sharp rhythmic stutter chop tremolo", "hard-edged square-wave slicer chop", "staccato gated rhythmic stutter", "aggressive chopping tremolo slicer"),
    "helicopter_chop": ("fast helicopter rotor tremolo chop", "rapid spinning chopper stutter", "intense high-speed helicopter blades", "wild pulsing chopper tremolo"),
    "auto_pan_swirl": ("wide stereo auto-panning tremolo", "hypnotic left-right panning pulse", "bouncing stereo auto-pan swirl", "sweeping stereo ping-pong tremolo"),
    "trance_gate_pulse": ("tight rhythmic trance-gate chopper", "pumping electronic gated pulse", "hard square stereo trance gate", "pulsing gated synth tremolo"),
    "skewed_lopsided_trem": ("lopsided asymmetric pulsing tremolo", "off-kilter skewed rhythmic swell", "swinging uneven tremolo wave", "warped skewed amplitude pulse"),
    "metallic_bell_resonator": ("ringing metallic bell resonator", "shimmering bronze chime modal ring", "struck metallic bell overtones", "bright clanging bell resonance"),
    "hollow_pipe_resonator": ("hollow resonant metal pipe tunnel", "ringing hollow tube resonator", "echoing steel culvert pipe resonance", "dark hollow harmonic pipe body"),
    "vocal_formant_filter": ("talking vocal formant resonator", "vowel-like resonant formant filter", "throat-like singing formant tone", "expressive vocal formant resonance"),
    "sympathetic_string_drone": ("sympathetic resonating string drone", "vibrating harmonic sitar-like strings", "lush tuned string chamber resonance", "ringing acoustic string harmonics"),
    "tubular_chime_ring": ("crystalline tubular chime resonance", "high shimmering metallic wind chimes", "ethereal resonant bell chimes", "bright ringing chime overtones"),
    "resonant_glass_body": ("fragile ringing glass bowl resonator", "crystalline resonant wineglass shimmer", "bright hollow glass resonance", "delicate shimmering glass overtones"),
    "alien_sci_fi_shifter": ("alien sci-fi frequency shifter", "extraterrestrial robotic ring-like shift", "weird outer-space UFO frequency shift", "eerie sci-fi alien voice shifter"),
    "bode_shimmer_shift": ("celestial Bode shimmer frequency shift", "lush upward frequency-shifted shimmer", "cosmic shimmering Bode space", "gleaming frequency-shifted halo"),
    "barber_pole_spiral": ("endless rising barber-pole frequency spiral", "hypnotic feedback Bode spiral", "psychedelic swirling barber-pole shift", "infinite spiraling frequency shifter"),
    "metallic_ring_detune": ("inharmonic metallic frequency detune", "clanging downward ring-shifted metal", "clangorous Bode frequency-shifted grit", "dark inharmonic metallic shifter"),
    "sub_octave_darken_shift": ("dark downward monster frequency shift", "ominous lowered sub-harmonic shift", "deep menacing downward frequency shifter", "gloomy pitch-shifted dark shadow"),
    "ethereal_upward_drift": ("dreamy upward drifting frequency shift", "floating ghostly frequency-shifted cloud", "slow rising ethereal Bode drift", "spacey shimmering upward shift"),
    "reverb_into_fuzz": ("blown-out reverb slammed into heavy fuzz", "massive shoegaze reverb feeding distortion", "explosive distorted wall-of-sound reverb", "saturated feedback reverb crush"),
    "crushed_bell_alien": ("bitcrushed metallic bell alien transmission", "cybernetic 8-bit resonant alien chime", "sci-fi crushed bell frequency shifter", "glitchy alien metallic beacon"),
    "stutter_dub_cavern": ("chopped rhythmic tremolo into dub cavern", "stuttering helicopter dub echo wash", "gated rhythmic pulse with cavernous dub delay", "slicer tremolo feeding dub echoes"),
    "haunted_melting_tape": ("haunted melting pitch-warped horror tape", "ghostly detuned melting cassette nightmare", "eerie warped frequency-shifted haunted reverb", "surreal melting surrealist tape decay"),
    "dual_resonator_chord": ("layered dual metallic and string resonators", "complex two-resonator harmonic bell chord", "stacked twin modal resonators in space", "rich double resonator ringing chord"),
    "dual_delay_polyrhythm": ("polyrhythmic twin delays with stereo chop", "cascading double echo and rhythmic tremolo", "interlocking dual stereo delays", "complex bouncing double-delay groove"),
    "reverb_into_bitcrusher": ("cathedral reverb degraded through 8-bit crusher", "ghostly crushed digital reverb tail", "lo-fi pixelated wash of bitcrushed reverb", "broken digital cathedral tail"),
    "shifter_into_resonator_cavern": ("alien frequency shifter inside metallic bell tunnel", "cosmic Bode shimmer ringing through steel cavern", "sci-fi shifted echoes in resonant metal hall", "otherworldly metallic tunnel resonance"),
    "chopped_fuzz_radio": ("stuttering bitcrushed fuzz megaphone radio", "glitchy chopped lo-fi distorted broadcast", "broken rhythmic radio transmission fuzz", "staccato crushed distortion radio"),
    "dual_shifter_vortex": ("counter-rotating twin frequency-shifter vortex", "psychedelic dual Bode stereo spiral", "swirling double frequency-shifted cyclone", "hypnotic twin-shifter cosmic wash"),
}

HELD_OUT_STUDIO_OOD_CONCEPTS: Dict[str, Dict[str, Any]] = {
    "shortwave_concrete_hallway": {
        "chain": [
            _slot("saturation", {"drive_db": 17.0, "topology": 0.68, "asymmetry": 0.16, "tone_hz": 2900.0, "grit": 0.28, "hiss": 0.42, "mix": 0.80}),
            _slot("filter", {"hpf_freq_hz": 540.0, "hpf_q": 1.6, "lpf_freq_hz": 2500.0, "lpf_q": 1.7}),
            _slot("modulation", {"base_delay_ms": 6.5, "rate_hz": 0.85, "depth_cents": 15.0, "drift": 0.85, "stereo_phase": 0.25, "mix": 0.58}),
            _slot("delay", {"time_ms": 74.0, "feedback": 0.34, "ping_pong": 0.38, "damping_hz": 4400.0, "highpass_hz": 320.0, "mix": 0.28}),
            _slot("reverb", {"predelay_ms": 15.0, "size": 0.50, "decay_s": 1.75, "damping": 0.26, "width": 0.72, "mix": 0.46}),
        ],
        "prompts": (
            "a 1970s shortwave radio down a concrete hallway with subtle tape warble",
            "vintage shortwave receiver echoing through a concrete corridor with pitch drift",
            "hissy shortwave broadcast in a reflective concrete hallway",
        ),
    },
    "dreamy_cathedral_fuzz": {
        "chain": [
            _slot("saturation", {"drive_db": 26.0, "topology": 0.88, "asymmetry": -0.20, "tone_hz": 4800.0, "grit": 0.22, "hiss": 0.08, "mix": 0.84}),
            _slot("modulation", {"base_delay_ms": 13.0, "rate_hz": 0.48, "depth_cents": 26.0, "drift": 0.45, "stereo_phase": 0.90, "mix": 0.58}),
            _slot("reverb", {"predelay_ms": 48.0, "size": 0.96, "decay_s": 4.3, "damping": 0.62, "width": 0.98, "mix": 0.66}),
        ],
        "prompts": (
            "warm dreamy shoegaze fuzz inside a huge dark cathedral",
            "fuzzy dreamy chorus washed out in an enormous dark cathedral",
            "hazy fuzz distortion swimming in cavernous cathedral reverb",
        ),
    },
    "vintage_vinyl_slapback": {
        "chain": [
            _slot("filter", {"hpf_freq_hz": 75.0, "hpf_q": 0.75, "lpf_freq_hz": 8600.0, "lpf_q": 0.85}),
            _slot("saturation", {"drive_db": 10.5, "topology": 0.38, "asymmetry": 0.08, "tone_hz": 8200.0, "grit": 0.12, "hiss": 0.40, "mix": 0.72}),
            _slot("modulation", {"base_delay_ms": 6.0, "rate_hz": 0.62, "depth_cents": 10.0, "drift": 0.80, "stereo_phase": 0.22, "mix": 0.55}),
            _slot("delay", {"time_ms": 96.0, "feedback": 0.16, "ping_pong": 0.22, "damping_hz": 4200.0, "highpass_hz": 260.0, "mix": 0.40}),
        ],
        "prompts": (
            "dusty vintage vinyl record with warm rockabilly slapback echo",
            "old crackly vinyl warmth paired with a short tape slapback",
            "nostalgic LP record texture and crisp retro slapback delay",
        ),
    },
    "underwater_ping_pong": {
        "chain": [
            _slot("filter", {"hpf_freq_hz": 32.0, "hpf_q": 0.7071, "lpf_freq_hz": 560.0, "lpf_q": 1.3}),
            _slot("modulation", {"base_delay_ms": 11.5, "rate_hz": 0.38, "depth_cents": 22.0, "drift": 0.65, "stereo_phase": 0.78, "mix": 0.58}),
            _slot("delay", {"time_ms": 390.0, "feedback": 0.58, "ping_pong": 0.94, "damping_hz": 1400.0, "highpass_hz": 120.0, "mix": 0.44}),
            _slot("reverb", {"predelay_ms": 18.0, "size": 0.68, "decay_s": 2.4, "damping": 0.90, "width": 0.85, "mix": 0.46}),
        ],
        "prompts": (
            "submerged underwater tone with slow stereo ping-pong echoes",
            "deep muffled aquatic filter bouncing left and right with delay",
            "listening underwater with hypnotic ping-pong delay tails",
        ),
    },
    "megaphone_dub_delay": {
        "chain": [
            _slot("saturation", {"drive_db": 24.0, "topology": 0.84, "asymmetry": 0.24, "tone_hz": 3600.0, "grit": 0.26, "hiss": 0.14, "mix": 0.88}),
            _slot("filter", {"hpf_freq_hz": 680.0, "hpf_q": 1.7, "lpf_freq_hz": 2500.0, "lpf_q": 1.8}),
            _slot("delay", {"time_ms": 340.0, "feedback": 0.68, "ping_pong": 0.76, "damping_hz": 2200.0, "highpass_hz": 380.0, "mix": 0.48}),
            _slot("reverb", {"predelay_ms": 22.0, "size": 0.46, "decay_s": 1.5, "damping": 0.52, "width": 0.76, "mix": 0.28}),
        ],
        "prompts": (
            "distorted bullhorn megaphone feeding into regenerating dub tape echo",
            "raspy megaphone voice with dark dub reggae tape echoes",
            "clipped street megaphone through feedback dub delay",
        ),
    },
    "cassette_jazz_club": {
        "chain": [
            _slot("filter", {"hpf_freq_hz": 85.0, "hpf_q": 0.75, "lpf_freq_hz": 6800.0, "lpf_q": 0.88}),
            _slot("saturation", {"drive_db": 11.5, "topology": 0.46, "asymmetry": 0.08, "tone_hz": 6800.0, "grit": 0.06, "hiss": 0.36, "mix": 0.76}),
            _slot("modulation", {"base_delay_ms": 7.5, "rate_hz": 1.25, "depth_cents": 18.0, "drift": 0.84, "stereo_phase": 0.28, "mix": 0.76}),
            _slot("reverb", {"predelay_ms": 12.0, "size": 0.34, "decay_s": 0.76, "damping": 0.58, "width": 0.74, "mix": 0.34}),
        ],
        "prompts": (
            "worn cassette hiss recorded live in a warm intimate jazz club",
            "warbly analog cassette tape inside a smoky wooden jazz lounge",
            "hissy vintage cassette with cozy small jazz room ambience",
        ),
    },
}

HELD_OUT_CREATIVE_OOD_CONCEPTS: Dict[str, Dict[str, Any]] = {
    "ood_arcade_tunnel": {
        "chain": [
            _slot("bitcrusher", {"bit_depth": 4.8, "downsample": 12.0, "jitter": 0.18, "tone_hz": 8600.0, "mix": 0.86}),
            _slot("resonator", {"root_hz": 260.0, "character": 0.85, "decay": 0.78, "brightness": 0.72, "stereo_spread": 0.65, "mix": 0.58}),
            _slot("reverb", {"predelay_ms": 22.0, "size": 0.74, "decay_s": 2.6, "damping": 0.32, "width": 0.90, "mix": 0.44}),
        ],
        "prompts": (
            "8-bit retro arcade sound echoing inside a metallic bell tunnel",
            "pixelated chiptune bitcrush ringing in a metallic resonant cavern",
            "crushed video game audio bouncing down a resonant steel corridor",
        ),
    },
    "ood_alien_chopper": {
        "chain": [
            _slot("tremolo", {"rate_hz": 11.0, "depth": 0.90, "shape": 0.85, "stereo_phase": 140.0, "symmetry": 0.44}),
            _slot("shifter", {"shift_hz": 155.0, "stereo_offset": 16.0, "feedback": 0.45, "tone_hz": 9800.0, "mix": 0.72}),
            _slot("delay", {"time_ms": 290.0, "feedback": 0.48, "ping_pong": 0.88, "damping_hz": 5200.0, "highpass_hz": 260.0, "mix": 0.36}),
        ],
        "prompts": (
            "stuttering helicopter tremolo with alien sci-fi frequency shifter echoes",
            "chopped rhythmic slicer feeding extraterrestrial Bode shifter delay",
            "gated stereo stutter with warped UFO frequency shift",
        ),
    },
    "ood_melting_cathedral": {
        "chain": [
            _slot("reverb", {"predelay_ms": 36.0, "size": 0.92, "decay_s": 4.0, "damping": 0.48, "width": 0.96, "mix": 0.62}),
            _slot("saturation", {"drive_db": 22.0, "topology": 0.82, "asymmetry": -0.18, "tone_hz": 5600.0, "grit": 0.22, "hiss": 0.14, "mix": 0.78}),
            _slot("shifter", {"shift_hz": -42.0, "stereo_offset": 18.0, "feedback": 0.46, "tone_hz": 6400.0, "mix": 0.56}),
        ],
        "prompts": (
            "haunted cathedral reverb melting through heavy fuzz and downward frequency shift",
            "distorted cavernous church wash warped by eerie Bode shifter",
            "blown-out fuzzy cathedral tail spiraling downward like melting tape",
        ),
    },
    "ood_formant_dub_chop": {
        "chain": [
            _slot("resonator", {"root_hz": 230.0, "character": 0.50, "decay": 0.64, "brightness": 0.60, "stereo_spread": 0.45, "mix": 0.74}),
            _slot("tremolo", {"rate_hz": 6.5, "depth": 0.84, "shape": 0.72, "stereo_phase": 160.0, "symmetry": 0.48}),
            _slot("delay", {"time_ms": 350.0, "feedback": 0.62, "ping_pong": 0.82, "damping_hz": 2800.0, "highpass_hz": 260.0, "mix": 0.44}),
        ],
        "prompts": (
            "talking vocal formant resonator chopped by stereo tremolo into dub echo",
            "vowel resonant filter with rhythmic auto-pan stutter and reggae delay",
            "singing formant resonance pulsing through regenerating stereo echoes",
        ),
    },
    "ood_dual_bell_shimmer": {
        "chain": [
            _slot("resonator", {"root_hz": 180.0, "character": 0.30, "decay": 0.76, "brightness": 0.55, "stereo_spread": 0.50, "mix": 0.52}, instance_num=1),
            _slot("resonator", {"root_hz": 410.0, "character": 0.94, "decay": 0.84, "brightness": 0.82, "stereo_spread": 0.78, "mix": 0.50}, instance_num=2),
            _slot("shifter", {"shift_hz": 115.0, "stereo_offset": 12.0, "feedback": 0.38, "tone_hz": 12500.0, "mix": 0.52}),
            _slot("reverb", {"predelay_ms": 30.0, "size": 0.85, "decay_s": 3.5, "damping": 0.22, "width": 0.96, "mix": 0.48}),
        ],
        "prompts": (
            "dual layered bell resonators with celestial Bode shimmer reverb",
            "stacked harmonic chimes ringing into upward frequency-shifted space",
            "two tuned metallic resonators floating in bright cosmic shimmer",
        ),
    },
    "ood_glitch_cassette_shift": {
        "chain": [
            _slot("bitcrusher", {"bit_depth": 5.5, "downsample": 15.0, "jitter": 0.68, "tone_hz": 6600.0, "mix": 0.80}),
            _slot("modulation", {"base_delay_ms": 8.5, "rate_hz": 1.30, "depth_cents": 26.0, "drift": 0.88, "stereo_phase": 0.55, "mix": 0.72}),
            _slot("shifter", {"shift_hz": 68.0, "stereo_offset": -14.0, "feedback": 0.36, "tone_hz": 7800.0, "mix": 0.58}),
        ],
        "prompts": (
            "jittery glitch bitcrushed cassette warble with eerie sci-fi frequency shift",
            "corrupted digital tape drift warped by alien Bode shifter",
            "broken lo-fi DAC sample-rate crush with melting warble and shift",
        ),
    },
}

HELD_OUT_OOD_CONCEPTS: Dict[str, Dict[str, Any]] = {
    **HELD_OUT_STUDIO_OOD_CONCEPTS,
    **HELD_OUT_CREATIVE_OOD_CONCEPTS,
}

TRAIN_TEMPLATES: Tuple[str, ...] = (
    "{mod}{phrase}",
    "make this sound like {mod}{phrase}",
    "give it {mod}{phrase} character",
    "transform into {mod}{phrase}",
    "{mod}{phrase} tone",
    "shape the audio with {mod}{phrase}",
    "warm studio take with {mod}{phrase}",
    "apply {mod}{phrase} processing",
)

VAL_TEMPLATES: Tuple[str, ...] = (
    "turn this into {mod}{phrase}",
    "dial in {mod}{phrase} vibe",
    "process for {mod}{phrase} feel",
)

TEST_TEMPLATES: Tuple[str, ...] = (
    "re-imagine this audio as {mod}{phrase}",
    "craft {mod}{phrase} aesthetic",
    "I want {mod}{phrase} sound design",
)

INTENSITY_MODIFIERS: Tuple[Tuple[str, float, float], ...] = (
    ("", 0.85, 1.0),
    ("a touch of ", 0.35, 0.55),
    ("subtle ", 0.40, 0.62),
    ("gentle ", 0.45, 0.68),
    ("moderate ", 0.72, 0.90),
    ("rich ", 0.85, 1.0),
    ("heavy ", 0.92, 1.0),
    ("drenched in ", 0.95, 1.0),
    ("like a ", 0.82, 1.0),
)

COMPOSITION_CONNECTORS_TRAIN: Tuple[str, ...] = (
    "{a} with {b}",
    "{a} inside {b}",
    "{a} and {b}",
    "{a} feeding into {b}",
)

COMPOSITION_CONNECTORS_VAL: Tuple[str, ...] = (
    "{a} layered over {b}",
    "{a} paired with {b}",
)

COMPOSITION_CONNECTORS_TEST: Tuple[str, ...] = (
    "{a} blended into {b}",
    "{a} combined with {b}",
)

CANONICAL_SIGNAL_ORDER: Dict[str, int] = {
    "filter": 0,
    "eq": 1,
    "bitcrusher": 2,
    "saturation": 3,
    "compressor": 4,
    "resonator": 5,
    "tremolo": 6,
    "modulation": 7,
    "shifter": 8,
    "delay": 9,
    "reverb": 10,
}

COMPATIBLE_PAIR_FAMILIES: Tuple[Tuple[str, str], ...] = (
    ("lofi_band", "reverb_small"),
    ("lofi_band", "delay"),
    ("lofi_tape", "reverb_small"),
    ("lofi_tape", "reverb_large"),
    ("lofi_tape", "delay"),
    ("drive_warm", "reverb_small"),
    ("drive_warm", "reverb_large"),
    ("drive_warm", "delay"),
    ("drive_warm", "modulation"),
    ("drive_heavy", "delay"),
    ("drive_heavy", "reverb_small"),
    ("drive_heavy", "reverb_large"),
    ("drive_heavy", "modulation"),
    ("tone_bright", "reverb_large"),
    ("tone_bright", "modulation"),
    ("tone_bright", "delay"),
    ("tone_dark", "reverb_large"),
    ("tone_dark", "delay"),
    ("tone_dark", "modulation"),
    ("tone_shape", "reverb_small"),
    ("tone_shape", "delay"),
    ("dynamics", "reverb_small"),
    ("dynamics", "reverb_large"),
    ("dynamics", "delay"),
    ("modulation", "reverb_large"),
    ("modulation", "delay"),
)

CREATIVE_PAIR_FAMILIES: Tuple[Tuple[str, str], ...] = (
    ("bitcrusher", "reverb_large"),
    ("bitcrusher", "reverb_small"),
    ("bitcrusher", "delay"),
    ("bitcrusher", "resonator"),
    ("bitcrusher", "tremolo"),
    ("bitcrusher", "shifter"),
    ("bitcrusher", "drive_heavy"),
    ("bitcrusher", "lofi_tape"),
    ("tremolo", "delay"),
    ("tremolo", "reverb_large"),
    ("tremolo", "reverb_small"),
    ("tremolo", "drive_warm"),
    ("tremolo", "drive_heavy"),
    ("tremolo", "resonator"),
    ("tremolo", "shifter"),
    ("tremolo", "modulation"),
    ("resonator", "reverb_large"),
    ("resonator", "delay"),
    ("resonator", "shifter"),
    ("resonator", "drive_heavy"),
    ("resonator", "modulation"),
    ("resonator", "tone_dark"),
    ("resonator", "resonator"),
    ("shifter", "reverb_large"),
    ("shifter", "delay"),
    ("shifter", "modulation"),
    ("shifter", "drive_heavy"),
    ("shifter", "lofi_tape"),
    ("shifter", "shifter"),
    ("creative_weird", "reverb_large"),
    ("creative_weird", "delay"),
    ("creative_weird", "tremolo"),
    ("creative_weird", "bitcrusher"),
)


def _concepts_by_family() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for name in ALL_CONCEPTS:
        fam = CONCEPT_FAMILIES.get(name, "other")
        out.setdefault(fam, []).append(name)
    return out


CONCEPTS_BY_FAMILY: Dict[str, List[str]] = _concepts_by_family()


def jitter_chain(
    chain: Sequence[Mapping[str, Any]],
    rng: random.Random,
    amount_range: Tuple[float, float] = (0.75, 1.0),
    jitter_scale: float = 0.10,
) -> List[Dict[str, Any]]:
    if not chain:
        return []
    amt = rng.uniform(amount_range[0], amount_range[1])
    morphed = apply_amount_morph(chain, amt)
    out: List[Dict[str, Any]] = []
    for item in morphed:
        eff = item["effect_type"]
        specs = PARAM_SPECS[eff]
        params = dict(item["parameters"])
        for pname, spec in specs.items():
            lo = float(spec["min"])
            hi = float(spec["max"])
            val = float(params[pname])
            if eff == "eq" and pname.endswith("_gain_db") and abs(val) < 0.05:
                continue
            if eff == "eq" and (pname.endswith("_cutoff_freq") or pname.endswith("_q_factor")):
                prefix = pname.replace("_cutoff_freq", "").replace("_q_factor", "")
                if abs(float(params.get(prefix + "_gain_db", 0.0))) < 0.05:
                    continue
            if spec["scale"] == "log":
                log_lo = math.log(max(lo, 1e-9))
                log_hi = math.log(max(hi, 1e-9))
                u = (math.log(max(val, 1e-9)) - log_lo) / (log_hi - log_lo)
                u = max(0.0, min(1.0, u + rng.gauss(0.0, jitter_scale)))
                params[pname] = math.exp(log_lo + u * (log_hi - log_lo))
            else:
                u = (val - lo) / (hi - lo)
                u = max(0.0, min(1.0, u + rng.gauss(0.0, jitter_scale)))
                params[pname] = lo + u * (hi - lo)
        if eff == "filter":
            hpf = params["hpf_freq_hz"]
            lpf = params["lpf_freq_hz"]
            if lpf < hpf * 1.3:
                params["lpf_freq_hz"] = min(20000.0, max(300.0, hpf * 1.45))
        out.append(
            {
                "instance_id": item["instance_id"],
                "effect_type": eff,
                "parameters": params,
            }
        )
    return normalize_chain_params(out)


def merge_chains(
    chain_a: Sequence[Mapping[str, Any]],
    chain_b: Sequence[Mapping[str, Any]],
    rng: random.Random,
    allow_unconventional: bool = False,
) -> List[Dict[str, Any]]:
    if allow_unconventional and rng.random() < 0.35:
        combined: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        raw_seq = list(chain_a) + list(chain_b)
        if rng.random() < 0.30:
            raw_seq = list(chain_b) + list(chain_a)
        for item in raw_seq:
            eff = item["effect_type"]
            c = counts.get(eff, 0) + 1
            if c > 2:
                continue
            counts[eff] = c
            params = dict(item["parameters"])
            if eff == "filter" and params["lpf_freq_hz"] < params["hpf_freq_hz"] * 1.35:
                params["lpf_freq_hz"] = min(20000.0, max(300.0, params["hpf_freq_hz"] * 1.5))
            combined.append(
                {
                    "instance_id": "%s-%d" % (eff, c),
                    "effect_type": eff,
                    "parameters": params,
                }
            )
            if len(combined) >= 6:
                break
        return normalize_chain_params(combined)

    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for item in list(chain_a) + list(chain_b):
        eff = item["effect_type"]
        if eff not in by_type:
            by_type[eff] = [{"effect_type": eff, "parameters": dict(item["parameters"])}]
        elif allow_unconventional and len(by_type[eff]) < 2 and eff in ("resonator", "delay", "shifter", "filter", "saturation") and rng.random() < 0.55:
            by_type[eff].append({"effect_type": eff, "parameters": dict(item["parameters"])})
        else:
            existing = by_type[eff][0]["parameters"]
            incoming = item["parameters"]
            merged: Dict[str, float] = {}
            for pname, spec in PARAM_SPECS[eff].items():
                v1 = float(existing[pname])
                v2 = float(incoming[pname])
                if eff == "eq" and pname.endswith("_gain_db"):
                    merged[pname] = max(-14.0, min(14.0, 0.65 * v1 + 0.65 * v2))
                elif eff == "filter" and pname == "hpf_freq_hz":
                    merged[pname] = max(v1, v2)
                elif eff == "filter" and pname == "lpf_freq_hz":
                    merged[pname] = min(v1, v2)
                else:
                    merged[pname] = 0.5 * (v1 + v2)
            by_type[eff][0]["parameters"] = merged

    ordered_types = sorted(by_type.keys(), key=lambda t: CANONICAL_SIGNAL_ORDER[t])
    if rng.random() < 0.12 and "saturation" in ordered_types and "filter" in ordered_types:
        i_s = ordered_types.index("saturation")
        i_f = ordered_types.index("filter")
        ordered_types[i_s], ordered_types[i_f] = ordered_types[i_f], ordered_types[i_s]
    if allow_unconventional and rng.random() < 0.25 and "reverb" in ordered_types:
        i_r = ordered_types.index("reverb")
        swap_targets = [t for t in ("saturation", "bitcrusher", "tremolo", "shifter") if t in ordered_types]
        if swap_targets:
            i_t = ordered_types.index(rng.choice(swap_targets))
            ordered_types[i_r], ordered_types[i_t] = ordered_types[i_t], ordered_types[i_r]

    slots: List[Dict[str, Any]] = []
    for eff in ordered_types:
        for occ_i, entry in enumerate(by_type[eff]):
            if len(slots) >= 6:
                break
            params = entry["parameters"]
            if eff == "filter" and params["lpf_freq_hz"] < params["hpf_freq_hz"] * 1.35:
                params["lpf_freq_hz"] = min(20000.0, max(300.0, params["hpf_freq_hz"] * 1.5))
            slots.append(
                {
                    "instance_id": "%s-%d" % (eff, occ_i + 1),
                    "effect_type": eff,
                    "parameters": params,
                }
            )
    return normalize_chain_params(slots)


def format_concept_prompt(
    concept_name: str,
    split: str,
    rng: random.Random,
    allow_modifier: bool = True,
) -> Tuple[str, Tuple[float, float]]:
    phrases = CONCEPT_PHRASES[concept_name]
    phrase = rng.choice(phrases)
    if split == "train":
        tmpl = rng.choice(TRAIN_TEMPLATES)
    elif split == "val":
        tmpl = rng.choice(VAL_TEMPLATES)
    else:
        tmpl = rng.choice(TEST_TEMPLATES)
    if concept_name == "clean_transparent" or not allow_modifier:
        mod = ""
        amt_range = (0.95, 1.0)
    else:
        mod, lo, hi = rng.choice(INTENSITY_MODIFIERS)
        amt_range = (lo, hi)
    text = tmpl.format(mod=mod, phrase=phrase).strip()
    return text, amt_range


def sample_single_concept(split: str, rng: random.Random) -> Tuple[str, str, List[Dict[str, Any]]]:
    concept_name = rng.choice(list(ALL_CONCEPTS.keys()))
    prompt, amt_range = format_concept_prompt(concept_name, split, rng, allow_modifier=True)
    base = ALL_CONCEPTS[concept_name]
    chain = jitter_chain(base, rng, amount_range=amt_range, jitter_scale=0.09)
    return concept_name, prompt, chain


def sample_compound_concept(split: str, rng: random.Random) -> Tuple[str, str, List[Dict[str, Any]]]:
    fam_a, fam_b = rng.choice(COMPATIBLE_PAIR_FAMILIES)
    c_a = rng.choice(CONCEPTS_BY_FAMILY[fam_a])
    c_b = rng.choice(CONCEPTS_BY_FAMILY[fam_b])
    chain_a = jitter_chain(ALL_CONCEPTS[c_a], rng, amount_range=(0.75, 1.0), jitter_scale=0.08)
    chain_b = jitter_chain(ALL_CONCEPTS[c_b], rng, amount_range=(0.65, 1.0), jitter_scale=0.08)
    merged = merge_chains(chain_a, chain_b, rng)
    p_a = rng.choice(CONCEPT_PHRASES[c_a])
    p_b = rng.choice(CONCEPT_PHRASES[c_b])
    if split == "train":
        conn = rng.choice(COMPOSITION_CONNECTORS_TRAIN)
    elif split == "val":
        conn = rng.choice(COMPOSITION_CONNECTORS_VAL)
    else:
        conn = rng.choice(COMPOSITION_CONNECTORS_TEST)
    prompt = conn.format(a=p_a, b=p_b)
    if rng.random() < 0.25:
        extra_fam = rng.choice(["dynamics", "tone_bright", "tone_dark", "modulation"])
        if extra_fam not in (fam_a, fam_b):
            c_c = rng.choice(CONCEPTS_BY_FAMILY[extra_fam])
            chain_c = jitter_chain(ALL_CONCEPTS[c_c], rng, amount_range=(0.55, 0.85), jitter_scale=0.07)
            merged = merge_chains(merged, chain_c, rng)
            p_c = rng.choice(CONCEPT_PHRASES[c_c])
            prompt = "%s plus %s" % (prompt, p_c)
            return "%s+%s+%s" % (c_a, c_b, c_c), prompt, merged
    return "%s+%s" % (c_a, c_b), prompt, merged


CREATIVE_CONCEPT_NAMES: Tuple[str, ...] = tuple(
    name for name in ALL_CONCEPTS if CONCEPT_FAMILIES.get(name) in CREATIVE_FAMILIES
)


def sample_creative_single_concept(split: str, rng: random.Random) -> Tuple[str, str, List[Dict[str, Any]]]:
    concept_name = rng.choice(CREATIVE_CONCEPT_NAMES)
    prompt, amt_range = format_concept_prompt(concept_name, split, rng, allow_modifier=True)
    base = ALL_CONCEPTS[concept_name]
    chain = jitter_chain(base, rng, amount_range=amt_range, jitter_scale=0.10)
    return concept_name, prompt, chain


def sample_creative_compound_concept(split: str, rng: random.Random) -> Tuple[str, str, List[Dict[str, Any]]]:
    fam_a, fam_b = rng.choice(CREATIVE_PAIR_FAMILIES)
    c_a = rng.choice(CONCEPTS_BY_FAMILY[fam_a])
    c_b = rng.choice(CONCEPTS_BY_FAMILY[fam_b])
    if c_a == c_b and len(CONCEPTS_BY_FAMILY[fam_b]) > 1:
        c_b = rng.choice([x for x in CONCEPTS_BY_FAMILY[fam_b] if x != c_a])
    chain_a = jitter_chain(ALL_CONCEPTS[c_a], rng, amount_range=(0.72, 1.0), jitter_scale=0.09)
    chain_b = jitter_chain(ALL_CONCEPTS[c_b], rng, amount_range=(0.68, 1.0), jitter_scale=0.09)
    merged = merge_chains(chain_a, chain_b, rng, allow_unconventional=True)
    p_a = rng.choice(CONCEPT_PHRASES[c_a])
    p_b = rng.choice(CONCEPT_PHRASES[c_b])
    if split == "train":
        conn = rng.choice(COMPOSITION_CONNECTORS_TRAIN)
    elif split == "val":
        conn = rng.choice(COMPOSITION_CONNECTORS_VAL)
    else:
        conn = rng.choice(COMPOSITION_CONNECTORS_TEST)
    prompt = conn.format(a=p_a, b=p_b)
    if rng.random() < 0.28:
        extra_fam = rng.choice(["bitcrusher", "tremolo", "resonator", "shifter", "reverb_large", "delay", "drive_heavy"])
        if extra_fam not in (fam_a, fam_b):
            c_c = rng.choice(CONCEPTS_BY_FAMILY[extra_fam])
            chain_c = jitter_chain(ALL_CONCEPTS[c_c], rng, amount_range=(0.55, 0.85), jitter_scale=0.08)
            merged = merge_chains(merged, chain_c, rng, allow_unconventional=True)
            p_c = rng.choice(CONCEPT_PHRASES[c_c])
            prompt = "%s plus %s" % (prompt, p_c)
            return "%s+%s+%s" % (c_a, c_b, c_c), prompt, merged
    return "%s+%s" % (c_a, c_b), prompt, merged


def build_hard_negative_chain(
    pos_chain: Sequence[Mapping[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    mode = rng.random()
    if not pos_chain:
        alt_name = rng.choice(["telephone", "huge_cathedral", "fuzzy_garage", "underwater", "dub_tape_echo"])
        return jitter_chain(ALL_CONCEPTS[alt_name], rng, amount_range=(0.8, 1.0), jitter_scale=0.08)
    if mode < 0.22:
        return []
    if mode < 0.58:
        inv: List[Dict[str, Any]] = []
        for item in pos_chain:
            eff = item["effect_type"]
            p = dict(item["parameters"])
            if eff == "eq":
                for pname in list(p.keys()):
                    if pname.endswith("_gain_db"):
                        p[pname] = max(-14.0, min(14.0, -p[pname]))
            elif eff == "filter":
                hpf = p["hpf_freq_hz"]
                lpf = p["lpf_freq_hz"]
                if lpf < 3500.0:
                    p["hpf_freq_hz"] = 900.0
                    p["lpf_freq_hz"] = 19500.0
                elif hpf > 350.0:
                    p["hpf_freq_hz"] = 25.0
                    p["lpf_freq_hz"] = 900.0
                else:
                    p["hpf_freq_hz"] = 600.0
                    p["lpf_freq_hz"] = 2200.0
            elif eff == "saturation":
                if p["drive_db"] > 10.0 and p["mix"] > 0.3:
                    p["drive_db"] = 0.0
                    p["grit"] = 0.0
                    p["hiss"] = 0.0
                    p["mix"] = 0.0
                else:
                    p["drive_db"] = 28.0
                    p["topology"] = 0.9
                    p["mix"] = 0.9
            elif eff == "reverb":
                if p["mix"] > 0.35 and p["decay_s"] > 1.8:
                    p["size"] = 0.15
                    p["decay_s"] = 0.25
                    p["mix"] = 0.05
                else:
                    p["size"] = 0.96
                    p["decay_s"] = 4.2
                    p["damping"] = 1.0 - p["damping"]
                    p["mix"] = 0.65
            elif eff == "delay":
                if p["mix"] > 0.25:
                    p["mix"] = 0.0
                    p["feedback"] = 0.0
                else:
                    p["mix"] = 0.55
                    p["feedback"] = 0.68
            elif eff == "modulation":
                if p["mix"] > 0.25:
                    p["mix"] = 0.0
                    p["depth_cents"] = 0.0
                else:
                    p["mix"] = 0.80
                    p["depth_cents"] = 36.0
            elif eff == "compressor":
                if p["ratio"] > 4.0:
                    p["threshold_db"] = -4.0
                    p["ratio"] = 1.1
                    p["mix"] = 0.1
                else:
                    p["threshold_db"] = -34.0
                    p["ratio"] = 14.0
                    p["mix"] = 1.0
            elif eff == "bitcrusher":
                if p["mix"] > 0.25 and (p["bit_depth"] < 12.0 or p["downsample"] > 2.5):
                    p["bit_depth"] = 16.0
                    p["downsample"] = 1.0
                    p["jitter"] = 0.0
                    p["mix"] = 0.0
                else:
                    p["bit_depth"] = 4.0
                    p["downsample"] = 16.0
                    p["jitter"] = 0.35
                    p["mix"] = 0.90
            elif eff == "tremolo":
                if p["depth"] > 0.25:
                    p["depth"] = 0.0
                else:
                    p["rate_hz"] = 9.0
                    p["depth"] = 0.92
                    p["shape"] = 0.85
                    p["stereo_phase"] = 120.0
            elif eff == "resonator":
                if p["mix"] > 0.25:
                    p["mix"] = 0.0
                    p["decay"] = 0.05
                else:
                    p["root_hz"] = 330.0
                    p["character"] = 0.90
                    p["decay"] = 0.82
                    p["mix"] = 0.72
            elif eff == "shifter":
                if p["mix"] > 0.25 and abs(p["shift_hz"]) > 12.0:
                    if rng.random() < 0.55:
                        p["mix"] = 0.0
                        p["shift_hz"] = 0.0
                    else:
                        p["shift_hz"] = -p["shift_hz"]
                else:
                    p["shift_hz"] = 175.0
                    p["feedback"] = 0.45
                    p["mix"] = 0.75
            inv.append({"instance_id": item["instance_id"], "effect_type": eff, "parameters": p})
        return normalize_chain_params(inv)
    pos_effs = set(item["effect_type"] for item in pos_chain)
    candidates = [
        name for name, ch in ALL_CONCEPTS.items()
        if ch and not (set(it["effect_type"] for it in ch) == pos_effs)
    ]
    pick = rng.choice(candidates if candidates else list(ALL_CONCEPTS.keys()))
    return jitter_chain(ALL_CONCEPTS[pick], rng, amount_range=(0.75, 1.0), jitter_scale=0.08)


SOCIALFX_EQ_FREQS: Tuple[float, ...] = (
    20.0, 50.0, 83.0, 120.0, 161.0, 208.0, 259.0, 318.0, 383.0, 455.0,
    537.0, 628.0, 729.0, 843.0, 971.0, 1114.0, 1273.0, 1452.0, 1652.0, 1875.0,
    2126.0, 2406.0, 2719.0, 3070.0, 3462.0, 3901.0, 4392.0, 4941.0, 5556.0, 6244.0,
    7014.0, 7875.0, 8839.0, 9917.0, 11124.0, 12474.0, 13984.0, 15675.0, 17566.0, 19682.0,
)


def _mean_band_db(values: Sequence[float], f_lo: float, f_hi: float) -> float:
    picked = [values[i] for i, f in enumerate(SOCIALFX_EQ_FREQS) if f_lo <= f <= f_hi]
    if not picked:
        return 0.0
    return sum(picked) / len(picked)


def socialfx_row_to_chain(row: Mapping[str, Any]) -> List[Dict[str, Any]]:
    eff = row["effect_type"]
    vals = [float(x) for x in row["param_values"]]
    if eff == "eq" and len(vals) >= 40:
        scale_db = 4.2
        scaled = [max(-12.0, min(12.0, v * scale_db)) for v in vals[:40]]
        ls_g = _mean_band_db(scaled, 20.0, 180.0)
        b0_g = _mean_band_db(scaled, 180.0, 560.0)
        b1_g = _mean_band_db(scaled, 560.0, 1700.0)
        b2_g = _mean_band_db(scaled, 1700.0, 4600.0)
        b3_g = _mean_band_db(scaled, 4600.0, 9500.0)
        hs_g = _mean_band_db(scaled, 9500.0, 20000.0)
        chain: List[Dict[str, Any]] = []
        if ls_g < -7.5 and b0_g > -2.0:
            chain.append(_slot("filter", {"hpf_freq_hz": 220.0, "hpf_q": 0.8, "lpf_freq_hz": 20000.0, "lpf_q": 0.7071}))
        elif hs_g < -7.5 and b2_g > -2.0:
            chain.append(_slot("filter", {"hpf_freq_hz": 20.0, "hpf_q": 0.7071, "lpf_freq_hz": 4200.0, "lpf_q": 0.85}))
        chain.append(
            _slot(
                "eq",
                {
                    "low_shelf_cutoff_freq": 130.0,
                    "low_shelf_gain_db": max(-12.0, min(12.0, ls_g)),
                    "low_shelf_q_factor": 0.7071,
                    "band0_cutoff_freq": 320.0,
                    "band0_gain_db": max(-12.0, min(12.0, b0_g)),
                    "band0_q_factor": 1.0,
                    "band1_cutoff_freq": 1000.0,
                    "band1_gain_db": max(-12.0, min(12.0, b1_g)),
                    "band1_q_factor": 1.0,
                    "band2_cutoff_freq": 3000.0,
                    "band2_gain_db": max(-12.0, min(12.0, b2_g)),
                    "band2_q_factor": 1.0,
                    "band3_cutoff_freq": 7000.0,
                    "band3_gain_db": max(-12.0, min(12.0, b3_g)),
                    "band3_q_factor": 1.0,
                    "high_shelf_cutoff_freq": 10500.0,
                    "high_shelf_gain_db": max(-12.0, min(12.0, hs_g)),
                    "high_shelf_q_factor": 0.7071,
                },
            )
        )
        return normalize_chain_params(chain)

    if eff == "reverb" and len(vals) >= 5:
        delay_s = max(0.0, min(0.12, vals[0]))
        decay_raw = max(0.01, min(0.99, vals[1]))
        spread = max(-0.012, min(0.012, vals[2]))
        cutoff = max(120.0, min(20000.0, vals[3]))
        wet_gain = max(0.0, vals[4])

        predelay_ms = max(0.0, min(115.0, delay_s * 1000.0))
        size = max(0.12, min(0.98, 0.14 + 0.84 * (decay_raw ** 1.25)))
        decay_s_out = max(0.22, min(4.45, 0.22 + 4.23 * (decay_raw ** 2.3)))
        log_fc = (math.log(cutoff) - math.log(150.0)) / (math.log(18000.0) - math.log(150.0))
        damping = max(0.04, min(0.96, 1.0 - max(0.0, min(1.0, log_fc))))
        width = max(0.15, min(0.98, 0.55 + (spread / 0.012) * 0.40))
        mix = max(0.14, min(0.76, 0.16 + 0.56 * (math.log1p(wet_gain) / math.log1p(140.0))))
        return normalize_chain_params(
            [
                _slot(
                    "reverb",
                    {
                        "predelay_ms": predelay_ms,
                        "size": size,
                        "decay_s": decay_s_out,
                        "damping": damping,
                        "width": width,
                        "mix": mix,
                    },
                )
            ]
        )

    if eff == "comp" and len(vals) >= 5:
        thr_raw = max(-100.0, min(-20.0, vals[0]))
        ratio_raw = max(1.0, min(40.0, vals[1]))
        atk_raw = max(1.0, min(50.0, vals[2]))
        rel_raw = max(0.0001, min(0.06, vals[3]))
        knee_raw = max(0.0, min(1.0, vals[4]))

        threshold_db = -44.0 + ((thr_raw + 100.0) / 80.0) * 34.0
        ratio = max(1.2, min(18.0, 1.0 + (ratio_raw / 40.0) * 17.0))
        attack_ms = max(1.5, min(80.0, atk_raw * 1.8))
        release_ms = max(25.0, min(650.0, 25.0 + (rel_raw / 0.05) * 420.0))
        knee_db = max(1.0, min(12.0, 1.0 + knee_raw * 11.0))
        makeup_db = max(0.0, min(8.0, (-threshold_db - 12.0) * 0.18 * (1.0 - 1.0 / ratio)))
        return normalize_chain_params(
            [
                _slot(
                    "compressor",
                    {
                        "threshold_db": threshold_db,
                        "ratio": ratio,
                        "attack_ms": attack_ms,
                        "release_ms": release_ms,
                        "knee_db": knee_db,
                        "makeup_db": makeup_db,
                        "mix": 0.92,
                    },
                )
            ]
        )

    return []


def socialfx_clean_prompt(row: Mapping[str, Any], rng: random.Random) -> Tuple[str, Optional[str]]:
    raw_text = str(row.get("text", "")).replace(",", " ").replace("-", " ").strip()
    words = [w for w in raw_text.split() if len(w) > 1][:10]
    base_phrase = " ".join(words) if words else "processed audio"
    agreed = [str(x).replace("-", " ").strip() for x in row.get("agreed", []) if str(x).strip()]
    if agreed and rng.random() < 0.65:
        extra = rng.choice(agreed)
        if extra.lower() not in base_phrase.lower():
            base_phrase = "%s, %s" % (base_phrase, extra)
    eff = row["effect_type"]
    if eff == "reverb":
        prompt = "%s reverb space" % base_phrase if "reverb" not in base_phrase.lower() and "room" not in base_phrase.lower() else base_phrase
    elif eff == "eq":
        prompt = "%s tonal balance" % base_phrase
    else:
        prompt = "%s dynamics" % base_phrase
    didnotagree = [str(x).replace("-", " ").strip() for x in row.get("didnotagree", []) if str(x).strip()]
    neg_text = None
    if didnotagree:
        pick = rng.choice(didnotagree)
        neg_text = "%s %s" % (pick, "reverb space" if eff == "reverb" else "sound")
    return prompt, neg_text
