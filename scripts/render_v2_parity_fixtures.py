import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "inference" / "src"))

from semantifx_inference.dsp.chain import PARAM_SPECS, default_parameters, render_chain


SAMPLE_RATES = (44100, 48000, 96000)
EFFECT_TYPES = (
    "filter",
    "eq",
    "saturation",
    "compressor",
    "modulation",
    "delay",
    "reverb",
    "bitcrusher",
    "tremolo",
    "resonator",
    "shifter",
)


def make_stereo_music(sr: int, duration_s: float = 1.25) -> np.ndarray:
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)

    env1 = np.exp(-5.0 * np.mod(t, 0.35))
    env2 = np.exp(-12.0 * np.mod(t + 0.175, 0.35))
    body_l = (
        0.28 * np.sin(2.0 * math.pi * 110.0 * t)
        + 0.20 * np.sin(2.0 * math.pi * 220.5 * t + 0.3)
        + 0.14 * np.sin(2.0 * math.pi * 440.0 * t + 1.1)
        + 0.10 * np.sin(2.0 * math.pi * 1320.0 * t + 0.7)
        + 0.06 * np.sin(2.0 * math.pi * 4186.0 * t)
    ) * env1

    body_r = (
        0.26 * np.sin(2.0 * math.pi * 110.2 * t + 0.5)
        + 0.22 * np.sin(2.0 * math.pi * 277.18 * t + 0.9)
        + 0.15 * np.sin(2.0 * math.pi * 659.25 * t + 0.2)
        + 0.09 * np.sin(2.0 * math.pi * 1760.0 * t + 1.4)
        + 0.07 * np.sin(2.0 * math.pi * 5274.0 * t + 0.4)
    ) * env1

    rng = np.random.default_rng(12345 + sr)
    burst_l = rng.standard_normal(n) * 0.25 * env2
    burst_r = rng.standard_normal(n) * 0.25 * env2

    gate = np.where((t >= 0.05) & (t < duration_s - 0.15), 1.0, 0.0)
    left = np.clip((body_l + burst_l) * gate, -0.9, 0.9)
    right = np.clip((body_r + burst_r) * gate, -0.9, 0.9)
    return np.stack([left, right], axis=0).astype(np.float32)


def make_impulse(sr: int, duration_s: float = 0.6) -> np.ndarray:
    n = int(round(sr * duration_s))
    arr = np.zeros((2, n), dtype=np.float32)
    arr[0, 0] = 0.9
    arr[1, min(17, n - 1)] = -0.8
    if n > 100:
        arr[0, n - 10] = 0.7
        arr[1, n - 5] = -0.6
    return arr


def make_silence(sr: int, duration_s: float = 0.25) -> np.ndarray:
    n = int(round(sr * duration_s))
    return np.zeros((2, n), dtype=np.float32)


def sample_random_params(effect_type: str, rng: random.Random) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, spec in PARAM_SPECS[effect_type].items():
        lo = float(spec["min"])
        hi = float(spec["max"])
        if spec["scale"] == "log" and lo > 0.0:
            val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        else:
            val = rng.uniform(lo, hi)
        out[name] = round(val, 5)
    return out


def extreme_cases(effect_type: str) -> List[Dict[str, Any]]:
    if effect_type == "filter":
        return [
            {
                "label": "extremes_a",
                "params": {"hpf_freq_hz": 550.0, "hpf_q": 3.2, "lpf_freq_hz": 2800.0, "lpf_q": 3.5},
            },
            {
                "label": "extremes_b",
                "params": {"hpf_freq_hz": 3200.0, "hpf_q": 2.4, "lpf_freq_hz": 500.0, "lpf_q": 1.8},
            },
        ]
    if effect_type == "eq":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "low_shelf_gain_db": 12.0,
                    "low_shelf_cutoff_freq": 90.0,
                    "low_shelf_q_factor": 1.4,
                    "band0_gain_db": -14.0,
                    "band0_cutoff_freq": 280.0,
                    "band0_q_factor": 4.5,
                    "band1_gain_db": 9.5,
                    "band1_cutoff_freq": 1200.0,
                    "band1_q_factor": 2.2,
                    "band2_gain_db": -10.0,
                    "band2_cutoff_freq": 3600.0,
                    "band2_q_factor": 5.0,
                    "band3_gain_db": 11.0,
                    "band3_cutoff_freq": 8500.0,
                    "band3_q_factor": 1.6,
                    "high_shelf_gain_db": -12.0,
                    "high_shelf_cutoff_freq": 12000.0,
                    "high_shelf_q_factor": 1.8,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "low_shelf_gain_db": -15.0,
                    "low_shelf_cutoff_freq": 400.0,
                    "low_shelf_q_factor": 0.5,
                    "band0_gain_db": 15.0,
                    "band0_cutoff_freq": 600.0,
                    "band0_q_factor": 0.6,
                    "band1_gain_db": -16.0,
                    "band1_cutoff_freq": 2400.0,
                    "band1_q_factor": 5.8,
                    "band2_gain_db": 14.0,
                    "band2_cutoff_freq": 5200.0,
                    "band2_q_factor": 3.0,
                    "band3_gain_db": -12.0,
                    "band3_cutoff_freq": 11000.0,
                    "band3_q_factor": 4.2,
                    "high_shelf_gain_db": 14.0,
                    "high_shelf_cutoff_freq": 6000.0,
                    "high_shelf_q_factor": 0.5,
                },
            },
        ]
    if effect_type == "saturation":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "drive_db": 32.0,
                    "topology": 0.95,
                    "asymmetry": 0.35,
                    "tone_hz": 3200.0,
                    "grit": 0.85,
                    "hiss": 0.9,
                    "mix": 1.0,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "drive_db": 18.0,
                    "topology": 0.05,
                    "asymmetry": -0.38,
                    "tone_hz": 16000.0,
                    "grit": 0.4,
                    "hiss": 0.35,
                    "mix": 0.6,
                },
            },
        ]
    if effect_type == "compressor":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "threshold_db": -36.0,
                    "ratio": 16.0,
                    "attack_ms": 1.5,
                    "release_ms": 40.0,
                    "knee_db": 2.0,
                    "makeup_db": 10.0,
                    "mix": 1.0,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "threshold_db": -22.0,
                    "ratio": 4.5,
                    "attack_ms": 45.0,
                    "release_ms": 450.0,
                    "knee_db": 11.0,
                    "makeup_db": 4.0,
                    "mix": 0.55,
                },
            },
        ]
    if effect_type == "modulation":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "base_delay_ms": 15.0,
                    "rate_hz": 4.2,
                    "depth_cents": 40.0,
                    "drift": 0.9,
                    "stereo_phase": 0.95,
                    "mix": 0.85,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "base_delay_ms": 1.5,
                    "rate_hz": 0.3,
                    "depth_cents": 25.0,
                    "drift": 0.1,
                    "stereo_phase": 0.25,
                    "mix": 0.6,
                },
            },
        ]
    if effect_type == "delay":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "time_ms": 185.5,
                    "feedback": 0.78,
                    "ping_pong": 0.95,
                    "damping_hz": 2400.0,
                    "highpass_hz": 420.0,
                    "mix": 0.75,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "time_ms": 42.3,
                    "feedback": 0.55,
                    "ping_pong": 0.0,
                    "damping_hz": 12000.0,
                    "highpass_hz": 80.0,
                    "mix": 0.5,
                },
            },
        ]
    if effect_type == "reverb":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "predelay_ms": 65.5,
                    "size": 0.95,
                    "decay_s": 3.8,
                    "damping": 0.2,
                    "width": 1.0,
                    "mix": 0.7,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "predelay_ms": 0.0,
                    "size": 0.15,
                    "decay_s": 0.35,
                    "damping": 0.9,
                    "width": 0.15,
                    "mix": 0.45,
                },
            },
        ]
    if effect_type == "bitcrusher":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "bit_depth": 3.0,
                    "downsample": 28.0,
                    "jitter": 0.85,
                    "tone_hz": 4200.0,
                    "mix": 1.0,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "bit_depth": 15.2,
                    "downsample": 1.4,
                    "jitter": 0.05,
                    "tone_hz": 16500.0,
                    "mix": 0.6,
                },
            },
        ]
    if effect_type == "tremolo":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "rate_hz": 14.5,
                    "depth": 1.0,
                    "shape": 0.95,
                    "stereo_phase": 180.0,
                    "symmetry": 0.2,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "rate_hz": 0.6,
                    "depth": 0.8,
                    "shape": 0.0,
                    "stereo_phase": 45.0,
                    "symmetry": 0.8,
                },
            },
        ]
    if effect_type == "resonator":
        return [
            {
                "label": "extremes_a",
                "params": {
                    "root_hz": 72.0,
                    "character": 1.0,
                    "decay": 0.92,
                    "brightness": 0.85,
                    "stereo_spread": 0.95,
                    "mix": 0.85,
                },
            },
            {
                "label": "extremes_b",
                "params": {
                    "root_hz": 520.0,
                    "character": 0.5,
                    "decay": 0.25,
                    "brightness": 0.15,
                    "stereo_spread": 0.1,
                    "mix": 0.6,
                },
            },
        ]
    return [
        {
            "label": "extremes_a",
            "params": {
                "shift_hz": 380.0,
                "stereo_offset": 32.0,
                "feedback": 0.68,
                "tone_hz": 5200.0,
                "mix": 0.9,
            },
        },
        {
            "label": "extremes_b",
            "params": {
                "shift_hz": -260.0,
                "stereo_offset": -24.0,
                "feedback": 0.0,
                "tone_hz": 16000.0,
                "mix": 0.65,
            },
        },
    ]


def write_f32(path: Path, data: np.ndarray) -> None:
    arr = np.ascontiguousarray(data.astype("<f4"))
    path.write_bytes(arr.tobytes())


def generate_fixtures(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261204)
    cases: List[Dict[str, Any]] = []

    for sr in SAMPLE_RATES:
        inputs = {
            "stereo_music": make_stereo_music(sr),
            "impulse": make_impulse(sr),
            "silence": make_silence(sr),
        }
        input_files: Dict[str, str] = {}
        for name, arr in inputs.items():
            rel = f"in_{name}_{sr}.f32"
            write_f32(out_dir / rel, arr)
            input_files[name] = rel

        for effect_type in EFFECT_TYPES:
            defs = default_parameters(effect_type)
            entries: List[Dict[str, Any]] = [
                {"label": "defaults", "input": "stereo_music", "params": defs},
                {"label": "impulse", "input": "impulse", "params": defs},
                {"label": "silence", "input": "silence", "params": defs},
            ]
            for ext in extreme_cases(effect_type):
                entries.append({"label": ext["label"], "input": "stereo_music", "params": ext["params"]})
            for fuzz_idx in range(3):
                entries.append(
                    {
                        "label": f"fuzz_{fuzz_idx}",
                        "input": "stereo_music",
                        "params": sample_random_params(effect_type, rng),
                    }
                )

            for entry in entries:
                inp_name = entry["input"]
                inp = inputs[inp_name]
                chain = [{"effect_type": effect_type, "parameters": entry["params"]}]
                with torch.no_grad():
                    out_tensor = render_chain(torch.from_numpy(inp), float(sr), chain, amount=1.0)
                out_np = out_tensor.detach().cpu().numpy().astype(np.float32)

                case_name = f"{effect_type}_{entry['label']}_{sr}"
                out_rel = f"ref_{case_name}.f32"
                write_f32(out_dir / out_rel, out_np)

                cases.append(
                    {
                        "case_name": case_name,
                        "effect_type": effect_type,
                        "sample_rate": sr,
                        "length": int(inp.shape[1]),
                        "input_file": input_files[inp_name],
                        "expected_file": out_rel,
                        "amount": 1.0,
                        "chain": chain,
                    }
                )

        full_chain = [
            {"effect_type": "filter", "parameters": {"hpf_freq_hz": 90.0, "hpf_q": 0.9, "lpf_freq_hz": 12000.0, "lpf_q": 0.8}},
            {"effect_type": "eq", "parameters": {**default_parameters("eq"), "low_shelf_gain_db": 3.5, "band1_gain_db": -2.5, "high_shelf_gain_db": 4.0}},
            {"effect_type": "saturation", "parameters": {"drive_db": 14.0, "topology": 0.4, "asymmetry": 0.12, "tone_hz": 9500.0, "grit": 0.15, "hiss": 0.2, "mix": 0.65}},
            {"effect_type": "compressor", "parameters": {"threshold_db": -20.0, "ratio": 4.0, "attack_ms": 10.0, "release_ms": 110.0, "knee_db": 6.0, "makeup_db": 3.0, "mix": 0.9}},
            {"effect_type": "modulation", "parameters": {"base_delay_ms": 8.0, "rate_hz": 1.1, "depth_cents": 16.0, "drift": 0.35, "stereo_phase": 0.6, "mix": 0.4}},
            {"effect_type": "delay", "parameters": {"time_ms": 210.0, "feedback": 0.38, "ping_pong": 0.65, "damping_hz": 4200.0, "highpass_hz": 220.0, "mix": 0.28}},
            {"effect_type": "reverb", "parameters": {"predelay_ms": 22.0, "size": 0.65, "decay_s": 1.8, "damping": 0.45, "width": 0.9, "mix": 0.32}},
        ]

        dual_sat_chain = [
            {"effect_type": "saturation", "parameters": {"drive_db": 10.0, "topology": 0.2, "asymmetry": 0.1, "tone_hz": 11000.0, "grit": 0.1, "hiss": 0.1, "mix": 0.5}},
            {"effect_type": "eq", "parameters": {**default_parameters("eq"), "band2_gain_db": 4.5}},
            {"effect_type": "saturation", "parameters": {"drive_db": 16.0, "topology": 0.75, "asymmetry": -0.15, "tone_hz": 7500.0, "grit": 0.25, "hiss": 0.15, "mix": 0.6}},
            {"effect_type": "delay", "parameters": {"time_ms": 145.0, "feedback": 0.42, "ping_pong": 0.5, "damping_hz": 5500.0, "highpass_hz": 180.0, "mix": 0.3}},
        ]

        full_chain_11 = full_chain + [
            {"effect_type": "bitcrusher", "parameters": {"bit_depth": 7.5, "downsample": 5.5, "jitter": 0.2, "tone_hz": 8500.0, "mix": 0.45}},
            {"effect_type": "tremolo", "parameters": {"rate_hz": 5.5, "depth": 0.6, "shape": 0.4, "stereo_phase": 110.0, "symmetry": 0.45}},
            {"effect_type": "resonator", "parameters": {"root_hz": 196.0, "character": 0.65, "decay": 0.6, "brightness": 0.6, "stereo_spread": 0.55, "mix": 0.45}},
            {"effect_type": "shifter", "parameters": {"shift_hz": 42.0, "stereo_offset": 8.0, "feedback": 0.3, "tone_hz": 9000.0, "mix": 0.45}},
        ]

        creative_double_chain = [
            {"effect_type": "bitcrusher", "parameters": {"bit_depth": 6.0, "downsample": 8.0, "jitter": 0.25, "tone_hz": 7000.0, "mix": 0.7}},
            {"effect_type": "resonator", "parameters": {"root_hz": 165.0, "character": 0.85, "decay": 0.72, "brightness": 0.7, "stereo_spread": 0.65, "mix": 0.6}},
            {"effect_type": "shifter", "parameters": {"shift_hz": -55.0, "stereo_offset": 12.0, "feedback": 0.38, "tone_hz": 8500.0, "mix": 0.55}},
            {"effect_type": "resonator", "parameters": {"root_hz": 330.0, "character": 0.45, "decay": 0.5, "brightness": 0.4, "stereo_spread": 0.35, "mix": 0.45}},
            {"effect_type": "tremolo", "parameters": {"rate_hz": 8.0, "depth": 0.75, "shape": 0.7, "stereo_phase": 150.0, "symmetry": 0.35}},
        ]

        chain_specs = [
            ("chain_full_11", full_chain_11, 1.0),
            ("chain_morphed_half", full_chain_11, 0.5),
            ("chain_dual_sat", dual_sat_chain, 1.0),
            ("chain_creative_double", creative_double_chain, 1.0),
        ]

        for label, chain, amt in chain_specs:
            inp = inputs["stereo_music"]
            with torch.no_grad():
                out_tensor = render_chain(torch.from_numpy(inp), float(sr), chain, amount=amt)
            out_np = out_tensor.detach().cpu().numpy().astype(np.float32)
            case_name = f"{label}_{sr}"
            out_rel = f"ref_{case_name}.f32"
            write_f32(out_dir / out_rel, out_np)
            cases.append(
                {
                    "case_name": case_name,
                    "effect_type": "chain",
                    "sample_rate": sr,
                    "length": int(inp.shape[1]),
                    "input_file": input_files["stereo_music"],
                    "expected_file": out_rel,
                    "amount": amt,
                    "chain": chain,
                }
            )

    manifest = {"cases": cases}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(cases)} parity fixtures in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "plugin" / "tests" / "fixtures" / "parity_v2",
    )
    args = parser.parse_args()
    generate_fixtures(args.out)


if __name__ == "__main__":
    main()
