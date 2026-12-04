import math
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import torch

from .._generated_effects import (
    REVERB_EARLY_REFLECTIONS,
    REVERB_IR_DURATION_S,
    REVERB_OCTAVE_EDGES_HZ,
    XORSHIFT32_SEEDS,
)
from .common import (
    ensure_stereo_batch,
    fft_device_and_dtype,
    from_fft_work,
    lagrange4_weights,
    next_pow2,
    param_tensor,
    restore_shape,
    to_fft_work,
    xorshift32_gaussian_clt12,
)

LN_1000 = math.log(1000.0)
ER_GAIN_SCALE = 0.35
LATE_NORM_WINDOW_S = 0.08
OCTAVE_HALF_WIDTH = 0.25

_BASIS_CACHE: Dict[Tuple[float, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_reverb_basis(
    sample_rate: float,
    fft_dev: torch.device,
    work_dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (float(sample_rate), str(fft_dev), work_dtype)
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached

    sr = float(sample_rate)
    n_ir = int(round(REVERB_IR_DURATION_S * sr))
    noise_l = xorshift32_gaussian_clt12(XORSHIFT32_SEEDS["reverb_left"], n_ir)
    noise_r = xorshift32_gaussian_clt12(XORSHIFT32_SEEDS["reverb_right"], n_ir)
    white = np.stack([noise_l, noise_r], axis=0)

    freqs = np.fft.rfftfreq(n_ir, d=1.0 / sr)
    log_f = np.log2(np.maximum(freqs, 1.0))
    steps = []
    for edge in REVERB_OCTAVE_EDGES_HZ:
        c = math.log2(edge)
        u = np.clip((log_f - (c - OCTAVE_HALF_WIDTH)) / (2.0 * OCTAVE_HALF_WIDTH), 0.0, 1.0)
        steps.append(np.sin(0.5 * math.pi * u) ** 2)

    u_lo = np.clip((freqs - 20.0) / 25.0, 0.0, 1.0)
    hpf_dc = np.sin(0.5 * math.pi * u_lo) ** 2
    u_hi = np.clip((freqs - 15000.0) / 4000.0, 0.0, 1.0)
    lpf_air = np.cos(0.5 * math.pi * u_hi) ** 2
    air_tilt = 1.0 / np.sqrt(1.0 + (freqs / 4200.0) ** 2)
    shape_mask = hpf_dc * lpf_air * air_tilt

    masks = [(1.0 - steps[0]) * shape_mask]
    for idx in range(1, len(steps)):
        masks.append((steps[idx - 1] - steps[idx]) * shape_mask)
    masks.append(steps[-1] * shape_mask)

    spec = np.fft.rfft(white, n=n_ir, axis=-1)
    bands_np = np.stack([np.fft.irfft(spec * m[None, :], n=n_ir, axis=-1) for m in masks], axis=0)

    bands = torch.from_numpy(bands_np).to(device=fft_dev, dtype=work_dtype)
    time_vec = torch.arange(n_ir, device=fft_dev, dtype=work_dtype) / sr
    band_u = (torch.arange(8, device=fft_dev, dtype=work_dtype) / 7.0).unsqueeze(0)

    er_delays = torch.tensor([item[0] for item in REVERB_EARLY_REFLECTIONS], device=fft_dev, dtype=work_dtype)
    er_gains = torch.tensor([item[1] for item in REVERB_EARLY_REFLECTIONS], device=fft_dev, dtype=work_dtype)
    er_pans = torch.tensor([item[2] for item in REVERB_EARLY_REFLECTIONS], device=fft_dev, dtype=work_dtype)

    result = (bands, time_vec, band_u, er_delays, er_gains, er_pans)
    _BASIS_CACHE[key] = result
    return result


def build_ir(
    sample_rate: float,
    params: Mapping[str, Any],
    batch_size: int,
    fft_dev: torch.device,
    fast: bool = False,
) -> torch.Tensor:
    sr = float(sample_rate)
    work_dtype = torch.float32 if fast else torch.float64
    bands, time_vec, band_u, er_delays, er_gains, er_pans = _get_reverb_basis(sr, fft_dev, work_dtype)
    n_ir = time_vec.shape[0]

    predelay_ms = torch.clamp(param_tensor(params, "predelay_ms", 18.0, batch_size, fft_dev, work_dtype), 0.0, 120.0)
    size = torch.clamp(param_tensor(params, "size", 0.55, batch_size, fft_dev, work_dtype), 0.1, 1.0)
    decay_s = torch.clamp(param_tensor(params, "decay_s", 1.6, batch_size, fft_dev, work_dtype), 0.2, 4.5)
    damping = torch.clamp(param_tensor(params, "damping", 0.4, batch_size, fft_dev, work_dtype), 0.0, 1.0)
    width = torch.clamp(param_tensor(params, "width", 0.85, batch_size, fft_dev, work_dtype), 0.0, 1.0)

    predelay_s = predelay_ms * 0.001
    t_rel = torch.clamp(time_vec.unsqueeze(0) - predelay_s.unsqueeze(1), min=0.0)
    t_attack = (0.012 + 0.048 * size).unsqueeze(1)
    attack_env = 1.0 - torch.exp(-t_rel / t_attack)

    damp_scale = torch.exp(-2.4 * damping.unsqueeze(1) * torch.pow(band_u, 1.35))
    t60 = torch.clamp(decay_s.unsqueeze(1) * damp_scale, min=0.05)

    decay_env = torch.exp(-LN_1000 * t_rel.unsqueeze(1) / t60.unsqueeze(2))
    full_env = attack_env.unsqueeze(1) * decay_env
    scale_late = 1.0 / math.sqrt(11120.0 * LATE_NORM_WINDOW_S)
    ir_late = torch.einsum("bkn,kcn->bcn", full_env, bands) * scale_late

    er_span = (0.008 + 0.072 * size).unsqueeze(1)
    er_d_samples = (predelay_s.unsqueeze(1) + er_span * er_delays.unsqueeze(0)) * sr
    idx = torch.clamp(torch.floor(er_d_samples).to(torch.long) - 1, 0, n_ir - 4)
    mu = er_d_samples - idx.to(work_dtype)
    l0, l1, l2, l3 = lagrange4_weights(mu)

    g_r = ER_GAIN_SCALE * er_gains.unsqueeze(0) * (1.0 - 0.35 * damping.unsqueeze(1) * er_delays.unsqueeze(0))
    pan_angle = (0.25 * math.pi) * (1.0 + er_pans.unsqueeze(0))
    g_l = g_r * torch.cos(pan_angle)
    g_right = g_r * torch.sin(pan_angle)
    g_stereo = torch.stack([g_l, g_right], dim=1)

    ir_er = torch.zeros((batch_size, 2, n_ir), device=fft_dev, dtype=work_dtype)
    idx_stereo = idx.unsqueeze(1).expand(batch_size, 2, 12)
    for offset, w_tap in enumerate((l0, l1, l2, l3)):
        ir_er = ir_er.scatter_add(2, idx_stereo + offset, g_stereo * w_tap.unsqueeze(1))

    ir_raw = ir_er + ir_late
    mid = 0.5 * (ir_raw[:, 0, :] + ir_raw[:, 1, :])
    side = 0.5 * (ir_raw[:, 0, :] - ir_raw[:, 1, :])
    w_2d = width.unsqueeze(1)
    ir_wide = torch.stack([mid + w_2d * side, mid - w_2d * side], dim=1)

    energy = 0.5 * (ir_wide * ir_wide).sum(dim=(1, 2), keepdim=True)
    return ir_wide / torch.sqrt(torch.clamp(energy, min=1e-12))


def render(
    audio: torch.Tensor,
    sample_rate: float,
    params: Mapping[str, Any],
    fast: bool = False,
) -> torch.Tensor:
    x, orig_shape = ensure_stereo_batch(audio)
    batch_size, _, length = x.shape
    if length == 0:
        return audio

    dev = x.device
    dtype = x.dtype
    fft_dev, work_dtype, _ = fft_device_and_dtype(dev, fast=fast)
    sr = float(sample_rate)

    mix = torch.clamp(param_tensor(params, "mix", 0.3, batch_size, dev, dtype), 0.0, 1.0)
    ir = build_ir(sr, params, batch_size, fft_dev, fast=fast)
    n_ir = ir.shape[2]
    n_fft = next_pow2(length + n_ir - 1)

    x_work = to_fft_work(x, fft_dev, work_dtype)
    wet_work = torch.fft.irfft(
        torch.fft.rfft(x_work, n=n_fft) * torch.fft.rfft(ir, n=n_fft),
        n=n_fft,
    )[..., :length]
    wet = from_fft_work(wet_work, dev, dtype)

    mix_3d = mix.view(batch_size, 1, 1)
    dry_gain = torch.cos(0.5 * math.pi * mix_3d)
    wet_gain = torch.sin(0.5 * math.pi * mix_3d)
    out = dry_gain * x + wet_gain * wet
    return restore_shape(out, orig_shape)
