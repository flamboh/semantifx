import math
from typing import Any, Mapping

import torch

from .common import (
    ensure_stereo_batch,
    fft_device_and_dtype,
    from_fft_work,
    get_freq_grid,
    lagrange4_weights,
    next_pow2,
    param_tensor,
    restore_shape,
    to_fft_work,
)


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

    time_ms = torch.clamp(param_tensor(params, "time_ms", 280.0, batch_size, fft_dev, work_dtype), 35.0, 750.0)
    feedback = torch.clamp(param_tensor(params, "feedback", 0.35, batch_size, fft_dev, work_dtype), 0.0, 0.82)
    ping_pong = torch.clamp(param_tensor(params, "ping_pong", 0.4, batch_size, fft_dev, work_dtype), 0.0, 1.0)
    damping_hz = torch.clamp(
        param_tensor(params, "damping_hz", 4500.0, batch_size, fft_dev, work_dtype),
        800.0,
        min(16000.0, 0.46 * sr),
    )
    highpass_hz = torch.clamp(
        param_tensor(params, "highpass_hz", 180.0, batch_size, fft_dev, work_dtype),
        60.0,
        min(1500.0, 0.46 * sr),
    )
    mix = torch.clamp(param_tensor(params, "mix", 0.3, batch_size, dev, dtype), 0.0, 1.0)

    d_samples = time_ms * (0.001 * sr)
    d_det = d_samples.detach()
    if fast:
        k_vec = torch.ceil(float(length) / d_det.clamp_min(1.0)) + 2.0
        tail_max = int(math.ceil(float((k_vec * d_det).max().item())))
        min_fft = max(2 * length + math.ceil(0.5 * sr), length + tail_max + math.ceil(0.25 * sr))
        n_fft = next_pow2(min_fft)
        k_exp: Any = k_vec.unsqueeze(1)
    else:
        d_min = float(d_det.min().item())
        d_max = float(d_det.max().item())
        k_echoes = math.ceil(length / max(d_min, 1.0)) + 2
        min_fft = max(2 * length + math.ceil(2.5 * sr), length + k_echoes * math.ceil(d_max) + math.ceil(1.0 * sr))
        n_fft = next_pow2(min_fft)
        k_exp = k_echoes

    omega, z_inv1, z_inv2, _omz2, _opz2, _omz_opz = get_freq_grid(n_fft, sr, fft_dev, work_dtype)
    z_inv3 = z_inv2 * z_inv1

    n_int = torch.floor(d_samples) - 1.0
    mu = (d_samples - n_int).unsqueeze(1)
    l0, l1, l2, l3 = lagrange4_weights(mu)
    f_lagrange = l0 + l1 * z_inv1 + l2 * z_inv2 + l3 * z_inv3
    phase = n_int.unsqueeze(1) * omega
    f_delay = torch.complex(torch.cos(phase), -torch.sin(phase)) * f_lagrange

    a_lp = torch.exp(-2.0 * math.pi * damping_hz / sr).unsqueeze(1)
    h_lp = (1.0 - a_lp) / (1.0 - a_lp * z_inv1)
    a_hp = torch.exp(-2.0 * math.pi * highpass_hz / sr).unsqueeze(1)
    h_hp = (0.5 * (1.0 + a_hp)) * (1.0 - z_inv1) / (1.0 - a_hp * z_inv1)
    g_filt = h_lp * h_hp

    loop_base = g_filt * f_delay
    fb_2d = feedback.unsqueeze(1)
    pp_2d = ping_pong.unsqueeze(1)

    a_mid = fb_2d * loop_base
    a_side = fb_2d * (1.0 - 2.0 * pp_2d) * loop_base

    h_mid = loop_base * (1.0 - torch.pow(a_mid, k_exp)) / (1.0 - a_mid)
    h_side = loop_base * (1.0 - torch.pow(a_side, k_exp)) / (1.0 - a_side)

    x_work = to_fft_work(x, fft_dev, work_dtype)
    x_in_l = x_work[:, 0, :]
    x_in_r = (1.0 - 0.5 * pp_2d) * x_work[:, 1, :]
    x_ms = torch.stack([0.5 * (x_in_l + x_in_r), 0.5 * (x_in_l - x_in_r)], dim=1)
    h_ms = torch.stack([h_mid, h_side], dim=1)

    y_ms_spec = torch.fft.rfft(x_ms, n=n_fft) * h_ms
    y_lr_spec = torch.stack([y_ms_spec[:, 0, :] + y_ms_spec[:, 1, :], y_ms_spec[:, 0, :] - y_ms_spec[:, 1, :]], dim=1)
    y_lr = torch.fft.irfft(y_lr_spec, n=n_fft)[..., :length]
    y_wet = from_fft_work(y_lr, dev, dtype)

    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x + mix_3d * y_wet
    return restore_shape(out, orig_shape)
