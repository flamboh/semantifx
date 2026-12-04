import math
from typing import Any, Mapping

import torch

from .common import (
    ensure_stereo_batch,
    fft_device_for,
    from_fft_f64,
    lagrange4_weights,
    next_pow2,
    param_tensor,
    restore_shape,
    to_fft_f64,
)


def render(
    audio: torch.Tensor,
    sample_rate: float,
    params: Mapping[str, Any],
) -> torch.Tensor:
    x, orig_shape = ensure_stereo_batch(audio)
    batch_size, _, length = x.shape
    if length == 0:
        return audio

    dev = x.device
    dtype = x.dtype
    fft_dev = fft_device_for(dev)
    sr = float(sample_rate)

    time_ms = torch.clamp(param_tensor(params, "time_ms", 280.0, batch_size, fft_dev, torch.float64), 35.0, 750.0)
    feedback = torch.clamp(param_tensor(params, "feedback", 0.35, batch_size, fft_dev, torch.float64), 0.0, 0.82)
    ping_pong = torch.clamp(param_tensor(params, "ping_pong", 0.4, batch_size, fft_dev, torch.float64), 0.0, 1.0)
    damping_hz = torch.clamp(
        param_tensor(params, "damping_hz", 4500.0, batch_size, fft_dev, torch.float64),
        800.0,
        min(16000.0, 0.46 * sr),
    )
    highpass_hz = torch.clamp(
        param_tensor(params, "highpass_hz", 180.0, batch_size, fft_dev, torch.float64),
        60.0,
        min(1500.0, 0.46 * sr),
    )
    mix = torch.clamp(param_tensor(params, "mix", 0.3, batch_size, dev, dtype), 0.0, 1.0)

    d_samples = time_ms * (0.001 * sr)
    d_min = float(d_samples.detach().min().item())
    d_max = float(d_samples.detach().max().item())
    k_echoes = math.ceil(length / max(d_min, 1.0)) + 2
    min_fft = max(2 * length + math.ceil(2.5 * sr), length + k_echoes * math.ceil(d_max) + math.ceil(1.0 * sr))
    n_fft = next_pow2(min_fft)

    freqs = torch.fft.rfftfreq(n_fft, d=1.0, device=fft_dev, dtype=torch.float64)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    z_inv1 = torch.exp(-1j * omega)
    z_inv2 = z_inv1 * z_inv1
    z_inv3 = z_inv2 * z_inv1

    n_int = torch.floor(d_samples) - 1.0
    mu = (d_samples - n_int).unsqueeze(1)
    l0, l1, l2, l3 = lagrange4_weights(mu)
    f_lagrange = l0 + l1 * z_inv1 + l2 * z_inv2 + l3 * z_inv3
    f_delay = torch.exp(-1j * n_int.unsqueeze(1) * omega) * f_lagrange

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

    h_mid = loop_base * (1.0 - torch.pow(a_mid, k_echoes)) / (1.0 - a_mid)
    h_side = loop_base * (1.0 - torch.pow(a_side, k_echoes)) / (1.0 - a_side)

    x_f64 = to_fft_f64(x, fft_dev)
    x_in_l = x_f64[:, 0, :]
    x_in_r = (1.0 - 0.5 * pp_2d) * x_f64[:, 1, :]
    x_mid = 0.5 * (x_in_l + x_in_r)
    x_side = 0.5 * (x_in_l - x_in_r)

    y_mid_spec = torch.fft.rfft(x_mid, n=n_fft) * h_mid
    y_side_spec = torch.fft.rfft(x_side, n=n_fft) * h_side

    y_l = torch.fft.irfft(y_mid_spec + y_side_spec, n=n_fft)[..., :length]
    y_r = torch.fft.irfft(y_mid_spec - y_side_spec, n=n_fft)[..., :length]
    y_wet = from_fft_f64(torch.stack([y_l, y_r], dim=1), dev, dtype)

    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x + mix_3d * y_wet
    return restore_shape(out, orig_shape)
