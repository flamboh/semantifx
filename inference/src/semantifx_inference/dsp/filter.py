import math
from typing import Any, Mapping

import torch

from .common import (
    ensure_stereo_batch,
    eval_biquad_freqz,
    fft_device_for,
    from_fft_f64,
    next_pow2,
    param_tensor,
    restore_shape,
    to_fft_f64,
)

BUTTERWORTH_Q = 1.0 / math.sqrt(2.0)


def _svf_stage_response(
    freq_hz: torch.Tensor,
    q: torch.Tensor,
    sample_rate: float,
    z_inv1: torch.Tensor,
    z_inv2: torch.Tensor,
    highpass: bool,
) -> torch.Tensor:
    g = torch.tan(math.pi * freq_hz / sample_rate)
    k = 1.0 / q
    g2 = g * g
    a0 = 1.0 + k * g + g2
    a1 = 2.0 * (g2 - 1.0)
    a2 = 1.0 - k * g + g2
    if highpass:
        b0 = torch.ones_like(g)
        b1 = torch.full_like(g, -2.0)
        b2 = torch.ones_like(g)
    else:
        b0 = g2
        b1 = 2.0 * g2
        b2 = g2
    return eval_biquad_freqz(b0, b1, b2, a0, a1, a2, z_inv1, z_inv2)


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
    max_freq = 0.46 * float(sample_rate)

    hpf_freq = param_tensor(params, "hpf_freq_hz", 20.0, batch_size, fft_dev, torch.float64)
    hpf_q = param_tensor(params, "hpf_q", BUTTERWORTH_Q, batch_size, fft_dev, torch.float64)
    lpf_freq = param_tensor(params, "lpf_freq_hz", 20000.0, batch_size, fft_dev, torch.float64)
    lpf_q = param_tensor(params, "lpf_q", BUTTERWORTH_Q, batch_size, fft_dev, torch.float64)

    f_hp = torch.clamp(hpf_freq, 20.0, max_freq).unsqueeze(1)
    q_hp = torch.clamp(hpf_q, 0.5, 4.0).unsqueeze(1)
    lpf_clamped = torch.clamp(lpf_freq, 300.0, max_freq)
    min_lpf = torch.clamp(f_hp.squeeze(1) * 1.25, max=max_freq)
    f_lp = torch.maximum(lpf_clamped, min_lpf).unsqueeze(1)
    q_lp = torch.clamp(lpf_q, 0.5, 4.0).unsqueeze(1)
    q_bw = torch.full_like(q_hp, BUTTERWORTH_Q)

    n_fft = next_pow2(length + math.ceil(1.5 * float(sample_rate)))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0, device=fft_dev, dtype=torch.float64)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    z_inv1 = torch.exp(-1j * omega)
    z_inv2 = z_inv1 * z_inv1

    h_hp1 = _svf_stage_response(f_hp, q_bw, float(sample_rate), z_inv1, z_inv2, highpass=True)
    h_hp2 = _svf_stage_response(f_hp, q_hp, float(sample_rate), z_inv1, z_inv2, highpass=True)
    h_lp1 = _svf_stage_response(f_lp, q_bw, float(sample_rate), z_inv1, z_inv2, highpass=False)
    h_lp2 = _svf_stage_response(f_lp, q_lp, float(sample_rate), z_inv1, z_inv2, highpass=False)
    h_total = (h_hp1 * h_hp2 * h_lp1 * h_lp2).unsqueeze(1)

    x_f64 = to_fft_f64(x, fft_dev)
    y_f64 = torch.fft.irfft(torch.fft.rfft(x_f64, n=n_fft) * h_total, n=n_fft)[..., :length]
    return restore_shape(from_fft_f64(y_f64, dev, dtype), orig_shape)
