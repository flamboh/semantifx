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

BANDS = (
    ("low_shelf", "low_shelf", 0.0, 120.0, 0.7071, 20.0, 1000.0, 0.4, 2.0),
    ("band0", "peaking", 0.0, 300.0, 1.0, 60.0, 1500.0, 0.4, 6.0),
    ("band1", "peaking", 0.0, 1000.0, 1.0, 250.0, 4000.0, 0.4, 6.0),
    ("band2", "peaking", 0.0, 3000.0, 1.0, 1000.0, 8000.0, 0.4, 6.0),
    ("band3", "peaking", 0.0, 7000.0, 1.0, 3000.0, 16000.0, 0.4, 6.0),
    ("high_shelf", "high_shelf", 0.0, 10000.0, 0.7071, 2000.0, 18000.0, 0.4, 2.0),
)


def _rbj_band_response(
    kind: str,
    gain_db: torch.Tensor,
    freq_hz: torch.Tensor,
    q: torch.Tensor,
    sample_rate: float,
    z_inv1: torch.Tensor,
    z_inv2: torch.Tensor,
) -> torch.Tensor:
    amp = torch.pow(10.0, gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    cos_w0 = torch.cos(w0)
    sin_w0 = torch.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    if kind == "peaking":
        b0 = 1.0 + alpha * amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * amp
        a0 = 1.0 + alpha / amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / amp
    elif kind == "low_shelf":
        beta = 2.0 * torch.sqrt(amp) * alpha
        ap1 = amp + 1.0
        am1 = amp - 1.0
        b0 = amp * (ap1 - am1 * cos_w0 + beta)
        b1 = 2.0 * amp * (am1 - ap1 * cos_w0)
        b2 = amp * (ap1 - am1 * cos_w0 - beta)
        a0 = ap1 + am1 * cos_w0 + beta
        a1 = -2.0 * (am1 + ap1 * cos_w0)
        a2 = ap1 + am1 * cos_w0 - beta
    else:
        beta = 2.0 * torch.sqrt(amp) * alpha
        ap1 = amp + 1.0
        am1 = amp - 1.0
        b0 = amp * (ap1 + am1 * cos_w0 + beta)
        b1 = -2.0 * amp * (am1 + ap1 * cos_w0)
        b2 = amp * (ap1 + am1 * cos_w0 - beta)
        a0 = ap1 - am1 * cos_w0 + beta
        a1 = 2.0 * (am1 - ap1 * cos_w0)
        a2 = ap1 - am1 * cos_w0 - beta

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

    n_fft = next_pow2(length + math.ceil(1.5 * float(sample_rate)))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0, device=fft_dev, dtype=torch.float64)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    z_inv1 = torch.exp(-1j * omega)
    z_inv2 = z_inv1 * z_inv1

    h_total = torch.ones((batch_size, z_inv1.shape[1]), device=fft_dev, dtype=torch.complex128)
    for prefix, kind, def_gain, def_freq, def_q, min_f, max_f, min_q, max_q in BANDS:
        gain = torch.clamp(
            param_tensor(params, "%s_gain_db" % prefix, def_gain, batch_size, fft_dev, torch.float64),
            -18.0,
            18.0,
        ).unsqueeze(1)
        freq = torch.clamp(
            param_tensor(params, "%s_cutoff_freq" % prefix, def_freq, batch_size, fft_dev, torch.float64),
            min_f,
            min(max_f, max_freq),
        ).unsqueeze(1)
        q = torch.clamp(
            param_tensor(params, "%s_q_factor" % prefix, def_q, batch_size, fft_dev, torch.float64),
            min_q,
            max_q,
        ).unsqueeze(1)
        h_total = h_total * _rbj_band_response(kind, gain, freq, q, float(sample_rate), z_inv1, z_inv2)

    x_f64 = to_fft_f64(x, fft_dev)
    y_f64 = torch.fft.irfft(torch.fft.rfft(x_f64, n=n_fft) * h_total.unsqueeze(1), n=n_fft)[..., :length]
    return restore_shape(from_fft_f64(y_f64, dev, dtype), orig_shape)
