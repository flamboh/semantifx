import math
from typing import Any, Mapping

import torch

from .common import (
    ensure_stereo_batch,
    eval_biquad_freqz,
    fft_device_and_dtype,
    from_fft_work,
    get_freq_grid,
    next_pow2,
    param_tensor,
    restore_shape,
    to_fft_work,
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


def _rbj_band_response_cf(
    kind: str,
    gain_db: torch.Tensor,
    freq_hz: torch.Tensor,
    q: torch.Tensor,
    sample_rate: float,
    omz2: torch.Tensor,
    opz2: torch.Tensor,
    omz_opz: torch.Tensor,
) -> torch.Tensor:
    amp = torch.pow(10.0, gain_db / 40.0)
    hw0 = math.pi * freq_hz / sample_rate
    s0 = torch.sin(hw0)
    c0 = torch.cos(hw0)
    s02 = s0 * s0
    c02 = c0 * c0
    alpha = (s0 * c0) / q

    if kind == "peaking":
        base = s02 * opz2 + c02 * omz2
        num = base + (alpha * amp) * omz_opz
        den = base + (alpha / amp) * omz_opz
    elif kind == "low_shelf":
        beta = 2.0 * torch.sqrt(amp) * alpha
        num = (2.0 * amp * amp * s02) * opz2 + (2.0 * amp * c02) * omz2 + (amp * beta) * omz_opz
        den = (2.0 * s02) * opz2 + (2.0 * amp * c02) * omz2 + beta * omz_opz
    else:
        beta = 2.0 * torch.sqrt(amp) * alpha
        num = (2.0 * amp * s02) * opz2 + (2.0 * amp * amp * c02) * omz2 + (amp * beta) * omz_opz
        den = (2.0 * amp * s02) * opz2 + (2.0 * c02) * omz2 + beta * omz_opz
    return num / den


def compute_response(
    sample_rate: float,
    params: Mapping[str, Any],
    batch_size: int,
    fft_dev: torch.device,
    work_dtype: torch.dtype,
    z_inv1: torch.Tensor,
    z_inv2: torch.Tensor,
    omz2: torch.Tensor | None = None,
    opz2: torch.Tensor | None = None,
    omz_opz: torch.Tensor | None = None,
) -> torch.Tensor:
    sr = float(sample_rate)
    max_freq = 0.46 * sr
    complex_dtype = torch.complex64 if work_dtype == torch.float32 else torch.complex128
    use_cf = work_dtype == torch.float32 and omz2 is not None and opz2 is not None and omz_opz is not None

    h_total = torch.ones((batch_size, z_inv1.shape[1]), device=fft_dev, dtype=complex_dtype)
    for prefix, kind, def_gain, def_freq, def_q, min_f, max_f, min_q, max_q in BANDS:
        gain = torch.clamp(
            param_tensor(params, "%s_gain_db" % prefix, def_gain, batch_size, fft_dev, work_dtype),
            -18.0,
            18.0,
        ).unsqueeze(1)
        freq = torch.clamp(
            param_tensor(params, "%s_cutoff_freq" % prefix, def_freq, batch_size, fft_dev, work_dtype),
            min_f,
            min(max_f, max_freq),
        ).unsqueeze(1)
        q = torch.clamp(
            param_tensor(params, "%s_q_factor" % prefix, def_q, batch_size, fft_dev, work_dtype),
            min_q,
            max_q,
        ).unsqueeze(1)
        if use_cf:
            h_total = h_total * _rbj_band_response_cf(kind, gain, freq, q, sr, omz2, opz2, omz_opz)
        else:
            h_total = h_total * _rbj_band_response(kind, gain, freq, q, sr, z_inv1, z_inv2)
    return h_total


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

    pad_s = 0.5 if fast else 1.5
    n_fft = next_pow2(length + math.ceil(pad_s * sr))
    _omega, z_inv1, z_inv2, omz2, opz2, omz_opz = get_freq_grid(n_fft, sr, fft_dev, work_dtype)

    h_total = compute_response(
        sr,
        params,
        batch_size,
        fft_dev,
        work_dtype,
        z_inv1,
        z_inv2,
        omz2=omz2,
        opz2=opz2,
        omz_opz=omz_opz,
    )

    x_work = to_fft_work(x, fft_dev, work_dtype)
    y_work = torch.fft.irfft(torch.fft.rfft(x_work, n=n_fft) * h_total.unsqueeze(1), n=n_fft)[..., :length]
    return restore_shape(from_fft_work(y_work, dev, dtype), orig_shape)
