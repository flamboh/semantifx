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


def _svf_stage_response_cf(
    freq_hz: torch.Tensor,
    q: torch.Tensor,
    sample_rate: float,
    omz2: torch.Tensor,
    opz2: torch.Tensor,
    omz_opz: torch.Tensor,
    highpass: bool,
) -> torch.Tensor:
    g = torch.tan(math.pi * freq_hz / sample_rate)
    k = 1.0 / q
    g2 = g * g
    den = omz2 + g2 * opz2 + (k * g) * omz_opz
    num = omz2 if highpass else (g2 * opz2)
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

    hpf_freq = param_tensor(params, "hpf_freq_hz", 20.0, batch_size, fft_dev, work_dtype)
    hpf_q = param_tensor(params, "hpf_q", BUTTERWORTH_Q, batch_size, fft_dev, work_dtype)
    lpf_freq = param_tensor(params, "lpf_freq_hz", 20000.0, batch_size, fft_dev, work_dtype)
    lpf_q = param_tensor(params, "lpf_q", BUTTERWORTH_Q, batch_size, fft_dev, work_dtype)

    f_hp = torch.clamp(hpf_freq, 20.0, max_freq).unsqueeze(1)
    q_hp = torch.clamp(hpf_q, 0.5, 4.0).unsqueeze(1)
    lpf_clamped = torch.clamp(lpf_freq, 300.0, max_freq)
    min_lpf = torch.clamp(f_hp.squeeze(1) * 1.25, max=max_freq)
    f_lp = torch.maximum(lpf_clamped, min_lpf).unsqueeze(1)
    q_lp = torch.clamp(lpf_q, 0.5, 4.0).unsqueeze(1)
    q_bw = torch.full_like(q_hp, BUTTERWORTH_Q)

    if work_dtype == torch.float32 and omz2 is not None and opz2 is not None and omz_opz is not None:
        h_hp1 = _svf_stage_response_cf(f_hp, q_bw, sr, omz2, opz2, omz_opz, highpass=True)
        h_hp2 = _svf_stage_response_cf(f_hp, q_hp, sr, omz2, opz2, omz_opz, highpass=True)
        h_lp1 = _svf_stage_response_cf(f_lp, q_bw, sr, omz2, opz2, omz_opz, highpass=False)
        h_lp2 = _svf_stage_response_cf(f_lp, q_lp, sr, omz2, opz2, omz_opz, highpass=False)
    else:
        h_hp1 = _svf_stage_response(f_hp, q_bw, sr, z_inv1, z_inv2, highpass=True)
        h_hp2 = _svf_stage_response(f_hp, q_hp, sr, z_inv1, z_inv2, highpass=True)
        h_lp1 = _svf_stage_response(f_lp, q_bw, sr, z_inv1, z_inv2, highpass=False)
        h_lp2 = _svf_stage_response(f_lp, q_lp, sr, z_inv1, z_inv2, highpass=False)
    return h_hp1 * h_hp2 * h_lp1 * h_lp2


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
    ).unsqueeze(1)

    x_work = to_fft_work(x, fft_dev, work_dtype)
    y_work = torch.fft.irfft(torch.fft.rfft(x_work, n=n_fft) * h_total, n=n_fft)[..., :length]
    return restore_shape(from_fft_work(y_work, dev, dtype), orig_shape)
