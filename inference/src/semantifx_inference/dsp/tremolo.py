import math
from typing import Any, Mapping

import torch

from .common import (
    ensure_stereo_batch,
    fft_device_and_dtype,
    from_fft_work,
    param_tensor,
    restore_shape,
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
    work_dev, work_dtype, _ = fft_device_and_dtype(dev, fast=fast)
    sr = float(sample_rate)

    rate_hz = torch.clamp(param_tensor(params, "rate_hz", 4.0, batch_size, work_dev, work_dtype), 0.25, 18.0)
    depth = torch.clamp(param_tensor(params, "depth", 0.65, batch_size, work_dev, work_dtype), 0.0, 1.0)
    shape = torch.clamp(param_tensor(params, "shape", 0.35, batch_size, work_dev, work_dtype), 0.0, 1.0)
    stereo_phase = torch.clamp(param_tensor(params, "stereo_phase", 90.0, batch_size, work_dev, work_dtype), 0.0, 180.0)
    symmetry = torch.clamp(param_tensor(params, "symmetry", 0.5, batch_size, work_dev, work_dtype), 0.15, 0.85)

    n = torch.arange(length, device=work_dev, dtype=work_dtype).view(1, 1, length)
    u_l = torch.remainder(n * (rate_hz.view(batch_size, 1, 1) / sr), 1.0)
    u_r = torch.remainder(u_l + stereo_phase.view(batch_size, 1, 1) / 360.0, 1.0)
    u = torch.cat([u_l, u_r], dim=1)

    sym = symmetry.view(batch_size, 1, 1)
    one_m_sym = 1.0 - sym
    w = (one_m_sym * u) / (one_m_sym * u + sym * (1.0 - u))
    b = torch.sin((2.0 * math.pi) * w)

    k = (14.0 * shape * shape).view(batch_size, 1, 1)
    k_small = k < 1e-6
    k_safe = torch.where(k_small, torch.ones_like(k), k)
    lfo = torch.where(k_small, b, torch.tanh(k_safe * b) / torch.tanh(k_safe))

    gain_work = 1.0 - depth.view(batch_size, 1, 1) * 0.5 * (1.0 - lfo)
    gain = from_fft_work(gain_work, dev, dtype)
    out = x * gain
    return restore_shape(out, orig_shape)
