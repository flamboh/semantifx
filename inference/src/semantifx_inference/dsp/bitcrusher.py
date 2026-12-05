import math
from typing import Any, Mapping

import torch

from .common import (
    ensure_stereo_batch,
    fft_device_and_dtype,
    from_fft_work,
    get_twiddles,
    next_pow2,
    param_tensor,
    restore_shape,
    to_fft_work,
)

JITTER_FREQ_L_HZ = 13.37
JITTER_FREQ_R_HZ = 17.91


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

    bit_depth = torch.clamp(param_tensor(params, "bit_depth", 8.0, batch_size, fft_dev, work_dtype), 2.0, 16.0)
    downsample = torch.clamp(param_tensor(params, "downsample", 6.0, batch_size, fft_dev, work_dtype), 1.0, 40.0)
    jitter = torch.clamp(param_tensor(params, "jitter", 0.15, batch_size, fft_dev, work_dtype), 0.0, 1.0)
    tone_hz = torch.clamp(
        param_tensor(params, "tone_hz", 9000.0, batch_size, fft_dev, work_dtype),
        800.0,
        min(18000.0, 0.46 * sr),
    )
    mix = torch.clamp(param_tensor(params, "mix", 0.75, batch_size, dev, dtype), 0.0, 1.0)

    x_work = to_fft_work(x, fft_dev, work_dtype)
    n_idx = torch.arange(length, device=fft_dev, dtype=work_dtype)
    jitter_freqs = torch.tensor([JITTER_FREQ_L_HZ, JITTER_FREQ_R_HZ], device=fft_dev, dtype=work_dtype).view(1, 2, 1)
    u = torch.remainder(n_idx.view(1, 1, length) * (jitter_freqs / sr), 1.0)
    tri = 1.0 - 4.0 * torch.abs(u - 0.5)

    ds_tick = downsample.detach().to(torch.float32).to(work_dtype).view(batch_size, 1, 1)
    jit_tick = jitter.detach().to(torch.float32).to(work_dtype).view(batch_size, 1, 1)
    period_tick = ds_tick * (1.0 + 0.45 * jit_tick * tri)
    inc_tick = 1.0 / period_tick
    if length > 1:
        inc_tick_shifted = torch.cat(
            [torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype), inc_tick[:, :, 1:]],
            dim=-1,
        )
        cum_phase_tick = torch.cumsum(inc_tick_shifted, dim=-1)
    else:
        cum_phase_tick = torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype)

    eps_round = 1e-6 if work_dtype == torch.float32 else 1e-9
    ticks = torch.floor(cum_phase_tick + eps_round).to(torch.long)
    trig = torch.ones((batch_size, 2, length), device=fft_dev, dtype=torch.bool)
    if length > 1:
        trig[:, :, 1:] = ticks[:, :, 1:] > ticks[:, :, :-1]

    idx_grid = torch.arange(length, device=fft_dev, dtype=torch.long).view(1, 1, length).expand(batch_size, 2, length)
    masked = torch.where(trig, idx_grid, torch.zeros_like(idx_grid))
    hold_idx = torch.cummax(masked, dim=-1).values
    held_exact = torch.gather(x_work, 2, hold_idx)

    if length > 1 and torch.is_grad_enabled() and (downsample.requires_grad or jitter.requires_grad):
        period = downsample.view(batch_size, 1, 1) * (1.0 + 0.45 * jitter.view(batch_size, 1, 1) * tri)
        inc = 1.0 / period
        inc_shifted = torch.cat(
            [torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype), inc[:, :, 1:]],
            dim=-1,
        )
        cum_phase = torch.cumsum(inc_shifted, dim=-1)
        x_det = x_work.detach()
        tick_f = ticks.to(work_dtype)
        pos_smooth = torch.clamp(
            n_idx.view(1, 1, length) - (cum_phase - tick_f) * period,
            0.0,
            float(length - 1),
        )
        i0 = torch.clamp(torch.floor(pos_smooth).to(torch.long), 0, length - 2)
        i1 = i0 + 1
        frac = pos_smooth - i0.to(work_dtype)
        held_smooth = torch.gather(x_det, 2, i0) * (1.0 - frac) + torch.gather(x_det, 2, i1) * frac
        held = held_exact + (held_smooth - held_smooth.detach())
    else:
        held = held_exact

    levels = torch.pow(2.0, bit_depth - 1.0).view(batch_size, 1, 1)
    q = torch.clamp(held, -1.5, 1.5)
    t_fade = torch.clamp((bit_depth - 14.5) / 1.5, 0.0, 1.0)
    smooth = t_fade * t_fade * (3.0 - 2.0 * t_fade)
    fade = (1.0 - smooth).view(batch_size, 1, 1)
    two_pi_l = (2.0 * math.pi) * levels
    y_q = q - (torch.sin(two_pi_l * q) / two_pi_l) * fade

    pad_s = 0.05 if fast else 0.1
    n_fft = next_pow2(length + math.ceil(pad_s * sr))
    z_inv1, _ = get_twiddles(n_fft, sr, fft_dev, work_dtype)
    a_tone = torch.exp(-2.0 * math.pi * tone_hz / sr).unsqueeze(1)
    h_tone = ((1.0 - a_tone) / (1.0 - a_tone * z_inv1)).unsqueeze(1)
    y_wet_work = torch.fft.irfft(torch.fft.rfft(y_q, n=n_fft) * h_tone, n=n_fft)[..., :length]
    y_wet = from_fft_work(y_wet_work, dev, dtype)

    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x + mix_3d * y_wet
    return restore_shape(out, orig_shape)
