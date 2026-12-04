import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from .common import ensure_stereo_batch, param_tensor, restore_shape


def _parallel_peak_release(x: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    n_hops = x.shape[1]
    y = x
    stride = 1
    while stride < n_hops:
        decay = torch.exp(log_alpha * float(stride))
        y = torch.cat([y[:, :stride], torch.maximum(y[:, stride:], decay * y[:, :-stride])], dim=1)
        stride *= 2
    return y


def _parallel_onepole(x: torch.Tensor, log_alpha: torch.Tensor) -> torch.Tensor:
    n_hops = x.shape[1]
    alpha = torch.exp(log_alpha)
    y = (1.0 - alpha) * x
    stride = 1
    while stride < n_hops:
        decay = torch.exp(log_alpha * float(stride))
        y = torch.cat([y[:, :stride], y[:, stride:] + decay * y[:, :-stride]], dim=1)
        stride *= 2
    return y


def render(
    audio: torch.Tensor,
    sample_rate: float,
    params: Mapping[str, Any],
    fast: bool = False,
) -> torch.Tensor:
    _ = fast
    x, orig_shape = ensure_stereo_batch(audio)
    batch_size, _, length = x.shape
    if length == 0:
        return audio

    dev = x.device
    dtype = x.dtype

    threshold_db = torch.clamp(param_tensor(params, "threshold_db", -18.0, batch_size, dev, dtype), -48.0, 0.0)
    ratio = torch.clamp(param_tensor(params, "ratio", 4.0, batch_size, dev, dtype), 1.0, 20.0)
    attack_ms = torch.clamp(param_tensor(params, "attack_ms", 15.0, batch_size, dev, dtype), 1.0, 100.0)
    release_ms = torch.clamp(param_tensor(params, "release_ms", 120.0, batch_size, dev, dtype), 20.0, 800.0)
    knee_db = torch.clamp(param_tensor(params, "knee_db", 6.0, batch_size, dev, dtype), 1.0, 12.0)
    makeup_db = torch.clamp(param_tensor(params, "makeup_db", 0.0, batch_size, dev, dtype), -6.0, 18.0)
    mix = torch.clamp(param_tensor(params, "mix", 1.0, batch_size, dev, dtype), 0.0, 1.0)

    hop = max(1, int(round(float(sample_rate) * 0.000333)))
    dt_hop = float(hop) / float(sample_rate)
    n_hops = math.ceil(length / hop)
    padded_len = n_hops * hop

    peak_sample = torch.maximum(x[:, 0, :].abs(), x[:, 1, :].abs())
    if padded_len > length:
        peak_sample = F.pad(peak_sample, (0, padded_len - length))
    hop_peak = peak_sample.view(batch_size, n_hops, hop).amax(dim=-1)
    x_db = 20.0 * torch.log10(torch.clamp(hop_peak, min=1e-6))

    t_2d = threshold_db.unsqueeze(1)
    r_2d = ratio.unsqueeze(1)
    w_2d = knee_db.unsqueeze(1)
    slope = 1.0 - 1.0 / r_2d

    over = x_db - t_2d
    half_w = 0.5 * w_2d
    in_knee = (over >= -half_w) & (over <= half_w)
    above_knee = over > half_w
    gr_knee = slope * ((over + half_w) ** 2) / (2.0 * w_2d)
    gr_above = slope * over
    gr_raw = torch.where(above_knee, gr_above, torch.where(in_knee, gr_knee, torch.zeros_like(over)))

    log_alpha_r = (-dt_hop / (release_ms * 0.001)).unsqueeze(1)
    log_alpha_a = (-dt_hop / (attack_ms * 0.001)).unsqueeze(1)

    y1 = _parallel_peak_release(gr_raw, log_alpha_r)
    y_l = _parallel_onepole(y1, log_alpha_a)

    makeup_2d = makeup_db.unsqueeze(1)
    g_hop = torch.pow(10.0, (-y_l + makeup_2d) / 20.0)
    g_init = torch.pow(10.0, makeup_2d / 20.0)

    g_ext = torch.cat([g_init, g_init, g_hop], dim=1)
    g_start = g_ext[:, :n_hops].unsqueeze(2)
    g_target = g_ext[:, 1 : n_hops + 1].unsqueeze(2)

    ramp = (torch.arange(1, hop + 1, device=dev, dtype=dtype) / float(hop)).view(1, 1, hop)
    g_sample = (g_start + ramp * (g_target - g_start)).reshape(batch_size, padded_len)[:, :length]

    wet = x * g_sample.unsqueeze(1)
    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x + mix_3d * wet
    return restore_shape(out, orig_shape)
