import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from .common import ensure_stereo_batch, param_tensor, restore_shape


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

    base_delay_ms = torch.clamp(param_tensor(params, "base_delay_ms", 10.0, batch_size, dev, dtype), 1.0, 18.0)
    rate_hz = torch.clamp(param_tensor(params, "rate_hz", 0.8, batch_size, dev, dtype), 0.15, 6.0)
    depth_cents = torch.clamp(param_tensor(params, "depth_cents", 14.0, batch_size, dev, dtype), 0.0, 45.0)
    drift = torch.clamp(param_tensor(params, "drift", 0.25, batch_size, dev, dtype), 0.0, 1.0)
    stereo_phase = torch.clamp(param_tensor(params, "stereo_phase", 0.5, batch_size, dev, dtype), 0.0, 1.0)
    mix = torch.clamp(param_tensor(params, "mix", 0.45, batch_size, dev, dtype), 0.0, 1.0)

    n = torch.arange(length, device=dev, dtype=torch.long)
    t = n.to(dtype) / float(sample_rate)

    w0 = (2.0 * math.pi * rate_hz).view(batch_size, 1, 1)
    phi_l = torch.zeros((batch_size, 1, 1), device=dev, dtype=dtype)
    phi_r = (math.pi * stereo_phase).view(batch_size, 1, 1)
    phi = torch.cat([phi_l, phi_r], dim=1)
    wt = w0 * t.view(1, 1, length)

    s_main = torch.sin(wt + phi)
    s_drift = (
        0.50 * torch.sin(0.37 * wt + 0.7 * phi + 0.4)
        + 0.32 * torch.sin(0.71 * wt + 1.3 * phi + 1.9)
        + 0.18 * torch.sin(1.13 * wt + 1.7 * phi + 3.1)
    )
    drift_w = (0.65 * drift).view(batch_size, 1, 1)
    lfo = (1.0 - drift_w) * s_main + drift_w * s_drift

    pitch_ratio = torch.pow(2.0, depth_cents / 1200.0) - 1.0
    raw_excursion_ms = 1000.0 * pitch_ratio / (2.0 * math.pi * rate_hz)
    max_excursion_ms = 0.85 * base_delay_ms
    excursion_ms = max_excursion_ms * torch.tanh(raw_excursion_ms / max_excursion_ms)

    delay_ms = base_delay_ms.view(batch_size, 1, 1) + excursion_ms.view(batch_size, 1, 1) * lfo
    d_samples = delay_ms * (0.001 * float(sample_rate))

    d_int = torch.floor(d_samples).to(torch.long)
    d_frac = d_samples - d_int.to(dtype)
    idx = n.view(1, 1, length) - d_int - 1
    frac = 1.0 - d_frac

    f2 = frac * frac
    f3 = f2 * frac
    c_m1 = -0.5 * frac + f2 - 0.5 * f3
    c_0 = 1.0 - 2.5 * f2 + 1.5 * f3
    c_1 = 0.5 * frac + 2.0 * f2 - 1.5 * f3
    c_2 = -0.5 * f2 + 0.5 * f3

    x_pad = F.pad(x, (1, 0))
    i_m1 = torch.clamp(idx, 0, length)
    i_0 = torch.clamp(idx + 1, 0, length)
    i_1 = torch.clamp(idx + 2, 0, length)
    i_2 = torch.clamp(idx + 3, 0, length)

    y_m1 = torch.gather(x_pad, 2, i_m1)
    y_0 = torch.gather(x_pad, 2, i_0)
    y_1 = torch.gather(x_pad, 2, i_1)
    y_2 = torch.gather(x_pad, 2, i_2)

    wet = c_m1 * y_m1 + c_0 * y_0 + c_1 * y_1 + c_2 * y_2
    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x + mix_3d * wet
    return restore_shape(out, orig_shape)
