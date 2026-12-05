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

STRING_RATIOS = (1.0, 2.0, 3.0, 4.0)
FORMANT_RATIOS = (1.0, 2.35, 3.85, 5.10)
BELL_RATIOS = (1.0, 2.756, 5.404, 8.933)
MODE_SIGNS = (-1.0, 1.0, -1.0, 1.0)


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
    fft_dev, work_dtype, complex_dtype = fft_device_and_dtype(dev, fast=fast)
    sr = float(sample_rate)
    max_freq = 0.46 * sr

    root_hz = torch.clamp(param_tensor(params, "root_hz", 220.0, batch_size, fft_dev, work_dtype), 55.0, 880.0)
    character = torch.clamp(param_tensor(params, "character", 0.4, batch_size, fft_dev, work_dtype), 0.0, 1.0)
    decay = torch.clamp(param_tensor(params, "decay", 0.65, batch_size, fft_dev, work_dtype), 0.05, 0.96)
    brightness = torch.clamp(param_tensor(params, "brightness", 0.55, batch_size, fft_dev, work_dtype), 0.0, 1.0)
    stereo_spread = torch.clamp(param_tensor(params, "stereo_spread", 0.45, batch_size, fft_dev, work_dtype), 0.0, 1.0)
    mix = torch.clamp(param_tensor(params, "mix", 0.55, batch_size, dev, dtype), 0.0, 1.0)

    log_str = torch.tensor([math.log(r) for r in STRING_RATIOS], device=fft_dev, dtype=work_dtype).view(1, 4)
    log_fmt = torch.tensor([math.log(r) for r in FORMANT_RATIOS], device=fft_dev, dtype=work_dtype).view(1, 4)
    log_bll = torch.tensor([math.log(r) for r in BELL_RATIOS], device=fft_dev, dtype=work_dtype).view(1, 4)

    w0_c = torch.clamp(1.0 - 2.0 * character, 0.0, 1.0).unsqueeze(1)
    w2_c = torch.clamp(2.0 * character - 1.0, 0.0, 1.0).unsqueeze(1)
    w1_c = 1.0 - w0_c - w2_c
    ratios = torch.exp(w0_c * log_str + w1_c * log_fmt + w2_c * log_bll)

    m_vec = torch.arange(4, device=fft_dev, dtype=work_dtype).view(1, 4)
    signs = torch.tensor(MODE_SIGNS, device=fft_dev, dtype=work_dtype).view(1, 4)
    detune_semi = 0.35 * stereo_spread.unsqueeze(1) * (0.25 + 0.25 * m_vec)
    detune_mul = torch.pow(2.0, (signs * detune_semi) / 12.0)

    base_freqs = root_hz.unsqueeze(1) * ratios
    f_l = torch.clamp(base_freqs * detune_mul, 20.0, max_freq)
    f_r = torch.clamp(base_freqs / detune_mul, 20.0, max_freq)
    freqs_ch = torch.stack([f_l, f_r], dim=1)

    q_modes = torch.clamp((2.5 * torch.pow(12.8, decay.unsqueeze(1))) / (1.0 + 0.12 * m_vec), 1.0, 32.0)

    u_m = m_vec / 3.0
    tilt_db = (brightness.unsqueeze(1) - 0.5) * 24.0 * u_m - 3.0 * u_m
    raw_g = torch.pow(10.0, tilt_db / 20.0)
    rms_g = torch.sqrt(torch.mean(raw_g * raw_g, dim=1, keepdim=True) + 1e-12)
    mode_gain = 0.75 * raw_g / rms_g

    pan_delta = signs * 0.45 * stereo_spread.unsqueeze(1)
    weights_ch = torch.stack([mode_gain * (1.0 + pan_delta), mode_gain * (1.0 - pan_delta)], dim=1)

    w0_det = (2.0 * math.pi / sr) * freqs_ch.detach()
    alpha_det = torch.sin(w0_det) / (2.0 * q_modes.detach().unsqueeze(1))
    r_max = float(torch.sqrt((1.0 - alpha_det) / (1.0 + alpha_det)).max().item())
    r_max = min(max(r_max, 1e-6), 0.999999)
    tol = 1e-6 if fast else 1e-11
    pad = math.ceil(math.log(tol) / math.log(r_max))
    pad = min(max(pad, 256), 524288 if fast else 1048576)
    n_fft = next_pow2(length + pad)

    _omega, z_inv1, z_inv2, omz2, opz2, omz_opz = get_freq_grid(n_fft, sr, fft_dev, work_dtype)
    n_bins = z_inv1.shape[1]
    h_total = torch.zeros((batch_size, 2, n_bins), device=fft_dev, dtype=complex_dtype)

    use_cf = work_dtype == torch.float32
    for m in range(4):
        q_m = q_modes[:, m : m + 1].unsqueeze(2)
        f_m = freqs_ch[:, :, m : m + 1]
        w_m = weights_ch[:, :, m : m + 1]
        if use_cf:
            hw0 = (math.pi / sr) * f_m
            s0 = torch.sin(hw0)
            c0 = torch.cos(hw0)
            alpha = (s0 * c0) / q_m
            omz_opz_3 = omz_opz.unsqueeze(0)
            den = (s0 * s0) * opz2.unsqueeze(0) + (c0 * c0) * omz2.unsqueeze(0) + alpha * omz_opz_3
            h_mode = (alpha * omz_opz_3) / den
        else:
            w0 = (2.0 * math.pi / sr) * f_m
            cos_w0 = torch.cos(w0)
            alpha = torch.sin(w0) / (2.0 * q_m)
            z1_3 = z_inv1.unsqueeze(0)
            z2_3 = z_inv2.unsqueeze(0)
            h_mode = eval_biquad_freqz(
                alpha,
                torch.zeros_like(alpha),
                -alpha,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
                z1_3,
                z2_3,
            )
        h_total = h_total + w_m * h_mode

    x_work = to_fft_work(x, fft_dev, work_dtype)
    y_wet_work = torch.fft.irfft(torch.fft.rfft(x_work, n=n_fft) * h_total, n=n_fft)[..., :length]
    y_wet = from_fft_work(y_wet_work, dev, dtype)

    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x + mix_3d * y_wet
    return restore_shape(out, orig_shape)
