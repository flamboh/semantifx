from collections import OrderedDict
import math
from typing import Any, Mapping, Tuple

import torch
import torch.nn.functional as F

from .._generated_effects import HILBERT_A_SQ, HILBERT_B_SQ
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

_HILBERT_CACHE: "OrderedDict[Tuple[int, float, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_HILBERT_CACHE_MAX = 32


def _get_hilbert_responses(
    n_fft: int,
    sample_rate: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (int(n_fft), float(sample_rate), str(device), dtype)
    cached = _HILBERT_CACHE.get(key)
    if cached is not None:
        _HILBERT_CACHE.move_to_end(key)
        return cached
    z_inv1, z_inv2 = get_twiddles(n_fft, sample_rate, device, dtype)
    h_a = z_inv1.clone()
    for c in HILBERT_A_SQ:
        h_a = h_a * ((c - z_inv2) / (1.0 - c * z_inv2))
    h_b = torch.ones_like(z_inv1)
    for c in HILBERT_B_SQ:
        h_b = h_b * ((c - z_inv2) / (1.0 - c * z_inv2))
    val = (h_a.unsqueeze(1), h_b.unsqueeze(1))
    _HILBERT_CACHE[key] = val
    while len(_HILBERT_CACHE) > _HILBERT_CACHE_MAX:
        _HILBERT_CACHE.popitem(last=False)
    return val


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

    shift_hz = torch.clamp(param_tensor(params, "shift_hz", 35.0, batch_size, fft_dev, work_dtype), -500.0, 500.0)
    stereo_offset = torch.clamp(param_tensor(params, "stereo_offset", 6.0, batch_size, fft_dev, work_dtype), -40.0, 40.0)
    feedback = torch.clamp(param_tensor(params, "feedback", 0.25, batch_size, fft_dev, work_dtype), 0.0, 0.72)
    tone_hz = torch.clamp(
        param_tensor(params, "tone_hz", 10000.0, batch_size, fft_dev, work_dtype),
        1000.0,
        min(18000.0, 0.46 * sr),
    )
    mix = torch.clamp(param_tensor(params, "mix", 0.55, batch_size, dev, dtype), 0.0, 1.0)

    delay_samples = max(1, int(math.floor(0.045 * sr + 0.5)))
    f_l = shift_hz - 0.5 * stereo_offset
    f_r = shift_hz + 0.5 * stereo_offset
    f_ch = torch.stack([f_l, f_r], dim=1).unsqueeze(2)

    n_all = torch.arange(length, device=fft_dev, dtype=work_dtype).view(1, 1, length)
    phi_all = ((2.0 * math.pi) / sr) * f_ch * n_all
    cos_all = torch.cos(phi_all)
    sin_all = torch.sin(phi_all)

    x_work = to_fft_work(x, fft_dev, work_dtype)
    fb_3d = feedback.view(batch_size, 1, 1)
    a_tone = torch.exp((-2.0 * math.pi / sr) * tone_hz)

    if fast:
        pad_fast = max(12000, math.ceil(0.25 * sr))
        n_fft = next_pow2(length + pad_fast)
        z_inv1, _ = get_twiddles(n_fft, sr, fft_dev, work_dtype)
        h_a, h_b = _get_hilbert_responses(n_fft, sr, fft_dev, work_dtype)
        a_2d = a_tone.unsqueeze(1)
        h_lp = ((1.0 - a_2d) / (1.0 - a_2d * z_inv1)).unsqueeze(1)

        fb_max = float(feedback.detach().max().item())
        max_chunks = max(1, math.ceil(length / delay_samples))
        if fb_max <= 1e-7:
            passes = 2 if (torch.is_grad_enabled() and feedback.requires_grad and length > delay_samples) else 1
        else:
            needed = math.ceil(math.log(1e-3) / math.log(min(fb_max, 0.99))) + 1
            passes = min(14, max(2, needed), max_chunks)

        wet = torch.zeros_like(x_work)
        for _ in range(passes):
            if length > delay_samples:
                fb_sig = F.pad(wet[..., :-delay_samples], (delay_samples, 0))
            else:
                fb_sig = torch.zeros_like(x_work)
            u = 1.5 * torch.tanh((x_work + fb_3d * fb_sig) / 1.5)
            u_spec = torch.fft.rfft(u, n=n_fft)
            re = torch.fft.irfft(u_spec * h_b, n=n_fft)[..., :length]
            im = torch.fft.irfft(u_spec * h_a, n=n_fft)[..., :length]
            s = re * cos_all - im * sin_all
            wet = torch.fft.irfft(torch.fft.rfft(s, n=n_fft) * h_lp, n=n_fft)[..., :length]
        y_wet = from_fft_work(wet, dev, dtype)
    else:
        max_c = max(max(HILBERT_A_SQ), max(HILBERT_B_SQ))
        pad_ap = math.ceil(2.0 * math.log(1e-12) / math.log(max_c))
        chunk_len = min(delay_samples, length)
        n_fft = next_pow2(chunk_len + pad_ap)
        z_inv1, z_inv2 = get_twiddles(n_fft, sr, fft_dev, work_dtype)
        h_a_stages = [((c - z_inv2) / (1.0 - c * z_inv2)).unsqueeze(1) for c in HILBERT_A_SQ]
        h_b_stages = [((c - z_inv2) / (1.0 - c * z_inv2)).unsqueeze(1) for c in HILBERT_B_SQ]
        a_2d = a_tone.unsqueeze(1)
        h_lp = ((1.0 - a_2d) / (1.0 - a_2d * z_inv1)).unsqueeze(1)

        idx_c = torch.arange(chunk_len, device=fft_dev, dtype=torch.long)
        half_idx = (idx_c // 2).to(work_dtype).view(1, 1, chunk_len)
        even_mask = (idx_c % 2 == 0).to(work_dtype).view(1, 1, chunk_len)
        odd_mask = 1.0 - even_mask
        decay_a = [torch.pow(torch.tensor(c, device=fft_dev, dtype=work_dtype), half_idx) for c in HILBERT_A_SQ]
        decay_b = [torch.pow(torch.tensor(c, device=fft_dev, dtype=work_dtype), half_idx) for c in HILBERT_B_SQ]
        m_plus_1 = (idx_c.to(work_dtype) + 1.0).view(1, 1, chunk_len)
        decay_lp = torch.pow(a_tone.view(batch_size, 1, 1), m_plus_1)

        ap_a_w1 = [torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype) for _ in range(4)]
        ap_a_w2 = [torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype) for _ in range(4)]
        ap_b_w1 = [torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype) for _ in range(4)]
        ap_b_w2 = [torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype) for _ in range(4)]
        a_last = torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype)
        lp_last = torch.zeros((batch_size, 2, 1), device=fft_dev, dtype=work_dtype)
        prev_wet = torch.zeros((batch_size, 2, chunk_len), device=fft_dev, dtype=work_dtype)

        wet_chunks = []
        for start in range(0, length, delay_samples):
            end = min(start + delay_samples, length)
            l_cur = end - start
            x_c = x_work[:, :, start:end]
            u_c = 1.5 * torch.tanh((x_c + fb_3d * prev_wet[:, :, :l_cur]) / 1.5)

            ev = even_mask[:, :, :l_cur]
            od = odd_mask[:, :, :l_cur]

            va = u_c
            for k in range(4):
                c = HILBERT_A_SQ[k]
                y_zs = torch.fft.irfft(torch.fft.rfft(va, n=n_fft) * h_a_stages[k], n=n_fft)[..., :l_cur]
                zi = (ap_a_w1[k] * ev + ap_a_w2[k] * od) * decay_a[k][:, :, :l_cur]
                yo = y_zs + zi
                if l_cur >= 2:
                    ap_a_w1[k] = -va[..., -2:-1] + c * yo[..., -2:-1]
                    ap_a_w2[k] = -va[..., -1:] + c * yo[..., -1:]
                va = yo
            im_c = torch.cat([a_last, va[..., :-1]], dim=-1)
            a_last = va[..., -1:]

            vb = u_c
            for k in range(4):
                c = HILBERT_B_SQ[k]
                y_zs = torch.fft.irfft(torch.fft.rfft(vb, n=n_fft) * h_b_stages[k], n=n_fft)[..., :l_cur]
                zi = (ap_b_w1[k] * ev + ap_b_w2[k] * od) * decay_b[k][:, :, :l_cur]
                yo = y_zs + zi
                if l_cur >= 2:
                    ap_b_w1[k] = -vb[..., -2:-1] + c * yo[..., -2:-1]
                    ap_b_w2[k] = -vb[..., -1:] + c * yo[..., -1:]
                vb = yo
            re_c = vb

            s_c = re_c * cos_all[:, :, start:end] - im_c * sin_all[:, :, start:end]
            lp_zs = torch.fft.irfft(torch.fft.rfft(s_c, n=n_fft) * h_lp, n=n_fft)[..., :l_cur]
            wet_c = lp_zs + lp_last * decay_lp[:, :, :l_cur]
            lp_last = wet_c[..., -1:]
            prev_wet = wet_c
            wet_chunks.append(wet_c)

        wet_all = torch.cat(wet_chunks, dim=-1)
        y_wet = from_fft_work(wet_all, dev, dtype)

    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x + mix_3d * y_wet
    return restore_shape(out, orig_shape)
