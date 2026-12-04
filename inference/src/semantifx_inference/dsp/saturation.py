import math
from typing import Any, Dict, Mapping, Tuple

import torch
import torch.nn.functional as F

from .._generated_effects import HALFBAND_FIR_31, HALFBAND_GROUP_DELAY_1X, XORSHIFT32_SEEDS
from .common import (
    ensure_stereo_batch,
    fft_device_and_dtype,
    from_fft_work,
    get_twiddles,
    next_pow2,
    param_tensor,
    restore_shape,
    to_fft_work,
    xorshift32_uniform,
)

GRIT_STEP = 0.125
HISS_GAIN = 0.018
HISS_GATE_FLOOR = 0.003
FUZZ_SLOPE = 2.5

_HISS_CACHE: Dict[Tuple[int, float, str, torch.dtype], torch.Tensor] = {}


def _topology_weights(topology: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_tube = torch.clamp(1.0 - 2.0 * topology, 0.0, 1.0)
    w_fuzz = torch.clamp(2.0 * topology - 1.0, 0.0, 1.0)
    w_tape = 1.0 - w_tube - w_fuzz
    return w_tube, w_tape, w_fuzz


def _waveshape(v: torch.Tensor, w_tube: torch.Tensor, w_tape: torch.Tensor, w_fuzz: torch.Tensor) -> torch.Tensor:
    tube_arg = 0.8 * v + 0.22 * (v * v) / (1.0 + torch.sqrt(v * v + 0.04))
    y_tube = torch.tanh(tube_arg)
    y_tape = torch.tanh(v)
    y_fuzz = (2.0 / math.pi) * torch.atan(FUZZ_SLOPE * v)
    return w_tube * y_tube + w_tape * y_tape + w_fuzz * y_fuzz


def _makeup_gain(drive_lin: torch.Tensor, w_tube: torch.Tensor, w_tape: torch.Tensor, w_fuzz: torch.Tensor) -> torch.Tensor:
    s_topo = 0.8 * w_tube + 1.0 * w_tape + (2.0 * FUZZ_SLOPE / math.pi) * w_fuzz
    return 1.0 / (s_topo * torch.pow(1.0 + 0.35 * (drive_lin - 1.0), 0.72))


def _pink_hiss_tensor(
    length: int,
    sample_rate: float,
    fft_dev: torch.device,
    work_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    key = (length, float(sample_rate), str(fft_dev), work_dtype)
    cached = _HISS_CACHE.get(key)
    if cached is not None:
        return cached
    noise_l = xorshift32_uniform(XORSHIFT32_SEEDS["saturation_hiss_left"], length)
    noise_r = xorshift32_uniform(XORSHIFT32_SEEDS["saturation_hiss_right"], length)
    white = torch.stack(
        [
            torch.from_numpy(noise_l),
            torch.from_numpy(noise_r),
        ],
        dim=0,
    ).to(device=fft_dev, dtype=work_dtype)

    sr = float(sample_rate)
    n_fft = next_pow2(length + math.ceil(0.5 * sr))
    z_inv1_2d, _ = get_twiddles(n_fft, sr, fft_dev, work_dtype)
    z_inv1 = z_inv1_2d.squeeze(0)

    a_lp = math.exp(-2.0 * math.pi * 2200.0 / sr)
    h_lp = (1.0 - a_lp) / (1.0 - a_lp * z_inv1)
    a_hp = math.exp(-2.0 * math.pi * 300.0 / sr)
    h_hp = (0.5 * (1.0 + a_hp)) * (1.0 - z_inv1) / (1.0 - a_hp * z_inv1)
    pink = torch.fft.irfft(torch.fft.rfft(white, n=n_fft) * (h_lp * h_hp), n=n_fft)[..., :length]
    _HISS_CACHE[key] = pink
    return pink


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

    drive_db = torch.clamp(param_tensor(params, "drive_db", 12.0, batch_size, dev, dtype), 0.0, 36.0)
    topology = torch.clamp(param_tensor(params, "topology", 0.35, batch_size, dev, dtype), 0.0, 1.0)
    asymmetry = torch.clamp(param_tensor(params, "asymmetry", 0.0, batch_size, dev, dtype), -0.4, 0.4)
    tone_hz = torch.clamp(
        param_tensor(params, "tone_hz", 12000.0, batch_size, fft_dev, work_dtype),
        800.0,
        min(18000.0, 0.46 * sr),
    )
    grit = torch.clamp(param_tensor(params, "grit", 0.0, batch_size, dev, dtype), 0.0, 1.0)
    raw_hiss = params.get("hiss", 0.0)
    hiss_is_zero = (
        not isinstance(raw_hiss, torch.Tensor) and float(raw_hiss) <= 0.0
    ) or (
        isinstance(raw_hiss, torch.Tensor)
        and not raw_hiss.requires_grad
        and float(raw_hiss.detach().max().item()) <= 0.0
    )
    hiss = (
        None
        if (fast and hiss_is_zero)
        else torch.clamp(param_tensor(params, "hiss", 0.0, batch_size, fft_dev, work_dtype), 0.0, 1.0)
    )
    mix = torch.clamp(param_tensor(params, "mix", 0.7, batch_size, dev, dtype), 0.0, 1.0)

    drive_lin = torch.pow(10.0, drive_db / 20.0).view(batch_size, 1, 1)
    topo_3d = topology.view(batch_size, 1, 1)
    asym_3d = asymmetry.view(batch_size, 1, 1)
    grit_3d = grit.view(batch_size, 1, 1)
    w_tube, w_tape, w_fuzz = _topology_weights(topo_3d)

    if fast:
        x_dry_delayed = F.pad(x, (HALFBAND_GROUP_DELAY_1X, 0))[..., :length]
        u = x_dry_delayed * drive_lin
        y_shaped = _waveshape(u + asym_3d, w_tube, w_tape, w_fuzz) - _waveshape(asym_3d, w_tube, w_tape, w_fuzz)
        y_grit = y_shaped - grit_3d * (GRIT_STEP / (2.0 * math.pi)) * torch.sin((2.0 * math.pi / GRIT_STEP) * y_shaped)
        y_down = y_grit * _makeup_gain(drive_lin, w_tube, w_tape, w_fuzz)
    else:
        fir = torch.tensor(HALFBAND_FIR_31, device=dev, dtype=dtype)
        w_up = (2.0 * fir).view(1, 1, 31).expand(2, 1, 31)
        w_down = fir.view(1, 1, 31).expand(2, 1, 31)
        y_up = F.conv_transpose1d(x, w_up, stride=2, groups=2)[..., : 2 * length]
        u = y_up * drive_lin
        y_shaped = _waveshape(u + asym_3d, w_tube, w_tape, w_fuzz) - _waveshape(asym_3d, w_tube, w_tape, w_fuzz)
        y_grit = y_shaped - grit_3d * (GRIT_STEP / (2.0 * math.pi)) * torch.sin((2.0 * math.pi / GRIT_STEP) * y_shaped)
        y_scaled = y_grit * _makeup_gain(drive_lin, w_tube, w_tape, w_fuzz)
        y_down = F.conv1d(F.pad(y_scaled, (30, 0)), w_down, stride=2, groups=2)
        x_dry_delayed = F.pad(x, (HALFBAND_GROUP_DELAY_1X, 0))[..., :length]

    pad_s = 0.5 if fast else 1.0
    n_fft = next_pow2(length + math.ceil(pad_s * sr))
    z_inv1, _ = get_twiddles(n_fft, sr, fft_dev, work_dtype)

    r_dc = math.exp(-2.0 * math.pi * 20.0 / sr)
    h_dc = (0.5 * (1.0 + r_dc)) * (1.0 - z_inv1) / (1.0 - r_dc * z_inv1)
    a_tone = torch.exp(-2.0 * math.pi * tone_hz / sr).unsqueeze(1)
    h_tone = (1.0 - a_tone) / (1.0 - a_tone * z_inv1)
    h_post = (h_dc * h_tone).unsqueeze(1)

    y_work = to_fft_work(y_down, fft_dev, work_dtype)
    y_filtered = torch.fft.irfft(torch.fft.rfft(y_work, n=n_fft) * h_post, n=n_fft)[..., :length]

    if hiss is not None:
        dry_work = to_fft_work(x_dry_delayed, fft_dev, work_dtype)
        abs_in = torch.maximum(dry_work[:, 0, :].abs(), dry_work[:, 1, :].abs())
        a_env = math.exp(-2.0 * math.pi * 4.0 / sr)
        h_env = (1.0 - a_env) / (1.0 - a_env * z_inv1)
        env = torch.fft.irfft(torch.fft.rfft(abs_in, n=n_fft) * h_env, n=n_fft)[..., :length]
        env = torch.clamp(env, min=0.0)
        gate = (env / (env + HISS_GATE_FLOOR)).unsqueeze(1)
        pink = _pink_hiss_tensor(length, sr, fft_dev, work_dtype).unsqueeze(0)
        y_wet_work = y_filtered + hiss.view(batch_size, 1, 1) * HISS_GAIN * gate * pink
    else:
        y_wet_work = y_filtered

    y_wet = from_fft_work(y_wet_work, dev, dtype)
    mix_3d = mix.view(batch_size, 1, 1)
    out = (1.0 - mix_3d) * x_dry_delayed + mix_3d * y_wet
    return restore_shape(out, orig_shape)
