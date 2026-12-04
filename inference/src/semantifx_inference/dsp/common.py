from collections import OrderedDict
import math
from typing import Any, Mapping, Tuple

import numpy as np
import torch

_TWIDDLE_CACHE: "OrderedDict[Tuple[int, float, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]" = OrderedDict()
_TWIDDLE_CACHE_MAX = 64


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def ensure_stereo_batch(audio: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    orig_shape = tuple(audio.shape)
    if audio.ndim == 3:
        if audio.shape[1] == 2:
            return audio, orig_shape
        if audio.shape[1] == 1:
            return audio.repeat(1, 2, 1), orig_shape
        raise ValueError("Expected stereo or mono audio, got shape %r" % (orig_shape,))
    if audio.ndim == 2:
        if audio.shape[0] == 2:
            return audio.unsqueeze(0), orig_shape
        if audio.shape[0] == 1:
            return audio.repeat(2, 1).unsqueeze(0), orig_shape
        raise ValueError("Expected (2, T) or (1, T) audio, got shape %r" % (orig_shape,))
    if audio.ndim == 1:
        return audio.unsqueeze(0).unsqueeze(0).repeat(1, 2, 1), orig_shape
    raise ValueError("Expected 1D, 2D, or 3D audio tensor, got shape %r" % (orig_shape,))


def restore_shape(audio: torch.Tensor, orig_shape: Tuple[int, ...]) -> torch.Tensor:
    if len(orig_shape) == 3:
        if orig_shape[1] == 1:
            return audio.mean(dim=1, keepdim=True)
        return audio
    if len(orig_shape) == 2:
        if orig_shape[0] == 1:
            return audio[0].mean(dim=0, keepdim=True)
        return audio[0]
    return audio[0].mean(dim=0)


def fft_device_for(device: torch.device) -> torch.device:
    if device.type == "mps":
        return torch.device("cpu")
    return device


def fft_device_and_dtype(device: torch.device, fast: bool = False) -> Tuple[torch.device, torch.dtype, torch.dtype]:
    if fast:
        return device, torch.float32, torch.complex64
    return fft_device_for(device), torch.float64, torch.complex128


def to_fft_f64(tensor: torch.Tensor, target_device: torch.device) -> torch.Tensor:
    if tensor.device != target_device:
        return tensor.to(target_device).to(torch.float64)
    return tensor.to(torch.float64)


def from_fft_f64(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if tensor.device != device:
        return tensor.to(dtype).to(device)
    return tensor.to(dtype)


def to_fft_work(tensor: torch.Tensor, target_device: torch.device, work_dtype: torch.dtype) -> torch.Tensor:
    if tensor.device == target_device and tensor.dtype == work_dtype:
        return tensor
    if tensor.device != target_device:
        return tensor.to(target_device).to(work_dtype)
    return tensor.to(work_dtype)


def from_fft_work(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if tensor.device == device and tensor.dtype == dtype:
        return tensor
    if tensor.device != device:
        return tensor.to(dtype).to(device)
    return tensor.to(dtype)


def get_freq_grid(
    n_fft: int,
    sample_rate: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (int(n_fft), float(sample_rate), str(device), dtype)
    cached = _TWIDDLE_CACHE.get(key)
    if cached is not None:
        _TWIDDLE_CACHE.move_to_end(key)
        return cached
    freqs = torch.fft.rfftfreq(int(n_fft), d=1.0, device=device, dtype=dtype)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    z_inv1 = torch.complex(torch.cos(omega), -torch.sin(omega))
    z_inv2 = z_inv1 * z_inv1
    half_w = 0.5 * omega
    sh = torch.sin(half_w)
    ch = torch.cos(half_w)
    one_m_z = torch.complex(2.0 * sh * sh, 2.0 * sh * ch)
    one_p_z = torch.complex(2.0 * ch * ch, -2.0 * sh * ch)
    omz2 = one_m_z * one_m_z
    opz2 = one_p_z * one_p_z
    omz_opz = one_m_z * one_p_z
    val = (omega, z_inv1, z_inv2, omz2, opz2, omz_opz)
    _TWIDDLE_CACHE[key] = val
    while len(_TWIDDLE_CACHE) > _TWIDDLE_CACHE_MAX:
        _TWIDDLE_CACHE.popitem(last=False)
    return val


def get_twiddles(
    n_fft: int,
    sample_rate: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _omega, z_inv1, z_inv2, _omz2, _opz2, _omz_opz = get_freq_grid(n_fft, sample_rate, device, dtype)
    return z_inv1, z_inv2


def param_tensor(
    params: Mapping[str, Any],
    name: str,
    default: float,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    val = params.get(name, default)
    if isinstance(val, torch.Tensor):
        if val.device != device:
            t = val.to(device).to(dtype)
        else:
            t = val.to(dtype)
        if t.ndim == 0:
            return t.expand(batch_size)
        if t.ndim == 1 and t.shape[0] == 1:
            return t.expand(batch_size)
        if t.ndim == 1 and t.shape[0] == batch_size:
            return t
        return t.reshape(batch_size)
    return torch.full((batch_size,), float(val), device=device, dtype=dtype)


def eval_biquad_freqz(
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    z_inv1: torch.Tensor,
    z_inv2: torch.Tensor,
) -> torch.Tensor:
    num = b0 + b1 * z_inv1 + b2 * z_inv2
    den = a0 + a1 * z_inv1 + a2 * z_inv2
    return num / den


def xorshift32_uniform(seed: int, length: int) -> np.ndarray:
    idx = np.arange(1, length + 1, dtype=np.uint32)
    s = (np.uint32(seed) + idx * np.uint32(0x9E3779B9)).astype(np.uint32)
    s = np.where(s == 0, np.uint32(0x6D2B79F5), s)
    for _ in range(4):
        s ^= (s << np.uint32(13))
        s ^= (s >> np.uint32(17))
        s ^= (s << np.uint32(5))
    return s.astype(np.float64) / 2147483648.0 - 1.0


def xorshift32_gaussian_clt12(seed: int, length: int) -> np.ndarray:
    idx = np.arange(1, length + 1, dtype=np.uint32)
    s = (np.uint32(seed) + idx * np.uint32(0x9E3779B9)).astype(np.uint32)
    s = np.where(s == 0, np.uint32(0x6D2B79F5), s)
    for _ in range(3):
        s ^= (s << np.uint32(13))
        s ^= (s >> np.uint32(17))
        s ^= (s << np.uint32(5))
    acc = np.zeros(length, dtype=np.float64)
    for _ in range(12):
        s ^= (s << np.uint32(13))
        s ^= (s >> np.uint32(17))
        s ^= (s << np.uint32(5))
        acc += s.astype(np.float64) / 4294967296.0
    return acc - 6.0


def lagrange4_weights(mu: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m1 = mu - 1.0
    m2 = mu - 2.0
    m3 = mu - 3.0
    l0 = -(m1 * m2 * m3) / 6.0
    l1 = (mu * m2 * m3) / 2.0
    l2 = -(mu * m1 * m3) / 2.0
    l3 = (mu * m1 * m2) / 6.0
    return l0, l1, l2, l3
