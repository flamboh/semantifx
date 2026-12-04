import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CLAP_MODEL_ID = "laion/larger_clap_music_and_speech"
CLAP_SAMPLE_RATE = 48000
CLAP_N_FFT = 1024
CLAP_HOP_LENGTH = 480
CLAP_N_MELS = 64
CLAP_FMIN = 50.0
CLAP_FMAX = 14000.0
CLAP_MAX_SAMPLES = 480000
CLAP_EMBED_DIM = 512

AUDIO_STATS_KEYS = (
    "rms",
    "rms_db",
    "crest_factor",
    "crest_factor_db",
    "spectral_centroid",
    "spectral_rolloff",
    "low_band_ratio",
    "mid_band_ratio",
    "high_band_ratio",
    "side_mid_ratio",
    "stereo_width",
    "lr_correlation",
)


def _hertz_to_mel_slaney(freq: torch.Tensor) -> torch.Tensor:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / math.log(6.4)
    linear = 3.0 * freq / 200.0
    log_region = min_log_mel + torch.log(torch.clamp_min(freq, min_log_hertz) / min_log_hertz) * logstep
    return torch.where(freq >= min_log_hertz, log_region, linear)


def _mel_to_hertz_slaney(mels: torch.Tensor) -> torch.Tensor:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = math.log(6.4) / 27.0
    linear = 200.0 * mels / 3.0
    log_region = min_log_hertz * torch.exp(logstep * (mels - min_log_mel))
    return torch.where(mels >= min_log_mel, log_region, linear)


def build_slaney_mel_filterbank(
    num_frequency_bins: int = (CLAP_N_FFT >> 1) + 1,
    num_mel_filters: int = CLAP_N_MELS,
    min_frequency: float = CLAP_FMIN,
    max_frequency: float = CLAP_FMAX,
    sampling_rate: int = CLAP_SAMPLE_RATE,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    mel_min = _hertz_to_mel_slaney(torch.tensor(float(min_frequency), dtype=torch.float64))
    mel_max = _hertz_to_mel_slaney(torch.tensor(float(max_frequency), dtype=torch.float64))
    mel_freqs = torch.linspace(mel_min.item(), mel_max.item(), num_mel_filters + 2, dtype=torch.float64)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = torch.linspace(0.0, float(sampling_rate // 2), num_frequency_bins, dtype=torch.float64)

    filter_diff = filter_freqs[1:] - filter_freqs[:-1]
    slopes = filter_freqs.unsqueeze(0) - fft_freqs.unsqueeze(1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = torch.clamp_min(torch.minimum(down_slopes, up_slopes), 0.0)

    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters = mel_filters * enorm.unsqueeze(0)
    return mel_filters.to(device=device, dtype=dtype)


class DifferentiableClapFrontend(nn.Module):
    def __init__(
        self,
        sampling_rate: int = CLAP_SAMPLE_RATE,
        feature_size: int = CLAP_N_MELS,
        n_fft: int = CLAP_N_FFT,
        hop_length: int = CLAP_HOP_LENGTH,
        frequency_min: float = CLAP_FMIN,
        frequency_max: float = CLAP_FMAX,
        nb_max_samples: int = CLAP_MAX_SAMPLES,
        padding: str = "repeatpad",
        mel_floor: float = 1e-10,
        top_db: float | None = None,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        self.sampling_rate = int(sampling_rate)
        self.feature_size = int(feature_size)
        self.n_fft = int(n_fft)
        self.nb_frequency_bins = (self.n_fft >> 1) + 1
        self.hop_length = int(hop_length)
        self.frequency_min = float(frequency_min)
        self.frequency_max = float(frequency_max)
        self.nb_max_samples = int(nb_max_samples)
        self.padding = padding
        self.mel_floor = float(mel_floor)
        self.top_db = top_db
        self.high_precision = bool(high_precision)

        window_f64 = torch.hann_window(self.n_fft, periodic=True, dtype=torch.float64)
        mel_f64 = build_slaney_mel_filterbank(
            num_frequency_bins=self.nb_frequency_bins,
            num_mel_filters=self.feature_size,
            min_frequency=self.frequency_min,
            max_frequency=self.frequency_max,
            sampling_rate=self.sampling_rate,
            dtype=torch.float64,
        )
        self.register_buffer("hann_window", window_f64.to(torch.float32), persistent=False)
        self.register_buffer("mel_filters", mel_f64.to(torch.float32), persistent=False)
        self._window_f64_cpu = window_f64
        self._mel_f64_cpu = mel_f64
        self._f64_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_dsp_tensors(self, device: torch.device, use_f64: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if not use_f64:
            return (
                self.hann_window.to(device=device, dtype=torch.float32),
                self.mel_filters.to(device=device, dtype=torch.float32),
            )
        cached = self._f64_cache.get(device)
        if cached is None:
            cached = (
                self._window_f64_cpu.to(device=device, dtype=torch.float64),
                self._mel_f64_cpu.to(device=device, dtype=torch.float64),
            )
            self._f64_cache[device] = cached
        return cached

    def to_mono(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 1:
            return audio.unsqueeze(0)
        if audio.ndim == 2:
            return audio
        if audio.ndim == 3:
            return audio.mean(dim=1)
        raise ValueError(f"Expected 1D, 2D, or 3D audio tensor, got shape {tuple(audio.shape)}")

    def pad_or_crop(
        self,
        mono: torch.Tensor,
        crop_mode: str = "start",
        crop_offset: int | None = None,
        padding: str | None = None,
    ) -> torch.Tensor:
        length = mono.shape[-1]
        if length == 0:
            raise ValueError("Audio waveform cannot be empty.")
        max_len = self.nb_max_samples
        pad_mode = self.padding if padding is None else padding

        if length > max_len:
            if crop_offset is not None:
                if crop_offset < 0 or crop_offset + max_len > length:
                    raise ValueError(
                        f"crop_offset={crop_offset} out of range for length={length} and max_len={max_len}"
                    )
                offset = crop_offset
            elif crop_mode == "start":
                offset = 0
            elif crop_mode == "center":
                offset = (length - max_len) // 2
            else:
                raise ValueError(f"Unsupported crop_mode: {crop_mode!r}")
            return mono[:, offset : offset + max_len]

        if length < max_len:
            if pad_mode == "repeat":
                n_repeat = max_len // length
                repeated = mono.repeat(1, n_repeat + 1)
                return repeated[:, :max_len]
            if pad_mode == "repeatpad":
                n_repeat = max_len // length
                repeated = mono.repeat(1, n_repeat)
                rem = max_len - repeated.shape[-1]
                if rem > 0:
                    repeated = F.pad(repeated, (0, rem), mode="constant", value=0.0)
                return repeated
            if pad_mode == "pad":
                return F.pad(mono, (0, max_len - length), mode="constant", value=0.0)
            raise ValueError(f"Unsupported padding mode: {pad_mode!r}")

        return mono

    def forward(
        self,
        audio: torch.Tensor,
        crop_mode: str = "start",
        crop_offset: int | None = None,
        padding: str | None = None,
    ) -> torch.Tensor:
        mono = self.to_mono(audio)
        prepared = self.pad_or_crop(mono, crop_mode=crop_mode, crop_offset=crop_offset, padding=padding)

        use_f64 = self.high_precision and prepared.device.type != "mps"
        work_dtype = torch.float64 if use_f64 else torch.float32
        window, mel_filters = self._get_dsp_tensors(prepared.device, use_f64)

        x = prepared.to(work_dtype)
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        power_spec = stft.real.square() + stft.imag.square()
        mel_spec = torch.matmul(power_spec.transpose(-1, -2), mel_filters)
        mel_spec = torch.clamp_min(mel_spec, self.mel_floor)
        log_mel_db = 10.0 * torch.log10(mel_spec)

        if self.top_db is not None:
            max_db = log_mel_db.amax(dim=(-2, -1), keepdim=True)
            log_mel_db = torch.maximum(log_mel_db, max_db - self.top_db)

        out_dtype = audio.dtype if audio.dtype in (torch.float32, torch.float64) else torch.float32
        return log_mel_db.unsqueeze(1).to(out_dtype)


class DifferentiableClapModel(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        tokenizer=None,
        frontend: DifferentiableClapFrontend | None = None,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.frontend = frontend if frontend is not None else DifferentiableClapFrontend()
        self.model = model
        self.tokenizer = tokenizer
        if freeze:
            for param in self.model.parameters():
                param.requires_grad_(False)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_CLAP_MODEL_ID,
        device: str | torch.device | None = None,
        local_files_only: bool = False,
        freeze: bool = True,
        high_precision: bool = True,
    ) -> "DifferentiableClapModel":
        from transformers import AutoTokenizer, ClapModel

        model = ClapModel.from_pretrained(model_id, local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        frontend = DifferentiableClapFrontend(high_precision=high_precision)
        instance = cls(model=model, tokenizer=tokenizer, frontend=frontend, freeze=freeze)
        if device is not None:
            instance = instance.to(device)
        return instance

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def train(self, mode: bool = True) -> "DifferentiableClapModel":
        super().train(mode)
        self.model.eval()
        return self

    def encode_mel(self, input_features: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        model_dtype = next(self.model.parameters()).dtype
        feats = input_features.to(dtype=model_dtype)
        if normalize:
            out = self.model.get_audio_features(input_features=feats)
            return out.pooler_output if hasattr(out, "pooler_output") else out
        audio_out = self.model.audio_model(input_features=feats)
        return self.model.audio_projection(audio_out.pooler_output)

    def encode_audio(
        self,
        audio: torch.Tensor,
        crop_mode: str = "start",
        crop_offset: int | None = None,
        padding: str | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        input_features = self.frontend(
            audio,
            crop_mode=crop_mode,
            crop_offset=crop_offset,
            padding=padding,
        )
        return self.encode_mel(input_features, normalize=normalize)

    @torch.no_grad()
    def encode_text(self, texts: str | Sequence[str], normalize: bool = True) -> torch.Tensor:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded on this DifferentiableClapModel.")
        text_list = [texts] if isinstance(texts, str) else list(texts)
        encoded = self.tokenizer(text_list, padding=True, truncation=True, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        if normalize:
            out = self.model.get_text_features(**encoded)
            return out.pooler_output if hasattr(out, "pooler_output") else out
        text_out = self.model.text_model(**encoded)
        return self.model.text_projection(text_out.pooler_output)


def _as_stereo_batch(audio: torch.Tensor) -> torch.Tensor:
    if audio.ndim == 1:
        mono = audio.unsqueeze(0).unsqueeze(0)
        return mono.repeat(1, 2, 1)
    if audio.ndim == 2:
        if audio.shape[0] == 2:
            return audio.unsqueeze(0)
        if audio.shape[0] == 1:
            return audio.unsqueeze(0).repeat(1, 2, 1)
        return audio.unsqueeze(1).repeat(1, 2, 1)
    if audio.ndim == 3:
        if audio.shape[1] == 2:
            return audio
        if audio.shape[1] == 1:
            return audio.repeat(1, 2, 1)
        mono = audio.mean(dim=1, keepdim=True)
        return mono.repeat(1, 2, 1)
    raise ValueError(f"Expected 1D, 2D, or 3D audio tensor, got shape {tuple(audio.shape)}")


def extract_audio_stats(
    stereo_audio: torch.Tensor,
    sr: int = CLAP_SAMPLE_RATE,
    n_fft: int = 2048,
    hop_length: int = 512,
    rolloff_percent: float = 0.85,
    rolloff_temperature: float = 0.01,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    stereo = _as_stereo_batch(stereo_audio)
    dtype = stereo.dtype
    device = stereo.device

    rms = torch.sqrt(stereo.square().mean(dim=(-2, -1)) + eps)
    rms_db = 20.0 * torch.log10(rms + eps)
    peak = stereo.abs().amax(dim=(-2, -1))
    crest_factor = peak / (rms + eps)
    crest_factor_db = 20.0 * torch.log10(crest_factor + eps)

    left = stereo[:, 0, :]
    right = stereo[:, 1, :]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    mid_energy = mid.square().mean(dim=-1)
    side_energy = side.square().mean(dim=-1)
    side_mid_ratio = side_energy / (mid_energy + eps)
    stereo_width = side_energy / (mid_energy + side_energy + eps)

    left_c = left - left.mean(dim=-1, keepdim=True)
    right_c = right - right.mean(dim=-1, keepdim=True)
    left_norm = torch.sqrt(left_c.square().sum(dim=-1) + eps)
    right_norm = torch.sqrt(right_c.square().sum(dim=-1) + eps)
    lr_correlation = (left_c * right_c).sum(dim=-1) / (left_norm * right_norm)

    effective_n_fft = min(n_fft, max(16, int(stereo.shape[-1])))
    effective_hop = min(hop_length, max(1, effective_n_fft // 4))
    window = torch.hann_window(effective_n_fft, periodic=True, device=device, dtype=dtype)
    batch_size = stereo.shape[0]
    stft = torch.stft(
        stereo.reshape(batch_size * 2, -1),
        n_fft=effective_n_fft,
        hop_length=effective_hop,
        win_length=effective_n_fft,
        window=window,
        center=True,
        pad_mode="reflect",
        onesided=True,
        return_complex=True,
    )
    power_spec = (stft.real.square() + stft.imag.square()).reshape(batch_size, 2, stft.shape[-2], stft.shape[-1])
    mean_power = power_spec.mean(dim=(1, 3))
    mean_mag = torch.sqrt(mean_power + eps)

    num_bins = mean_power.shape[-1]
    freqs = torch.linspace(0.0, float(sr) * 0.5, num_bins, device=device, dtype=dtype)
    bin_hz = (float(sr) * 0.5) / max(1, num_bins - 1)

    mag_sum = mean_mag.sum(dim=-1) + eps
    spectral_centroid = (mean_mag * freqs.unsqueeze(0)).sum(dim=-1) / mag_sum

    power_sum = mean_power.sum(dim=-1, keepdim=True) + eps
    cdf = torch.cumsum(mean_power, dim=-1) / power_sum
    rolloff_weights = torch.sigmoid((rolloff_percent - cdf) / rolloff_temperature)
    spectral_rolloff = torch.clamp(rolloff_weights.sum(dim=-1) * bin_hz, 0.0, float(sr) * 0.5)

    total_power = mean_power.sum(dim=-1) + eps
    low_mask = ((freqs >= 20.0) & (freqs < 250.0)).to(dtype)
    mid_mask = ((freqs >= 250.0) & (freqs < 4000.0)).to(dtype)
    high_mask = (freqs >= 4000.0).to(dtype)

    low_band_ratio = (mean_power * low_mask.unsqueeze(0)).sum(dim=-1) / total_power
    mid_band_ratio = (mean_power * mid_mask.unsqueeze(0)).sum(dim=-1) / total_power
    high_band_ratio = (mean_power * high_mask.unsqueeze(0)).sum(dim=-1) / total_power

    return {
        "rms": rms,
        "rms_db": rms_db,
        "crest_factor": crest_factor,
        "crest_factor_db": crest_factor_db,
        "spectral_centroid": spectral_centroid,
        "spectral_rolloff": spectral_rolloff,
        "low_band_ratio": low_band_ratio,
        "mid_band_ratio": mid_band_ratio,
        "high_band_ratio": high_band_ratio,
        "side_mid_ratio": side_mid_ratio,
        "stereo_width": stereo_width,
        "lr_correlation": lr_correlation,
    }


def audio_stats_to_vector(stats: dict[str, torch.Tensor], sr: int = CLAP_SAMPLE_RATE) -> torch.Tensor:
    nyquist = float(sr) * 0.5
    return torch.stack(
        [
            stats["rms_db"] / 60.0,
            stats["crest_factor_db"] / 30.0,
            stats["spectral_centroid"] / nyquist,
            stats["spectral_rolloff"] / nyquist,
            stats["low_band_ratio"],
            stats["mid_band_ratio"],
            stats["high_band_ratio"],
            torch.log1p(torch.clamp_min(stats["side_mid_ratio"], 0.0)),
            stats["stereo_width"],
            stats["lr_correlation"],
        ],
        dim=-1,
    )
