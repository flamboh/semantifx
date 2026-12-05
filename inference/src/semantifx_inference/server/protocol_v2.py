import base64
import io
import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from pydantic import BaseModel, Field
from scipy.signal import resample_poly

from ..ml.clap_frontend import CLAP_SAMPLE_RATE


class AnalyzeRequestV2(BaseModel):
    request_id: str = Field(default="")
    capture_id: str = Field(default="")
    base_revision: int = Field(default=0)
    mode: Literal["shape", "refine"] = Field(default="shape")
    prompt: str
    audio_b64: str
    audio_format: Literal["wav", "f32le"] = Field(default="wav")
    sample_rate: int = Field(default=CLAP_SAMPLE_RATE)
    channels: int = Field(default=2)
    current_chain: Optional[List[Dict[str, Any]]] = Field(default=None)
    optimize: bool = Field(default=True)
    steps: Optional[int] = Field(default=None)
    explore: float = Field(default=0.0)
    deep_polish: bool = Field(default=True)
    avoid_chains: List[List[Dict[str, Any]]] = Field(default_factory=list)


class AnalyzeResponseV2(BaseModel):
    request_id: str
    capture_id: str
    base_revision: int
    mode: str
    chain: List[Dict[str, Any]]
    ab_makeup_db: float
    engineer_note: str
    qwen_intent: str = ""
    analyzed_window_start_s: float = 0.0
    analyzed_window_end_s: float = 0.0
    source: str
    accepted_optimization: bool
    scores: Dict[str, Any]
    preview_latency_ms: float
    latency_ms: float
    qwen_used: bool = False
    qwen_latency_ms: Optional[float] = None
    feedback_token: str = ""


class TasteFeedbackRequest(BaseModel):
    feedback_token: str = Field(default="", max_length=128)
    request_id: str = Field(default="", max_length=128)
    capture_id: str = Field(default="", max_length=64)
    prompt: str = Field(default="", max_length=512)
    mode: Literal["shape", "refine"] = Field(default="shape")
    explore: bool = Field(default=False)
    suggested_chain: List[Dict[str, Any]] = Field(default_factory=list, max_length=32)
    settled_chain: List[Dict[str, Any]] = Field(default_factory=list, max_length=32)
    signal_type: Literal["settled_edit", "accepted_as_is", "rejected_preview"]
    dwell_s: float = Field(default=0.0, ge=0.0, le=86400.0)
    edit_delta_l2: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class TastePreferencesRequest(BaseModel):
    taste_logging_enabled: bool


def decode_audio_payload(
    audio_b64: str,
    audio_format: str = "wav",
    sample_rate: int = CLAP_SAMPLE_RATE,
    channels: int = 2,
    target_sr: int = CLAP_SAMPLE_RATE,
) -> Tuple[torch.Tensor, int]:
    raw = base64.b64decode(audio_b64)
    if audio_format == "wav":
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        arr = data.T
    else:
        flat = np.frombuffer(raw, dtype=np.float32)
        ch = max(1, int(channels))
        n_frames = flat.size // ch
        arr = flat[: n_frames * ch].reshape(n_frames, ch).T.copy()
        sr = int(sample_rate)

    if arr.shape[0] == 1:
        arr = np.repeat(arr, 2, axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2]

    if sr != target_sr and arr.shape[1] > 0:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        arr = resample_poly(arr, up, down, axis=1).astype(np.float32, copy=False)
        sr = target_sr

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)), int(sr)


def encode_wav_b64(audio: torch.Tensor, sr: int = CLAP_SAMPLE_RATE) -> str:
    arr = audio.detach().cpu().float().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] <= 2:
        arr = arr.T
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="FLOAT")
    return base64.b64encode(buf.getvalue()).decode("ascii")
