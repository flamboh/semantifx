import hashlib
import json
import math
import os
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .param_codec import (
    EFFECT_ORDER,
    PARAM_LIST,
    encode_chain,
    normalize_chain_params,
)

TASTE_SCHEMA_VERSION: int = 1
DEFAULT_MAX_RECORDS: int = 2000
DEFAULT_TRAIN_TRIGGER_MIN: int = 10
DEFAULT_TRAIN_TRIGGER_STEP: int = 10

VALID_SIGNAL_TYPES = frozenset({"settled_edit", "accepted_as_is", "rejected_preview"})
FORBIDDEN_AUDIO_KEYS = frozenset(
    {
        "audio",
        "audio_b64",
        "wav",
        "wav_b64",
        "pcm",
        "samples",
        "waveform",
        "window",
        "window_cpu",
        "dry_audio",
        "wet_audio",
    }
)


def default_semantifx_dir() -> Path:
    env_dir = os.environ.get("SEMANTIFX_HOME")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".semantifx"


def default_taste_log_path() -> Path:
    env_path = os.environ.get("SEMANTIFX_TASTE_LOG_PATH")
    if env_path:
        return Path(env_path).expanduser()
    return default_semantifx_dir() / "taste_log.jsonl"


def default_taste_adapter_path() -> Path:
    env_path = os.environ.get("SEMANTIFX_TASTE_ADAPTER_PATH")
    if env_path:
        return Path(env_path).expanduser()
    return default_semantifx_dir() / "personal_taste_adapter.pt"


def default_preferences_path() -> Path:
    env_path = os.environ.get("SEMANTIFX_PREFERENCES_PATH")
    if env_path:
        return Path(env_path).expanduser()
    return default_semantifx_dir() / "preferences.json"


def compute_schema_fingerprint() -> str:
    payload = [
        {
            "effect": eff,
            "name": pname,
            "min": float(spec["min"]),
            "max": float(spec["max"]),
            "scale": str(spec["scale"]),
            "clap": bool(spec["clap_optimizable"]),
        }
        for eff, pname, spec in PARAM_LIST
    ]
    raw = json.dumps({"effects": list(EFFECT_ORDER), "params": payload}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def compact_float_list(values: Any, decimals: int = 5) -> List[float]:
    if values is None:
        return []
    if isinstance(values, torch.Tensor):
        flat = values.detach().cpu().to(dtype=torch.float16).to(dtype=torch.float32).reshape(-1).tolist()
    else:
        flat = [float(x) for x in values]
    out: List[float] = []
    for x in flat:
        if math.isfinite(x):
            out.append(round(float(x), decimals))
        else:
            out.append(0.0)
    return out


def compute_chain_edit_delta_l2(
    suggested_chain: Sequence[Mapping[str, Any]],
    settled_chain: Sequence[Mapping[str, Any]],
) -> float:
    norm_s = normalize_chain_params(suggested_chain) if suggested_chain else []
    norm_t = normalize_chain_params(settled_chain) if settled_chain else []
    enc_s = encode_chain(norm_s)
    enc_t = encode_chain(norm_t)
    both_active = enc_s["instance_active_mask"] * enc_t["instance_active_mask"]
    diff_sq = float(((enc_t["instance_param_vec"] - enc_s["instance_param_vec"]).square() * both_active).sum().item())

    s_ids = [item["instance_id"] for item in norm_s]
    t_ids = [item["instance_id"] for item in norm_t]
    s_map = {item["instance_id"]: item for item in norm_s}
    t_map = {item["instance_id"]: item for item in norm_t}
    for iid in set(s_ids).symmetric_difference(set(t_ids)):
        diff_sq += 0.25
    for iid in set(s_ids).intersection(set(t_ids)):
        if bool(s_map[iid].get("bypassed", False)) != bool(t_map[iid].get("bypassed", False)):
            diff_sq += 0.16
        if s_ids.index(iid) != t_ids.index(iid):
            diff_sq += 0.0625
    return float(math.sqrt(max(0.0, diff_sq)))


def _chmod_0600(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _strip_forbidden_keys(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        clean: Dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_AUDIO_KEYS:
                continue
            clean[str(k)] = _strip_forbidden_keys(v)
        return clean
    if isinstance(obj, list):
        return [_strip_forbidden_keys(x) for x in obj]
    return obj


class TastePreferences:
    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path is not None else default_preferences_path()
        self._lock = threading.Lock()

    def is_logging_enabled(self) -> bool:
        with self._lock:
            if not self.path.exists():
                return True
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "taste_logging_enabled" in data:
                    return bool(data["taste_logging_enabled"])
            except Exception:
                return True
            return True

    def set_logging_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data: Dict[str, Any] = {}
            if self.path.exists():
                try:
                    loaded = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception:
                    data = {}
            data["taste_logging_enabled"] = bool(enabled)
            tmp_path = self.path.with_suffix(".tmp.%d" % os.getpid())
            tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            _chmod_0600(tmp_path)
            os.replace(tmp_path, self.path)
            _chmod_0600(self.path)
            return bool(enabled)


class FeedbackContextCache:
    def __init__(self, capacity: int = 128, ttl_s: float = 3600.0) -> None:
        self._capacity = max(1, int(capacity))
        self._ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._consumed: OrderedDict[Tuple[str, str], float] = OrderedDict()
        self._generation: int = 0

    def generation(self) -> int:
        with self._lock:
            return int(self._generation)

    def invalidate_all(self) -> int:
        with self._lock:
            self._generation += 1
            self._entries.clear()
            self._consumed.clear()
            return int(self._generation)

    def _evict_expired_locked(self, now: float) -> None:
        expired_keys = [k for k, v in self._entries.items() if now - float(v["created_at"]) > self._ttl_s]
        for k in expired_keys:
            self._entries.pop(k, None)
        expired_cons = [k for k, ts in self._consumed.items() if now - ts > self._ttl_s]
        for k in expired_cons:
            self._consumed.pop(k, None)

    def issue(self, context: Mapping[str, Any]) -> str:
        now = time.time()
        token = secrets.token_urlsafe(24)
        clean_ctx = _strip_forbidden_keys(dict(context))
        clean_ctx["created_at"] = now
        with self._lock:
            self._evict_expired_locked(now)
            clean_ctx["generation"] = self._generation
            self._entries[token] = clean_ctx
            self._entries.move_to_end(token)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
        return token

    def consume(self, token: str, signal_type: str) -> Tuple[Optional[Dict[str, Any]], str]:
        if not token:
            return None, "missing_token"
        now = time.time()
        with self._lock:
            self._evict_expired_locked(now)
            dedup_key = (token, signal_type)
            if dedup_key in self._consumed:
                return None, "duplicate"
            entry = self._entries.get(token)
            if entry is None:
                return None, "token_expired"
            if int(entry.get("generation", -1)) != self._generation:
                self._entries.pop(token, None)
                return None, "invalidated"
            self._entries.pop(token, None)
            self._consumed[dedup_key] = now
            while len(self._consumed) > self._capacity * 2:
                self._consumed.popitem(last=False)
            return dict(entry), "ok"


class TasteStore:
    def __init__(
        self,
        log_path: Optional[str | Path] = None,
        adapter_path: Optional[str | Path] = None,
        max_records: int = DEFAULT_MAX_RECORDS,
        train_trigger_min: int = DEFAULT_TRAIN_TRIGGER_MIN,
        train_trigger_step: int = DEFAULT_TRAIN_TRIGGER_STEP,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else default_taste_log_path()
        self.adapter_path = Path(adapter_path) if adapter_path is not None else default_taste_adapter_path()
        self.max_records = max(16, int(max_records))
        self.train_trigger_min = max(1, int(train_trigger_min))
        self.train_trigger_step = max(1, int(train_trigger_step))
        self._lock = threading.Lock()
        self._cached_counts: Optional[Dict[str, int]] = None
        self._cached_mtime_ns: int = -1

    def _compute_counts_locked(self) -> Dict[str, int]:
        counts = {
            "total_records": 0,
            "settled_edits": 0,
            "accepted_as_is": 0,
            "rejected_previews": 0,
        }
        if not self.log_path.exists():
            self._cached_counts = dict(counts)
            self._cached_mtime_ns = -1
            return counts
        try:
            st = self.log_path.stat()
            if self._cached_counts is not None and st.st_mtime_ns == self._cached_mtime_ns:
                return dict(self._cached_counts)
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    sig = str(rec.get("signal_type", ""))
                    if sig not in VALID_SIGNAL_TYPES:
                        continue
                    counts["total_records"] += 1
                    if sig == "settled_edit":
                        counts["settled_edits"] += 1
                    elif sig == "accepted_as_is":
                        counts["accepted_as_is"] += 1
                    elif sig == "rejected_preview":
                        counts["rejected_previews"] += 1
            self._cached_counts = dict(counts)
            self._cached_mtime_ns = st.st_mtime_ns
        except OSError:
            pass
        return counts

    def append(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        sig = str(record.get("signal_type", ""))
        if sig not in VALID_SIGNAL_TYPES:
            raise ValueError("Invalid signal_type: %s" % sig)
        for bad_key in FORBIDDEN_AUDIO_KEYS:
            if bad_key in record:
                raise ValueError("Raw audio field not permitted in taste store: %s" % bad_key)

        suggested = normalize_chain_params(record.get("suggested_chain") or [])
        settled = normalize_chain_params(record.get("settled_chain") or [])
        seed_raw = record.get("seed_chain")
        seed = normalize_chain_params(seed_raw) if seed_raw else []

        delta_val = record.get("edit_delta_l2")
        if delta_val is None or not math.isfinite(float(delta_val)):
            delta_f = compute_chain_edit_delta_l2(suggested, settled)
        else:
            delta_f = max(0.0, float(delta_val))

        clean_rec: Dict[str, Any] = {
            "schema_version": TASTE_SCHEMA_VERSION,
            "record_id": str(record.get("record_id") or secrets.token_hex(8)),
            "feedback_token": str(record.get("feedback_token") or ""),
            "timestamp": float(record.get("timestamp") or time.time()),
            "request_id": str(record.get("request_id") or "")[:128],
            "prompt": str(record.get("prompt") or "")[:512],
            "mode": str(record.get("mode") or "shape")[:32],
            "explore": bool(record.get("explore", False)),
            "source": str(record.get("source") or "")[:64],
            "candidate_index": max(0, int(record.get("candidate_index", 0))),
            "adapter_id": str(record.get("adapter_id") or "")[:64],
            "base_turbo_fingerprint": str(record.get("base_turbo_fingerprint") or "")[:64],
            "fx_clap_fingerprint": str(record.get("fx_clap_fingerprint") or "")[:64],
            "schema_fingerprint": str(record.get("schema_fingerprint") or compute_schema_fingerprint())[:64],
            "dry_stats": compact_float_list(record.get("dry_stats")),
            "dry_fx_emb": compact_float_list(record.get("dry_fx_emb")),
            "dry_van_emb": compact_float_list(record.get("dry_van_emb")),
            "text_emb": compact_float_list(record.get("text_emb")),
            "seed_chain": seed,
            "suggested_chain": suggested,
            "settled_chain": settled,
            "signal_type": sig,
            "dwell_s": max(0.0, float(record.get("dwell_s", 0.0))),
            "edit_delta_l2": round(delta_f, 6),
        }

        line = json.dumps(clean_rec, separators=(",", ":"))
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            _chmod_0600(self.log_path)
            self._cached_counts = None
            self._rotate_if_needed_locked()
        return clean_rec

    def _rotate_if_needed_locked(self) -> None:
        if not self.log_path.exists():
            return
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
            if len(lines) <= self.max_records:
                return
            trimmed = lines[-self.max_records :]
            tmp_path = self.log_path.with_suffix(".tmp.%d" % os.getpid())
            tmp_path.write_text("\n".join(trimmed) + "\n", encoding="utf-8")
            _chmod_0600(tmp_path)
            os.replace(tmp_path, self.log_path)
            _chmod_0600(self.log_path)
            self._cached_counts = None
        except OSError:
            pass

    def read_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            if not self.log_path.exists():
                return []
            records: List[Dict[str, Any]] = []
            try:
                with self.log_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            rec = json.loads(s)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(rec, dict) and str(rec.get("signal_type", "")) in VALID_SIGNAL_TYPES:
                            records.append(rec)
            except OSError:
                return []
            return records

    def clear(self, reset_adapter: bool = True) -> None:
        with self._lock:
            if self.log_path.exists():
                try:
                    self.log_path.unlink()
                except OSError:
                    pass
            self._cached_counts = None
            self._cached_mtime_ns = -1
            if reset_adapter and self.adapter_path.exists():
                try:
                    self.adapter_path.unlink()
                except OSError:
                    pass

    def stats(
        self,
        adapter_active: bool = False,
        adapter_needs_retrain: bool = False,
        edits_trained: int = 0,
        logging_enabled: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            counts = self._compute_counts_locked()
        settled = counts["settled_edits"]
        ready = settled >= self.train_trigger_min
        return {
            "total_records": counts["total_records"],
            "settled_edits": settled,
            "accepted_as_is": counts["accepted_as_is"],
            "rejected_previews": counts["rejected_previews"],
            "edits_collected": settled,
            "edits_trained": max(0, int(edits_trained)),
            "adapter_active": bool(adapter_active),
            "adapter_needs_retrain": bool(adapter_needs_retrain),
            "ready_to_train": bool(ready),
            "logging_enabled": bool(logging_enabled),
        }

    def should_auto_train(self, last_trained_settled_count: int) -> bool:
        with self._lock:
            counts = self._compute_counts_locked()
        settled = counts["settled_edits"]
        if settled < self.train_trigger_min:
            return False
        if last_trained_settled_count <= 0:
            return True
        return (settled - last_trained_settled_count) >= self.train_trigger_step
