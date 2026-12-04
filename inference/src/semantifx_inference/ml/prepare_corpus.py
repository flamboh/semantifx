import argparse
import ast
import hashlib
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

TARGET_SR = 48000
TARGET_DURATION_S = 5.0
TARGET_SAMPLES = int(TARGET_SR * TARGET_DURATION_S)
MIN_RMS = 0.012
MIN_PEAK = 0.02
MIN_ACTIVE_FRACTION = 0.55
PEAK_DBFS_MIN = -6.0
PEAK_DBFS_MAX = -3.0

NSYNTH_FAMILY_MAP = {
    "keyboard": "keys",
    "organ": "keys",
    "guitar": "guitar",
    "brass": "brass",
    "synth_lead": "synth",
    "string": "strings",
    "bass": "bass",
    "mallet": "mallet",
    "reed": "woodwind",
    "flute": "woodwind",
    "vocal": "vocals",
}

MUSDB_INSTRUMENT_MAP = {
    "vocals": "vocals",
    "drums": "drums",
    "bass": "bass",
    "other": "other",
}


def decode_audio_bytes(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    return data, int(sr)


def ensure_stereo_48k(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if orig_sr != target_sr:
        g = math.gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        audio = resample_poly(audio, up, down, axis=0).astype(np.float32, copy=False)
    return np.ascontiguousarray(audio, dtype=np.float32)


def is_active_segment(seg: np.ndarray) -> bool:
    if seg.shape[0] < TARGET_SAMPLES:
        return False
    if not np.isfinite(seg).all():
        return False
    rms = float(np.sqrt(np.mean(seg * seg)))
    peak = float(np.max(np.abs(seg)))
    if rms < MIN_RMS or peak < MIN_PEAK:
        return False
    chunk = TARGET_SR // 2
    n_chunks = seg.shape[0] // chunk
    active = 0
    for idx in range(n_chunks):
        sub = seg[idx * chunk : (idx + 1) * chunk]
        sub_rms = float(np.sqrt(np.mean(sub * sub)))
        if sub_rms >= max(0.004, 0.15 * rms):
            active += 1
    return (active / max(1, n_chunks)) >= MIN_ACTIVE_FRACTION


def crossfade_concat(segments: list[np.ndarray], fade_samples: int = 960) -> np.ndarray:
    if not segments:
        return np.zeros((0, 2), dtype=np.float32)
    out = segments[0].copy()
    for nxt in segments[1:]:
        f = min(fade_samples, out.shape[0] // 4, nxt.shape[0] // 4)
        if f > 0:
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
            blended = out[-f:] * (1.0 - ramp) + nxt[:f] * ramp
            out = np.concatenate([out[:-f], blended, nxt[f:]], axis=0)
        else:
            out = np.concatenate([out, nxt], axis=0)
    return out


def tile_to_length(audio: np.ndarray, target_samples: int = TARGET_SAMPLES) -> np.ndarray:
    if audio.shape[0] >= target_samples:
        return audio[:target_samples].copy()
    pieces = [audio]
    cur = audio.shape[0]
    fade = min(720, audio.shape[0] // 6)
    while cur < target_samples + fade:
        pieces.append(audio)
        cur += max(1, audio.shape[0] - fade)
    tiled = crossfade_concat(pieces, fade_samples=fade)
    return tiled[:target_samples].copy()


def extract_active_windows(
    audio: np.ndarray,
    max_windows: int,
    min_gap_samples: int = TARGET_SR * 12,
    step_samples: int = TARGET_SR * 2,
) -> list[np.ndarray]:
    total = audio.shape[0]
    if total < TARGET_SAMPLES:
        return []
    candidates: list[tuple[float, int]] = []
    for start in range(0, total - TARGET_SAMPLES + 1, step_samples):
        seg = audio[start : start + TARGET_SAMPLES]
        if is_active_segment(seg):
            rms = float(np.sqrt(np.mean(seg * seg)))
            candidates.append((rms, start))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected_starts: list[int] = []
    for _, start in candidates:
        if all(abs(start - prev) >= min_gap_samples for prev in selected_starts):
            selected_starts.append(start)
            if len(selected_starts) >= max_windows:
                break
    selected_starts.sort()
    return [audio[s : s + TARGET_SAMPLES].copy() for s in selected_starts]


def finalize_clip(seg: np.ndarray, clip_id: str) -> tuple[np.ndarray, float, float]:
    out = seg[:TARGET_SAMPLES].astype(np.float32, copy=True)
    out = out - np.mean(out, axis=0, keepdims=True)
    fade = min(240, out.shape[0] // 20)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(out)))
    digest = int(hashlib.sha256(clip_id.encode("utf-8")).hexdigest()[:8], 16)
    frac = (digest % 10000) / 10000.0
    target_dbfs = PEAK_DBFS_MIN + frac * (PEAK_DBFS_MAX - PEAK_DBFS_MIN)
    target_peak = 10.0 ** (target_dbfs / 20.0)
    if peak > 1e-8:
        out = out * (target_peak / peak)
    out = np.clip(out, -0.999, 0.999)
    final_peak = float(np.max(np.abs(out)))
    final_rms = float(np.sqrt(np.mean(out * out)))
    peak_dbfs = 20.0 * math.log10(max(final_peak, 1e-12))
    rms_dbfs = 20.0 * math.log10(max(final_rms, 1e-12))
    return out, round(peak_dbfs, 3), round(rms_dbfs, 3)


def assign_group_splits(
    source_ids: list[str],
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> dict[str, str]:
    unique = sorted(set(source_ids))
    rng = random.Random(seed)
    rng.shuffle(unique)
    n = len(unique)
    if n == 0:
        return {}
    if n == 1:
        return {unique[0]: "train"}
    if n == 2:
        return {unique[0]: "train", unique[1]: "test"}
    n_val = max(1, int(round(n * val_ratio)))
    n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
    n_train = max(1, n - n_val - n_test)
    mapping: dict[str, str] = {}
    for idx, sid in enumerate(unique):
        if idx < n_train:
            mapping[sid] = "train"
        elif idx < n_train + n_val:
            mapping[sid] = "val"
        else:
            mapping[sid] = "test"
    return mapping


def collect_musdb(max_clips: int = 240, max_shards: int = 12) -> list[dict[str, Any]]:
    api = HfApi()
    all_files = sorted(
        f.rfilename
        for f in api.dataset_info("danjacobellis/musdb18HQ").siblings
        if f.rfilename.endswith(".parquet")
    )
    train_shards = [f for f in all_files if "/train-" in f][: max(1, max_shards - 2)]
    val_shards = [f for f in all_files if "/validation-" in f][:2]
    shards = train_shards + val_shards

    items: list[dict[str, Any]] = []
    for shard in shards:
        if len(items) >= max_clips:
            break
        path = hf_hub_download("danjacobellis/musdb18HQ", shard, repo_type="dataset")
        table = pq.read_table(path, columns=["audio", "path", "instrument"])
        for row_idx in range(len(table)):
            if len(items) >= max_clips:
                break
            raw_inst = str(table["instrument"][row_idx].as_py())
            if raw_inst not in MUSDB_INSTRUMENT_MAP:
                continue
            rel = str(table["path"][row_idx].as_py())
            parts = rel.split("/")
            song_name = parts[-2] if len(parts) >= 2 else rel
            source_id = f"musdb18hq:{song_name}"
            audio_cell = table["audio"][row_idx].as_py()
            raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
            if not raw_bytes:
                continue
            wav, orig_sr = decode_audio_bytes(raw_bytes)
            orig_ch = wav.shape[1]
            stereo = ensure_stereo_48k(wav, orig_sr)
            windows = extract_active_windows(stereo, max_windows=2, min_gap_samples=TARGET_SR * 15)
            for w_idx, seg in enumerate(windows):
                if len(items) >= max_clips:
                    break
                items.append(
                    {
                        "dataset": "musdb18hq",
                        "source_id": source_id,
                        "instrument": MUSDB_INSTRUMENT_MAP[raw_inst],
                        "raw_instrument": raw_inst,
                        "is_benchmark_asset": False,
                        "orig_sr": orig_sr,
                        "orig_channels": orig_ch,
                        "segment": seg,
                        "tag": f"{re.sub(r'[^a-zA-Z0-9]+', '_', song_name)[:32]}_{raw_inst}_{w_idx}",
                    }
                )
    return items


def collect_guitarset(max_clips: int = 120, max_shards: int = 6) -> list[dict[str, Any]]:
    api = HfApi()
    shards = sorted(
        f.rfilename
        for f in api.dataset_info("jhartquist/guitarset").siblings
        if f.rfilename.endswith(".parquet")
    )[:max_shards]

    items: list[dict[str, Any]] = []
    seen_tracks: set[str] = set()
    for shard in shards:
        if len(items) >= max_clips:
            break
        path = hf_hub_download("jhartquist/guitarset", shard, repo_type="dataset")
        table = pq.read_table(path, columns=["track_id", "player", "style", "audio_mono_mic"])
        for row_idx in range(len(table)):
            if len(items) >= max_clips:
                break
            track_id = str(table["track_id"][row_idx].as_py())
            if track_id in seen_tracks:
                continue
            audio_cell = table["audio_mono_mic"][row_idx].as_py()
            raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
            if not raw_bytes:
                continue
            wav, orig_sr = decode_audio_bytes(raw_bytes)
            orig_ch = wav.shape[1]
            stereo = ensure_stereo_48k(wav, orig_sr)
            windows = extract_active_windows(stereo, max_windows=1, min_gap_samples=TARGET_SR * 10)
            if not windows:
                continue
            seen_tracks.add(track_id)
            items.append(
                {
                    "dataset": "guitarset",
                    "source_id": f"guitarset:{track_id}",
                    "instrument": "guitar",
                    "raw_instrument": f"acoustic_guitar_{table['style'][row_idx].as_py()}",
                    "is_benchmark_asset": False,
                    "orig_sr": orig_sr,
                    "orig_channels": orig_ch,
                    "segment": windows[0],
                    "tag": re.sub(r"[^a-zA-Z0-9]+", "_", track_id)[:40],
                }
            )
    return items


def collect_librispeech(max_clips: int = 110, max_per_speaker: int = 3) -> list[dict[str, Any]]:
    path = hf_hub_download(
        "openslr/librispeech_asr",
        "all/validation.clean/0000.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(path, columns=["audio", "speaker_id", "id"])
    by_speaker: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    for row_idx in range(len(table)):
        spk = str(table["speaker_id"][row_idx].as_py())
        utt_id = str(table["id"][row_idx].as_py())
        audio_cell = table["audio"][row_idx].as_py()
        raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
        if raw_bytes:
            by_speaker[spk].append((utt_id, raw_bytes))

    items: list[dict[str, Any]] = []
    for spk in sorted(by_speaker.keys()):
        if len(items) >= max_clips:
            break
        utts = by_speaker[spk]
        speaker_clips = 0
        pending_segs: list[np.ndarray] = []
        pending_ids: list[str] = []
        pending_sr = 16000
        pending_ch = 1
        for utt_id, raw_bytes in utts:
            if speaker_clips >= max_per_speaker or len(items) >= max_clips:
                break
            wav, orig_sr = decode_audio_bytes(raw_bytes)
            orig_ch = wav.shape[1]
            stereo = ensure_stereo_48k(wav, orig_sr)
            if stereo.shape[0] >= TARGET_SAMPLES:
                windows = extract_active_windows(stereo, max_windows=1, step_samples=TARGET_SR)
                if windows:
                    items.append(
                        {
                            "dataset": "librispeech",
                            "source_id": f"librispeech:spk_{spk}",
                            "instrument": "speech",
                            "raw_instrument": "clean_speech",
                            "is_benchmark_asset": False,
                            "orig_sr": orig_sr,
                            "orig_channels": orig_ch,
                            "segment": windows[0],
                            "tag": f"spk{spk}_{re.sub(r'[^a-zA-Z0-9]+', '_', utt_id)[:28]}",
                        }
                    )
                    speaker_clips += 1
                    continue
            pending_segs.append(stereo)
            pending_ids.append(utt_id)
            pending_sr = orig_sr
            pending_ch = orig_ch
            total_len = sum(s.shape[0] for s in pending_segs)
            if total_len >= TARGET_SAMPLES + 960:
                merged = crossfade_concat(pending_segs, fade_samples=480)
                windows = extract_active_windows(merged, max_windows=1, step_samples=TARGET_SR // 2)
                if windows:
                    items.append(
                        {
                            "dataset": "librispeech",
                            "source_id": f"librispeech:spk_{spk}",
                            "instrument": "speech",
                            "raw_instrument": "clean_speech",
                            "is_benchmark_asset": False,
                            "orig_sr": pending_sr,
                            "orig_channels": pending_ch,
                            "segment": windows[0],
                            "tag": f"spk{spk}_{re.sub(r'[^a-zA-Z0-9]+', '_', pending_ids[0])[:28]}",
                        }
                    )
                    speaker_clips += 1
                pending_segs = []
                pending_ids = []
    return items


def collect_nsynth(max_clips: int = 180) -> list[dict[str, Any]]:
    path = hf_hub_download(
        "mteb/nsynth-mini",
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(path, columns=["audio", "instrument_family_str", "instrument_str", "note_str"])
    by_instrument: dict[str, list[tuple[str, str, bytes]]] = defaultdict(list)
    for row_idx in range(len(table)):
        fam = str(table["instrument_family_str"][row_idx].as_py())
        if fam not in NSYNTH_FAMILY_MAP:
            continue
        inst_id = str(table["instrument_str"][row_idx].as_py())
        note_id = str(table["note_str"][row_idx].as_py())
        audio_cell = table["audio"][row_idx].as_py()
        raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
        if raw_bytes:
            by_instrument[inst_id].append((fam, note_id, raw_bytes))

    by_family_insts: dict[str, list[str]] = defaultdict(list)
    for inst_id, rows in sorted(by_instrument.items()):
        fam = NSYNTH_FAMILY_MAP[rows[0][0]]
        by_family_insts[fam].append(inst_id)

    rng = random.Random(101)
    for fam in by_family_insts:
        by_family_insts[fam].sort(key=lambda iid: (-len(by_instrument[iid]), iid))
        multi = [iid for iid in by_family_insts[fam] if len(by_instrument[iid]) >= 2]
        single = [iid for iid in by_family_insts[fam] if len(by_instrument[iid]) < 2]
        rng.shuffle(multi)
        rng.shuffle(single)
        by_family_insts[fam] = multi + single

    families = sorted(by_family_insts.keys())
    per_family_cap = max(12, math.ceil(max_clips / max(1, len(families))))

    items: list[dict[str, Any]] = []
    for fam in families:
        fam_count = 0
        for inst_id in by_family_insts[fam]:
            if fam_count >= per_family_cap or len(items) >= max_clips:
                break
            rows = by_instrument[inst_id]
            decoded_segs: list[np.ndarray] = []
            orig_sr = 16000
            orig_ch = 1
            raw_fam = rows[0][0]
            for _, _, raw_bytes in rows[:3]:
                wav, sr = decode_audio_bytes(raw_bytes)
                orig_sr = sr
                orig_ch = wav.shape[1]
                stereo = ensure_stereo_48k(wav, sr)
                trim_len = min(stereo.shape[0], int(2.7 * TARGET_SR))
                decoded_segs.append(stereo[:trim_len])
            if len(decoded_segs) >= 2:
                combined = crossfade_concat(decoded_segs, fade_samples=960)
                seg = tile_to_length(combined, TARGET_SAMPLES)
            else:
                seg = tile_to_length(decoded_segs[0], TARGET_SAMPLES)
            if not is_active_segment(seg):
                continue
            items.append(
                {
                    "dataset": "nsynth",
                    "source_id": f"nsynth:{inst_id}",
                    "instrument": fam,
                    "raw_instrument": raw_fam,
                    "is_benchmark_asset": False,
                    "orig_sr": orig_sr,
                    "orig_channels": orig_ch,
                    "segment": seg,
                    "tag": re.sub(r"[^a-zA-Z0-9]+", "_", inst_id)[:36],
                }
            )
            fam_count += 1
    return items


def collect_local_benchmark_clips(
    instructfx_dir: Path,
    text2fx_dir: Path,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    if instructfx_dir.is_dir():
        for wav_path in sorted(instructfx_dir.rglob("*.wav")):
            inst = wav_path.parent.name.lower()
            inst_map = {
                "drums": "drums",
                "guitar": "guitar",
                "piano": "keys",
                "violin": "strings",
                "oboe": "woodwind",
            }
            data, orig_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            orig_ch = data.shape[1]
            stereo = ensure_stereo_48k(data, orig_sr)
            windows = extract_active_windows(stereo, max_windows=2, min_gap_samples=TARGET_SR * 5, step_samples=TARGET_SR)
            if not windows:
                windows = [tile_to_length(stereo, TARGET_SAMPLES)]
            for w_idx, seg in enumerate(windows):
                items.append(
                    {
                        "dataset": "instructfx2fx_benchmark",
                        "source_id": f"benchmark_instructfx:{wav_path.stem}",
                        "instrument": inst_map.get(inst, inst),
                        "raw_instrument": inst,
                        "is_benchmark_asset": True,
                        "orig_sr": orig_sr,
                        "orig_channels": orig_ch,
                        "segment": seg,
                        "tag": f"ifx_{re.sub(r'[^a-zA-Z0-9]+', '_', wav_path.stem)}_{w_idx}",
                    }
                )

    if text2fx_dir.is_dir():
        text2fx_inst_map = {
            "guitar": "guitar",
            "guitar_full": "guitar",
            "lounge_loop": "other",
            "salsa_piano": "keys",
            "speech": "speech",
        }
        for wav_path in sorted(text2fx_dir.glob("*.wav")):
            stem = wav_path.stem.lower()
            data, orig_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            orig_ch = data.shape[1]
            stereo = ensure_stereo_48k(data, orig_sr)
            if stereo.shape[0] >= TARGET_SAMPLES:
                windows = extract_active_windows(stereo, max_windows=1, step_samples=TARGET_SR)
                seg = windows[0] if windows else stereo[:TARGET_SAMPLES].copy()
            else:
                seg = tile_to_length(stereo, TARGET_SAMPLES)
            items.append(
                {
                    "dataset": "text2fx_benchmark",
                    "source_id": f"benchmark_text2fx:{stem}",
                    "instrument": text2fx_inst_map.get(stem, "other"),
                    "raw_instrument": stem,
                    "is_benchmark_asset": True,
                    "orig_sr": orig_sr,
                    "orig_channels": orig_ch,
                    "segment": seg,
                    "tag": f"t2fx_{re.sub(r'[^a-zA-Z0-9]+', '_', stem)}",
                }
            )
    return items


def _parse_extra_field(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    sanitized = re.sub(r"\b(?:nan|NaN|inf|-inf|Inf|-Inf)\b", "None", raw)
    try:
        parsed = ast.literal_eval(sanitized)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def _parse_tag_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        tokens = [str(x).strip().lower() for x in raw]
    else:
        tokens = [tok.strip().lower() for tok in str(raw).split(",")]
    cleaned = [t for t in tokens if t and t not in ("none", "none of the above", "nan")]
    return cleaned


def _stem_descriptor(token: str) -> str:
    tok = re.sub(r"[^a-z0-9]+", "", token.lower().strip())
    if not tok:
        return "unknown"
    for suffix in ("ness", "ing", "est", "ish", "ed", "er", "ly", "th", "ey", "y", "s"):
        if len(tok) - len(suffix) >= 4 and tok.endswith(suffix):
            tok = tok[: -len(suffix)]
            break
    return tok


def _descriptor_family(text: str) -> tuple[list[str], str]:
    terms = [t.strip().lower() for t in re.split(r"[,;/]+", str(text)) if t.strip()]
    if not terms:
        return [], "unknown"
    first_words = [w for w in re.split(r"[\s\-_]+", terms[0]) if w]
    primary = first_words[0] if first_words else terms[0]
    return terms, _stem_descriptor(primary)


def build_socialfx_cache(output_path: Path) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("seungheondoh/socialfx-original")
    raw_rows: dict[str, list[dict[str, Any]]] = {}
    all_families: list[str] = []

    for effect_type in ("eq", "reverb", "comp"):
        split_ds = ds[effect_type]
        entries: list[dict[str, Any]] = []
        for row in split_ds:
            text = str(row["text"]).strip()
            terms, family = _descriptor_family(text)
            all_families.append(family)
            extra = _parse_extra_field(row.get("extra"))
            param_values = [
                None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else float(v)
                for v in row["param_values"]
            ]
            consistency = extra.get("ratings_consistency")
            if isinstance(consistency, float) and not math.isfinite(consistency):
                consistency = None
            entries.append(
                {
                    "id": str(row["id"]),
                    "effect_type": effect_type,
                    "text": text,
                    "terms": terms,
                    "descriptor_family": family,
                    "param_keys": list(row["param_keys"]),
                    "param_values": param_values,
                    "agreed": _parse_tag_list(extra.get("agreed")),
                    "didnotagree": _parse_tag_list(extra.get("didnotagree")),
                    "lang": extra.get("lang"),
                    "ratings_consistency": consistency,
                }
            )
        raw_rows[effect_type] = entries

    family_split_map = assign_group_splits(all_families, seed=77, train_ratio=0.80, val_ratio=0.10)

    by_effect_split: dict[str, dict[str, int]] = {}
    split_families: dict[str, set[str]] = defaultdict(set)
    for effect_type, entries in raw_rows.items():
        counts = Counter()
        for entry in entries:
            sp = family_split_map[entry["descriptor_family"]]
            entry["split"] = sp
            counts[sp] += 1
            split_families[sp].add(entry["descriptor_family"])
        by_effect_split[effect_type] = dict(sorted(counts.items()))

    assert not (split_families["train"] & split_families["val"])
    assert not (split_families["train"] & split_families["test"])
    assert not (split_families["val"] & split_families["test"])

    payload = {
        "source": "seungheondoh/socialfx-original",
        "split_strategy": "strict_descriptor_family_80_10_10",
        "summary": {
            "total_rows": sum(len(v) for v in raw_rows.values()),
            "unique_descriptor_families": len(set(all_families)),
            "families_per_split": {k: len(v) for k, v in sorted(split_families.items())},
            "rows_by_effect_and_split": by_effect_split,
        },
        "splits": raw_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload["summary"]


def build_corpus(
    output_dir: Path,
    instructfx_dir: Path,
    text2fx_dir: Path,
    musdb_clips: int = 240,
    musdb_shards: int = 12,
    guitarset_clips: int = 120,
    guitarset_shards: int = 6,
    librispeech_clips: int = 110,
    nsynth_clips: int = 180,
) -> dict[str, Any]:
    audio_root = output_dir / "audio"
    for sp in ("train", "val", "test"):
        (audio_root / sp).mkdir(parents=True, exist_ok=True)

    dataset_items: dict[str, list[dict[str, Any]]] = {
        "musdb18hq": collect_musdb(max_clips=musdb_clips, max_shards=musdb_shards),
        "guitarset": collect_guitarset(max_clips=guitarset_clips, max_shards=guitarset_shards),
        "librispeech": collect_librispeech(max_clips=librispeech_clips),
        "nsynth": collect_nsynth(max_clips=nsynth_clips),
    }
    benchmark_items = collect_local_benchmark_clips(instructfx_dir, text2fx_dir)

    all_records: list[dict[str, Any]] = []
    source_splits: dict[str, set[str]] = defaultdict(set)

    seed_offset = 0
    for dataset_name, items in dataset_items.items():
        seed_offset += 17
        if dataset_name == "nsynth":
            split_map: dict[str, str] = {}
            by_inst_sources: dict[str, list[str]] = defaultdict(list)
            for item in items:
                by_inst_sources[item["instrument"]].append(item["source_id"])
            for inst_idx, inst_name in enumerate(sorted(by_inst_sources.keys())):
                sub_map = assign_group_splits(
                    by_inst_sources[inst_name],
                    seed=42 + seed_offset + inst_idx,
                    train_ratio=0.80,
                    val_ratio=0.10,
                )
                split_map.update(sub_map)
        else:
            split_map = assign_group_splits(
                [item["source_id"] for item in items],
                seed=42 + seed_offset,
                train_ratio=0.80,
                val_ratio=0.10,
            )
        for idx, item in enumerate(items):
            sp = split_map[item["source_id"]]
            clip_id = f"{dataset_name}_{idx:04d}_{item['tag']}"
            audio, peak_dbfs, rms_dbfs = finalize_clip(item["segment"], clip_id)
            rel_path = f"audio/{sp}/{clip_id}.wav"
            out_path = output_dir / rel_path
            sf.write(str(out_path), audio, TARGET_SR, subtype="PCM_24")
            source_splits[sp].add(item["source_id"])
            all_records.append(
                {
                    "clip_id": clip_id,
                    "path": str(out_path),
                    "rel_path": rel_path,
                    "split": sp,
                    "dataset": item["dataset"],
                    "source_id": item["source_id"],
                    "instrument": item["instrument"],
                    "raw_instrument": item["raw_instrument"],
                    "is_benchmark_asset": False,
                    "orig_sr": item["orig_sr"],
                    "orig_channels": item["orig_channels"],
                    "peak_dbfs": peak_dbfs,
                    "rms_dbfs": rms_dbfs,
                    "duration_s": TARGET_DURATION_S,
                }
            )

    for idx, item in enumerate(benchmark_items):
        sp = "test"
        clip_id = f"benchmark_{idx:04d}_{item['tag']}"
        audio, peak_dbfs, rms_dbfs = finalize_clip(item["segment"], clip_id)
        rel_path = f"audio/{sp}/{clip_id}.wav"
        out_path = output_dir / rel_path
        sf.write(str(out_path), audio, TARGET_SR, subtype="PCM_24")
        source_splits[sp].add(item["source_id"])
        all_records.append(
            {
                "clip_id": clip_id,
                "path": str(out_path),
                "rel_path": rel_path,
                "split": sp,
                "dataset": item["dataset"],
                "source_id": item["source_id"],
                "instrument": item["instrument"],
                "raw_instrument": item["raw_instrument"],
                "is_benchmark_asset": True,
                "orig_sr": item["orig_sr"],
                "orig_channels": item["orig_channels"],
                "peak_dbfs": peak_dbfs,
                "rms_dbfs": rms_dbfs,
                "duration_s": TARGET_DURATION_S,
            }
        )

    assert not (source_splits["train"] & source_splits["val"])
    assert not (source_splits["train"] & source_splits["test"])
    assert not (source_splits["val"] & source_splits["test"])
    assert all(rec["split"] == "test" for rec in all_records if rec["is_benchmark_asset"])

    by_split = Counter(rec["split"] for rec in all_records)
    by_instrument = Counter(rec["instrument"] for rec in all_records)
    by_dataset = Counter(rec["dataset"] for rec in all_records)
    by_split_instrument: dict[str, dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        c = Counter(rec["instrument"] for rec in all_records if rec["split"] == sp)
        by_split_instrument[sp] = dict(sorted(c.items()))

    summary = {
        "total_clips": len(all_records),
        "unique_sources": sum(len(v) for v in source_splits.values()),
        "sources_per_split": {k: len(v) for k, v in sorted(source_splits.items())},
        "by_split": dict(sorted(by_split.items())),
        "by_instrument": dict(sorted(by_instrument.items())),
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_split_instrument": by_split_instrument,
    }

    manifest = {
        "version": "semantifx_v2",
        "sample_rate": TARGET_SR,
        "channels": 2,
        "duration_s": TARGET_DURATION_S,
        "num_samples": TARGET_SAMPLES,
        "peak_dbfs_range": [PEAK_DBFS_MIN, PEAK_DBFS_MAX],
        "summary": summary,
        "clips": all_records,
    }
    manifest_path = output_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("/home/obo/data/semantifx_v2"))
    parser.add_argument(
        "--instructfx-dir",
        type=Path,
        default=Path("/home/obo/code/oss/InstructFX2FX/dry_audio"),
    )
    parser.add_argument(
        "--text2fx-dir",
        type=Path,
        default=Path("/home/obo/code/oss/text2fx/assets"),
    )
    parser.add_argument("--musdb-clips", type=int, default=240)
    parser.add_argument("--musdb-shards", type=int, default=12)
    parser.add_argument("--guitarset-clips", type=int, default=120)
    parser.add_argument("--guitarset-shards", type=int, default=6)
    parser.add_argument("--librispeech-clips", type=int, default=110)
    parser.add_argument("--nsynth-clips", type=int, default=180)
    parser.add_argument("--skip-socialfx", action="store_true")
    parser.add_argument("--only-socialfx", action="store_true")
    args = parser.parse_args()

    result: dict[str, Any] = {}
    if not args.only_socialfx:
        result["corpus"] = build_corpus(
            output_dir=args.output_dir,
            instructfx_dir=args.instructfx_dir,
            text2fx_dir=args.text2fx_dir,
            musdb_clips=args.musdb_clips,
            musdb_shards=args.musdb_shards,
            guitarset_clips=args.guitarset_clips,
            guitarset_shards=args.guitarset_shards,
            librispeech_clips=args.librispeech_clips,
            nsynth_clips=args.nsynth_clips,
        )
    if not args.skip_socialfx:
        result["socialfx"] = build_socialfx_cache(args.output_dir / "socialfx_cache.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
