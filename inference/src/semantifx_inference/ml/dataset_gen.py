import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from ..dsp.chain import render_chain
from .clap_frontend import (
    CLAP_SAMPLE_RATE,
    DEFAULT_CLAP_MODEL_ID,
    DifferentiableClapFrontend,
    DifferentiableClapModel,
    audio_stats_to_vector,
    extract_audio_stats,
)
from .param_codec import (
    INSTANCE_PARAM_DIM,
    MAX_PRIOR_SLOTS,
    NUM_EFFECT_TYPES,
    PARAM_DIM,
    encode_chain,
)
from .taxonomy import (
    ALL_CONCEPTS,
    CONCEPT_PHRASES,
    CREATIVE_CONCEPT_NAMES,
    HELD_OUT_CREATIVE_OOD_CONCEPTS,
    HELD_OUT_STUDIO_OOD_CONCEPTS,
    build_hard_negative_chain,
    jitter_chain,
    sample_compound_concept,
    sample_creative_compound_concept,
    sample_creative_single_concept,
    sample_single_concept,
    socialfx_clean_prompt,
    socialfx_row_to_chain,
)


def load_stereo_wav(path: str, expected_sr: int = CLAP_SAMPLE_RATE) -> torch.Tensor:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != expected_sr:
        raise ValueError("Expected sample rate %d, got %d for %s" % (expected_sr, sr, path))
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return torch.from_numpy(data.T.copy())


def match_rms_stereo(source: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    src_rms = torch.sqrt(source.square().mean() + 1e-12)
    tgt_rms = torch.sqrt(target.square().mean() + 1e-12)
    if float(src_rms) < 1e-4 or float(tgt_rms) < 1e-4:
        return source
    gain = torch.clamp(tgt_rms / (src_rms + eps), 0.125, 8.0)
    return torch.clamp(source * gain, -1.5, 1.5)


def build_clips_cache(
    corpus_manifest_path: str,
    output_dir: str,
    device: str = "cuda:0",
    model_id: str = DEFAULT_CLAP_MODEL_ID,
    local_files_only: bool = True,
) -> Path:
    out_path = Path(output_dir) / "clips_cache.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(corpus_manifest_path, "r") as f:
        manifest = json.load(f)
    clips = manifest["clips"]
    dev = torch.device(device)
    clap = DifferentiableClapModel.from_pretrained(
        model_id=model_id,
        device=dev,
        local_files_only=local_files_only,
        freeze=True,
        high_precision=False,
    )
    n_clips = len(clips)
    dry_mels = torch.empty((n_clips, 1001, 64), dtype=torch.float16)
    dry_embs = torch.empty((n_clips, 512), dtype=torch.float16)
    dry_stats = torch.empty((n_clips, 10), dtype=torch.float32)

    batch_size = 16
    with torch.no_grad():
        for start in range(0, n_clips, batch_size):
            end = min(n_clips, start + batch_size)
            wavs = torch.stack([load_stereo_wav(clips[i]["path"]) for i in range(start, end)], dim=0).to(dev)
            mels = clap.frontend(wavs)
            embs = clap.encode_mel(mels, normalize=True)
            stats = extract_audio_stats(wavs, sr=CLAP_SAMPLE_RATE)
            svec = audio_stats_to_vector(stats, sr=CLAP_SAMPLE_RATE)
            dry_mels[start:end] = mels.squeeze(1).to(dtype=torch.float16).cpu()
            dry_embs[start:end] = embs.to(dtype=torch.float16).cpu()
            dry_stats[start:end] = svec.to(dtype=torch.float32).cpu()

    split_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for idx, c in enumerate(clips):
        split_indices[c["split"]].append(idx)

    payload = {
        "clips": clips,
        "split_indices": split_indices,
        "dry_mels": dry_mels,
        "dry_embs": dry_embs,
        "dry_stats": dry_stats,
    }
    torch.save(payload, out_path)
    return out_path


def _filter_socialfx_by_split(socialfx_path: str) -> Dict[str, List[Dict[str, Any]]]:
    with open(socialfx_path, "r") as f:
        sf_data = json.load(f)
    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for eff in ("eq", "reverb", "comp"):
        for row in sf_data["splits"][eff]:
            sp = row.get("split", "train")
            if sp in by_split and row.get("param_values"):
                by_split[sp].append(row)
    return by_split


def build_split_plans(
    clips_cache: Mapping[str, Any],
    socialfx_path: str,
    seed: int = 20261204,
    train_total: int = 24000,
    val_total: int = 2400,
    test_total: int = 2400,
) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    sfx_by_split = _filter_socialfx_by_split(socialfx_path)
    split_indices = clips_cache["split_indices"]
    plans: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    split_quotas = {
        "train": (train_total // 3, train_total // 3, train_total - 2 * (train_total // 3), 0),
        "val": (val_total // 3, val_total // 3, val_total - 2 * (val_total // 3), 0),
        "test": (800, 700, 600, max(0, test_total - 2100)),
    }

    for split in ("train", "val", "test"):
        n_sfx, n_single, n_comp, n_ood = split_quotas[split]
        clip_pool = split_indices[split]
        sfx_pool = sfx_by_split[split]
        items: List[Dict[str, Any]] = []

        for i in range(n_sfx):
            row = sfx_pool[i % len(sfx_pool)] if i < len(sfx_pool) else rng.choice(sfx_pool)
            chain = socialfx_row_to_chain(row)
            prompt, neg_text = socialfx_clean_prompt(row, rng)
            neg_chain = build_hard_negative_chain(chain, rng)
            clip_idx = rng.choice(clip_pool)
            items.append(
                {
                    "clip_idx": clip_idx,
                    "prompt": prompt,
                    "neg_prompt": neg_text or "",
                    "pos_chain": chain,
                    "neg_chain": neg_chain,
                    "source_type": "socialfx_" + row["effect_type"],
                    "concept_id": "socialfx:" + str(row.get("descriptor_family", row["effect_type"])),
                    "loudness_neg": False,
                }
            )

        for i in range(n_single):
            if i < max(40, n_single // 14):
                concept_name = "clean_transparent"
                prompt = rng.choice(CONCEPT_PHRASES["clean_transparent"])
                chain = []
            else:
                concept_name, prompt, chain = sample_single_concept(split, rng)
            neg_chain = build_hard_negative_chain(chain, rng)
            alt_concept = rng.choice([c for c in ALL_CONCEPTS if c != concept_name])
            neg_prompt = rng.choice(CONCEPT_PHRASES[alt_concept])
            clip_idx = rng.choice(clip_pool)
            use_loud_neg = (concept_name != "clean_transparent") and (rng.random() < 0.22)
            items.append(
                {
                    "clip_idx": clip_idx,
                    "prompt": prompt,
                    "neg_prompt": neg_prompt,
                    "pos_chain": chain,
                    "neg_chain": [] if use_loud_neg else neg_chain,
                    "source_type": "clean" if concept_name == "clean_transparent" else "single",
                    "concept_id": concept_name,
                    "loudness_neg": use_loud_neg,
                }
            )

        for _ in range(n_comp):
            concept_name, prompt, chain = sample_compound_concept(split, rng)
            neg_chain = build_hard_negative_chain(chain, rng)
            alt_concept = rng.choice(list(ALL_CONCEPTS.keys()))
            neg_prompt = rng.choice(CONCEPT_PHRASES[alt_concept])
            clip_idx = rng.choice(clip_pool)
            use_loud_neg = rng.random() < 0.18
            items.append(
                {
                    "clip_idx": clip_idx,
                    "prompt": prompt,
                    "neg_prompt": neg_prompt,
                    "pos_chain": chain,
                    "neg_chain": [] if use_loud_neg else neg_chain,
                    "source_type": "compound",
                    "concept_id": concept_name,
                    "loudness_neg": use_loud_neg,
                }
            )

        if n_ood > 0:
            ood_names = list(HELD_OUT_STUDIO_OOD_CONCEPTS.keys())
            for i in range(n_ood):
                ood_name = ood_names[i % len(ood_names)]
                spec = HELD_OUT_STUDIO_OOD_CONCEPTS[ood_name]
                prompt = rng.choice(spec["prompts"])
                chain = jitter_chain(spec["chain"], rng, amount_range=(0.82, 1.0), jitter_scale=0.07)
                neg_chain = build_hard_negative_chain(chain, rng)
                alt_ood = rng.choice([x for x in ood_names if x != ood_name])
                neg_prompt = rng.choice(HELD_OUT_STUDIO_OOD_CONCEPTS[alt_ood]["prompts"])
                clip_idx = rng.choice(clip_pool)
                items.append(
                    {
                        "clip_idx": clip_idx,
                        "prompt": prompt,
                        "neg_prompt": neg_prompt,
                        "pos_chain": chain,
                        "neg_chain": neg_chain,
                        "source_type": "ood",
                        "concept_id": ood_name,
                        "loudness_neg": False,
                    }
                )

        rng.shuffle(items)
        plans[split] = items
    return plans


def build_creative_extension_plans(
    clips_cache: Mapping[str, Any],
    seed: int = 20261205,
    train_total: int = 18000,
    val_total: int = 1800,
    test_total: int = 1800,
) -> Dict[str, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    split_indices = clips_cache["split_indices"]
    plans: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    split_quotas = {
        "train": (int(round(train_total * 0.48)), train_total - int(round(train_total * 0.48)), 0),
        "val": (int(round(val_total * 0.48)), val_total - int(round(val_total * 0.48)), 0),
        "test": (720, 720, max(0, test_total - 1440)),
    }

    all_concept_keys = list(ALL_CONCEPTS.keys())
    for split in ("train", "val", "test"):
        n_single, n_comp, n_ood = split_quotas[split]
        clip_pool = split_indices[split]
        items: List[Dict[str, Any]] = []

        for _ in range(n_single):
            concept_name, prompt, chain = sample_creative_single_concept(split, rng)
            neg_chain = build_hard_negative_chain(chain, rng)
            alt_pool = [c for c in CREATIVE_CONCEPT_NAMES if c != concept_name]
            alt_concept = rng.choice(alt_pool if rng.random() < 0.7 else all_concept_keys)
            neg_prompt = rng.choice(CONCEPT_PHRASES[alt_concept])
            clip_idx = rng.choice(clip_pool)
            use_loud_neg = rng.random() < 0.16
            items.append(
                {
                    "clip_idx": clip_idx,
                    "prompt": prompt,
                    "neg_prompt": neg_prompt,
                    "pos_chain": chain,
                    "neg_chain": [] if use_loud_neg else neg_chain,
                    "source_type": "creative_single",
                    "concept_id": concept_name,
                    "loudness_neg": use_loud_neg,
                }
            )

        for _ in range(n_comp):
            concept_name, prompt, chain = sample_creative_compound_concept(split, rng)
            neg_chain = build_hard_negative_chain(chain, rng)
            alt_concept = rng.choice(CREATIVE_CONCEPT_NAMES if rng.random() < 0.6 else all_concept_keys)
            neg_prompt = rng.choice(CONCEPT_PHRASES[alt_concept])
            clip_idx = rng.choice(clip_pool)
            use_loud_neg = rng.random() < 0.14
            items.append(
                {
                    "clip_idx": clip_idx,
                    "prompt": prompt,
                    "neg_prompt": neg_prompt,
                    "pos_chain": chain,
                    "neg_chain": [] if use_loud_neg else neg_chain,
                    "source_type": "creative_compound",
                    "concept_id": concept_name,
                    "loudness_neg": use_loud_neg,
                }
            )

        if n_ood > 0:
            ood_names = list(HELD_OUT_CREATIVE_OOD_CONCEPTS.keys())
            for i in range(n_ood):
                ood_name = ood_names[i % len(ood_names)]
                spec = HELD_OUT_CREATIVE_OOD_CONCEPTS[ood_name]
                prompt = rng.choice(spec["prompts"])
                chain = jitter_chain(spec["chain"], rng, amount_range=(0.82, 1.0), jitter_scale=0.07)
                neg_chain = build_hard_negative_chain(chain, rng)
                alt_ood = rng.choice([x for x in ood_names if x != ood_name])
                neg_prompt = rng.choice(HELD_OUT_CREATIVE_OOD_CONCEPTS[alt_ood]["prompts"])
                clip_idx = rng.choice(clip_pool)
                items.append(
                    {
                        "clip_idx": clip_idx,
                        "prompt": prompt,
                        "neg_prompt": neg_prompt,
                        "pos_chain": chain,
                        "neg_chain": neg_chain,
                        "source_type": "creative_ood",
                        "concept_id": ood_name,
                        "loudness_neg": False,
                    }
                )

        rng.shuffle(items)
        plans[split] = items
    return plans


@torch.no_grad()
def encode_unique_texts(
    texts: Sequence[str],
    clap: DifferentiableClapModel,
    batch_size: int = 256,
) -> Dict[str, torch.Tensor]:
    unique = sorted(set(t for t in texts if t))
    mapping: Dict[str, torch.Tensor] = {}
    for start in range(0, len(unique), batch_size):
        chunk = unique[start : start + batch_size]
        embs = clap.encode_text(chunk, normalize=True).to(dtype=torch.float16).cpu()
        for t, emb in zip(chunk, embs):
            mapping[t] = emb
    return mapping


def upgrade_legacy_shards(base_dataset_dir: Path, output_dir: Path) -> Dict[str, int]:
    plan_path = base_dataset_dir / "dataset_plan.json"
    with open(plan_path, "r") as f:
        base_plans = json.load(f)

    next_shard_idx: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        old_shards = sorted(base_dataset_dir.glob("%s_shard_*.pt" % split))
        split_plan = base_plans[split]
        cursor = 0
        for s_idx, sp_path in enumerate(old_shards):
            sh = torch.load(sp_path, map_location="cpu", weights_only=False)
            n = int(sh["clip_idx"].shape[0])
            plan_slice = split_plan[cursor : cursor + n]
            cursor += n

            seq_tokens = torch.empty((n, MAX_PRIOR_SLOTS + 1), dtype=torch.long)
            seq_lens = torch.empty((n,), dtype=torch.long)
            effect_multihot = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
            effect_counts = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
            order_positions = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
            param_vecs = torch.empty((n, PARAM_DIM), dtype=torch.float32)
            active_masks = torch.empty((n, PARAM_DIM), dtype=torch.float32)
            loss_masks = torch.empty((n, PARAM_DIM), dtype=torch.float32)
            inst_param_vecs = torch.empty((n, INSTANCE_PARAM_DIM), dtype=torch.float32)
            inst_active_masks = torch.empty((n, INSTANCE_PARAM_DIM), dtype=torch.float32)
            inst_loss_masks = torch.empty((n, INSTANCE_PARAM_DIM), dtype=torch.float32)

            for i, p_item in enumerate(plan_slice):
                enc = encode_chain(p_item["pos_chain"])
                seq_tokens[i] = enc["seq_tokens"]
                seq_lens[i] = enc["seq_len"]
                effect_multihot[i] = enc["effect_multihot"]
                effect_counts[i] = enc["effect_counts"]
                order_positions[i] = enc["order_positions"]
                param_vecs[i] = enc["param_vec"]
                active_masks[i] = enc["active_mask"]
                loss_masks[i] = enc["loss_mask"]
                inst_param_vecs[i] = enc["instance_param_vec"]
                inst_active_masks[i] = enc["instance_active_mask"]
                inst_loss_masks[i] = enc["instance_loss_mask"]

            upgraded = {
                "split": split,
                "shard_idx": s_idx,
                "clip_idx": sh["clip_idx"],
                "wet_mels": sh["wet_mels"],
                "neg_mels": sh["neg_mels"],
                "text_embs": sh["text_embs"],
                "neg_text_embs": sh["neg_text_embs"],
                "has_neg_text": sh["has_neg_text"],
                "seq_tokens": seq_tokens,
                "seq_lens": seq_lens,
                "effect_multihot": effect_multihot,
                "effect_counts": effect_counts,
                "order_positions": order_positions,
                "param_vecs": param_vecs,
                "active_masks": active_masks,
                "loss_masks": loss_masks,
                "instance_param_vecs": inst_param_vecs,
                "instance_active_masks": inst_active_masks,
                "instance_loss_masks": inst_loss_masks,
                "source_types": sh["source_types"],
                "concept_ids": sh["concept_ids"],
                "prompts": sh["prompts"],
            }
            out_shard = output_dir / ("%s_shard_%02d.pt" % (split, s_idx))
            torch.save(upgraded, out_shard)
        next_shard_idx[split] = len(old_shards)
    return next_shard_idx


def render_shard(
    split: str,
    shard_idx: int,
    items: Sequence[Mapping[str, Any]],
    clip_wavs_cpu: Mapping[int, torch.Tensor],
    text_emb_map: Mapping[str, torch.Tensor],
    frontend: DifferentiableClapFrontend,
    device: torch.device,
    out_path: Path,
    seed: int,
    fast_dsp: bool = True,
) -> None:
    rng = random.Random(seed + shard_idx * 997)
    n = len(items)
    clip_idx_t = torch.empty((n,), dtype=torch.long)
    wet_mels = torch.empty((n, 1001, 64), dtype=torch.float16)
    neg_mels = torch.empty((n, 1001, 64), dtype=torch.float16)
    text_embs = torch.empty((n, 512), dtype=torch.float16)
    neg_text_embs = torch.zeros((n, 512), dtype=torch.float16)
    has_neg_text = torch.zeros((n,), dtype=torch.bool)
    seq_tokens = torch.empty((n, MAX_PRIOR_SLOTS + 1), dtype=torch.long)
    seq_lens = torch.empty((n,), dtype=torch.long)
    effect_multihot = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
    effect_counts = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
    order_positions = torch.empty((n, NUM_EFFECT_TYPES), dtype=torch.float32)
    param_vecs = torch.empty((n, PARAM_DIM), dtype=torch.float32)
    active_masks = torch.empty((n, PARAM_DIM), dtype=torch.float32)
    loss_masks = torch.empty((n, PARAM_DIM), dtype=torch.float32)
    inst_param_vecs = torch.empty((n, INSTANCE_PARAM_DIM), dtype=torch.float32)
    inst_active_masks = torch.empty((n, INSTANCE_PARAM_DIM), dtype=torch.float32)
    inst_loss_masks = torch.empty((n, INSTANCE_PARAM_DIM), dtype=torch.float32)
    source_types: List[str] = []
    concept_ids: List[str] = []
    prompts: List[str] = []

    wav_gpu_cache: Dict[int, torch.Tensor] = {}

    def _get_wav_gpu(cidx: int) -> torch.Tensor:
        t = wav_gpu_cache.get(cidx)
        if t is None:
            t = clip_wavs_cpu[cidx].to(device, non_blocking=True)
            if len(wav_gpu_cache) > 128:
                wav_gpu_cache.clear()
            wav_gpu_cache[cidx] = t
        return t

    mel_batch_wet: List[torch.Tensor] = []
    mel_batch_neg: List[torch.Tensor] = []
    mel_batch_indices: List[int] = []
    mel_flush_size = 16

    def _flush_mels() -> None:
        if not mel_batch_indices:
            return
        w_stack = torch.stack(mel_batch_wet, dim=0)
        n_stack = torch.stack(mel_batch_neg, dim=0)
        w_m = frontend(w_stack).squeeze(1).to(dtype=torch.float16).cpu()
        n_m = frontend(n_stack).squeeze(1).to(dtype=torch.float16).cpu()
        for local_i, global_i in enumerate(mel_batch_indices):
            wet_mels[global_i] = w_m[local_i]
            neg_mels[global_i] = n_m[local_i]
        mel_batch_wet.clear()
        mel_batch_neg.clear()
        mel_batch_indices.clear()

    with torch.no_grad():
        for i, item in enumerate(items):
            cidx = int(item["clip_idx"])
            dry = _get_wav_gpu(cidx)
            pos_chain = item["pos_chain"]
            neg_chain = item["neg_chain"]

            if pos_chain:
                wet = render_chain(dry, CLAP_SAMPLE_RATE, pos_chain, fast=fast_dsp)
                wet = torch.clamp(torch.nan_to_num(wet, nan=0.0, posinf=1.0, neginf=-1.0), -1.5, 1.5)
            else:
                wet = dry

            if item.get("loudness_neg", False):
                db_shift = rng.choice([-7.0, -5.0, 5.0, 7.0])
                neg_wet = torch.clamp(dry * (10.0 ** (db_shift / 20.0)), -1.5, 1.5)
            elif neg_chain:
                neg_raw = render_chain(dry, CLAP_SAMPLE_RATE, neg_chain, fast=fast_dsp)
                neg_raw = torch.clamp(torch.nan_to_num(neg_raw, nan=0.0, posinf=1.0, neginf=-1.0), -1.5, 1.5)
                neg_wet = match_rms_stereo(neg_raw, wet)
            else:
                neg_wet = match_rms_stereo(dry, wet)

            mel_batch_wet.append(wet)
            mel_batch_neg.append(neg_wet)
            mel_batch_indices.append(i)
            if len(mel_batch_indices) >= mel_flush_size:
                _flush_mels()

            clip_idx_t[i] = cidx
            text_embs[i] = text_emb_map[item["prompt"]]
            nprompt = item.get("neg_prompt", "")
            if nprompt and nprompt in text_emb_map:
                neg_text_embs[i] = text_emb_map[nprompt]
                has_neg_text[i] = True

            enc = encode_chain(pos_chain)
            seq_tokens[i] = enc["seq_tokens"]
            seq_lens[i] = enc["seq_len"]
            effect_multihot[i] = enc["effect_multihot"]
            effect_counts[i] = enc["effect_counts"]
            order_positions[i] = enc["order_positions"]
            param_vecs[i] = enc["param_vec"]
            active_masks[i] = enc["active_mask"]
            loss_masks[i] = enc["loss_mask"]
            inst_param_vecs[i] = enc["instance_param_vec"]
            inst_active_masks[i] = enc["instance_active_mask"]
            inst_loss_masks[i] = enc["instance_loss_mask"]
            source_types.append(str(item["source_type"]))
            concept_ids.append(str(item["concept_id"]))
            prompts.append(str(item["prompt"]))

        _flush_mels()

    torch.save(
        {
            "split": split,
            "shard_idx": shard_idx,
            "clip_idx": clip_idx_t,
            "wet_mels": wet_mels,
            "neg_mels": neg_mels,
            "text_embs": text_embs,
            "neg_text_embs": neg_text_embs,
            "has_neg_text": has_neg_text,
            "seq_tokens": seq_tokens,
            "seq_lens": seq_lens,
            "effect_multihot": effect_multihot,
            "effect_counts": effect_counts,
            "order_positions": order_positions,
            "param_vecs": param_vecs,
            "active_masks": active_masks,
            "loss_masks": loss_masks,
            "instance_param_vecs": inst_param_vecs,
            "instance_active_masks": inst_active_masks,
            "instance_loss_masks": inst_loss_masks,
            "source_types": source_types,
            "concept_ids": concept_ids,
            "prompts": prompts,
        },
        out_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=("full", "creative_extend"))
    parser.add_argument("--base-dataset-dir", type=str, default="/home/obo/data/semantifx_v2/dataset")
    parser.add_argument("--corpus-manifest", type=str, default="/home/obo/data/semantifx_v2/corpus_manifest.json")
    parser.add_argument("--socialfx", type=str, default="/home/obo/data/semantifx_v2/socialfx_cache.json")
    parser.add_argument("--output-dir", type=str, default="/home/obo/data/semantifx_v2/dataset_v23")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--train-total", type=int, default=24000)
    parser.add_argument("--val-total", type=int, default=2400)
    parser.add_argument("--test-total", type=int, default=2400)
    parser.add_argument("--creative-train-total", type=int, default=18000)
    parser.add_argument("--creative-val-total", type=int, default=1800)
    parser.add_argument("--creative-test-total", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--phase", type=str, default="all", choices=("all", "prep", "render"))
    parser.add_argument("--exact-dsp", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_cache_path = out_dir / "clips_cache.pt"
    t0 = time.time()

    if args.mode == "creative_extend":
        base_dir = Path(args.base_dataset_dir)
        plan_path = out_dir / "creative_plan.json"
        meta_path = out_dir / "creative_meta.json"
        text_cache_path = out_dir / "creative_text_embs_cache.pt"

        if args.phase in ("all", "prep"):
            if not clips_cache_path.exists():
                shutil.copy2(base_dir / "clips_cache.pt", clips_cache_path)
            print("Upgrading existing studio shards from %s ..." % base_dir, flush=True)
            next_offsets = upgrade_legacy_shards(base_dir, out_dir)
            print("Upgraded studio shards; next shard offsets=%r" % (next_offsets,), flush=True)

            clips_cache = torch.load(clips_cache_path, map_location="cpu", weights_only=False)
            plans = build_creative_extension_plans(
                clips_cache=clips_cache,
                seed=args.seed,
                train_total=args.creative_train_total,
                val_total=args.creative_val_total,
                test_total=args.creative_test_total,
            )
            with open(plan_path, "w") as f:
                json.dump(plans, f)
            with open(meta_path, "w") as f:
                json.dump({"next_offsets": next_offsets}, f, indent=2)

            all_texts: List[str] = []
            for sp in ("train", "val", "test"):
                for it in plans[sp]:
                    all_texts.append(it["prompt"])
                    if it.get("neg_prompt"):
                        all_texts.append(it["neg_prompt"])
            print("Encoding %d unique creative text prompts on %s ..." % (len(set(all_texts)), args.device), flush=True)
            clap = DifferentiableClapModel.from_pretrained(
                device=torch.device(args.device),
                local_files_only=True,
                freeze=True,
                high_precision=False,
            )
            text_map = encode_unique_texts(all_texts, clap)
            torch.save(text_map, text_cache_path)
            del clap
            torch.cuda.empty_cache()
            print("Creative prep complete in %.1fs" % (time.time() - t0), flush=True)
            if args.phase == "prep":
                return

        clips_cache = torch.load(clips_cache_path, map_location="cpu", weights_only=False)
        with open(plan_path, "r") as f:
            plans = json.load(f)
        with open(meta_path, "r") as f:
            next_offsets = json.load(f)["next_offsets"]
        text_emb_map = torch.load(text_cache_path, map_location="cpu", weights_only=False)

        dev = torch.device(args.device)
        frontend = DifferentiableClapFrontend(high_precision=False).to(dev)
        clip_wavs_cpu: Dict[int, torch.Tensor] = {}
        for idx, c in enumerate(clips_cache["clips"]):
            clip_wavs_cpu[idx] = load_stereo_wav(c["path"])

        jobs: List[Tuple[str, int, List[Dict[str, Any]]]] = []
        for sp in ("train", "val", "test"):
            sp_items = plans[sp]
            base_off = int(next_offsets[sp])
            for local_s_idx, start in enumerate(range(0, len(sp_items), args.shard_size)):
                jobs.append((sp, base_off + local_s_idx, sp_items[start : start + args.shard_size]))

        my_jobs = [job for j_i, job in enumerate(jobs) if j_i % args.num_workers == args.worker_id]
        print(
            "Creative worker %d/%d on %s rendering %d/%d shards ..."
            % (args.worker_id, args.num_workers, args.device, len(my_jobs), len(jobs)),
            flush=True,
        )
        for sp, s_idx, shard_items in my_jobs:
            t_s = time.time()
            out_path = out_dir / ("%s_shard_%02d.pt" % (sp, s_idx))
            render_shard(
                split=sp,
                shard_idx=s_idx,
                items=shard_items,
                clip_wavs_cpu=clip_wavs_cpu,
                text_emb_map=text_emb_map,
                frontend=frontend,
                device=dev,
                out_path=out_path,
                seed=args.seed,
                fast_dsp=not args.exact_dsp,
            )
            print(
                "[worker %d] saved %s (%d items) in %.1fs"
                % (args.worker_id, out_path.name, len(shard_items), time.time() - t_s),
                flush=True,
            )
        return

    plan_path = out_dir / "dataset_plan.json"
    text_cache_path = out_dir / "text_embs_cache.pt"
    eval_manifest_path = out_dir / "test_eval_manifest.json"

    if args.phase in ("all", "prep"):
        if not clips_cache_path.exists():
            print("Building clips_cache.pt ...", flush=True)
            build_clips_cache(args.corpus_manifest, str(out_dir), device=args.device, local_files_only=True)
        clips_cache = torch.load(clips_cache_path, map_location="cpu", weights_only=False)
        print("Planning dataset splits ...", flush=True)
        plans = build_split_plans(
            clips_cache=clips_cache,
            socialfx_path=args.socialfx,
            seed=args.seed,
            train_total=args.train_total,
            val_total=args.val_total,
            test_total=args.test_total,
        )
        with open(plan_path, "w") as f:
            json.dump(plans, f)
        eval_items = []
        for item in plans["test"]:
            cmeta = clips_cache["clips"][item["clip_idx"]]
            eval_items.append(
                {
                    "clip_idx": item["clip_idx"],
                    "clip_path": cmeta["path"],
                    "instrument": cmeta["instrument"],
                    "prompt": item["prompt"],
                    "neg_prompt": item["neg_prompt"],
                    "pos_chain": item["pos_chain"],
                    "neg_chain": item["neg_chain"],
                    "source_type": item["source_type"],
                    "concept_id": item["concept_id"],
                }
            )
        with open(eval_manifest_path, "w") as f:
            json.dump(eval_items, f)

        all_texts = []
        for sp in ("train", "val", "test"):
            for it in plans[sp]:
                all_texts.append(it["prompt"])
                if it.get("neg_prompt"):
                    all_texts.append(it["neg_prompt"])
        print("Encoding %d unique text prompts on %s ..." % (len(set(all_texts)), args.device), flush=True)
        clap = DifferentiableClapModel.from_pretrained(
            device=torch.device(args.device),
            local_files_only=True,
            freeze=True,
            high_precision=False,
        )
        text_map = encode_unique_texts(all_texts, clap)
        torch.save(text_map, text_cache_path)
        del clap
        torch.cuda.empty_cache()
        print("Prep complete in %.1fs" % (time.time() - t0), flush=True)
        if args.phase == "prep":
            return

    clips_cache = torch.load(clips_cache_path, map_location="cpu", weights_only=False)
    with open(plan_path, "r") as f:
        plans = json.load(f)
    text_emb_map = torch.load(text_cache_path, map_location="cpu", weights_only=False)

    dev = torch.device(args.device)
    frontend = DifferentiableClapFrontend(high_precision=False).to(dev)
    clip_wavs_cpu = {}
    for idx, c in enumerate(clips_cache["clips"]):
        clip_wavs_cpu[idx] = load_stereo_wav(c["path"])

    jobs = []
    for sp in ("train", "val", "test"):
        sp_items = plans[sp]
        for s_idx, start in enumerate(range(0, len(sp_items), args.shard_size)):
            jobs.append((sp, s_idx, sp_items[start : start + args.shard_size]))

    my_jobs = [job for j_i, job in enumerate(jobs) if j_i % args.num_workers == args.worker_id]
    print(
        "Worker %d/%d on %s rendering %d/%d shards ..."
        % (args.worker_id, args.num_workers, args.device, len(my_jobs), len(jobs)),
        flush=True,
    )
    for sp, s_idx, shard_items in my_jobs:
        t_s = time.time()
        out_path = out_dir / ("%s_shard_%02d.pt" % (sp, s_idx))
        render_shard(
            split=sp,
            shard_idx=s_idx,
            items=shard_items,
            clip_wavs_cpu=clip_wavs_cpu,
            text_emb_map=text_emb_map,
            frontend=frontend,
            device=dev,
            out_path=out_path,
            seed=args.seed,
            fast_dsp=not args.exact_dsp,
        )
        print(
            "[worker %d] saved %s (%d items) in %.1fs"
            % (args.worker_id, out_path.name, len(shard_items), time.time() - t_s),
            flush=True,
        )


if __name__ == "__main__":
    main()
