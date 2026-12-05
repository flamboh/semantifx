import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..dsp.chain import render_chain
from ..recipes import REFERENCE_RECIPES
from .clap_frontend import CLAP_SAMPLE_RATE
from .dataset_gen import load_stereo_wav
from .fx_clap import FXClapModel
from .taxonomy import ALL_CONCEPTS


def _retrieval_metrics(z_text: torch.Tensor, z_pos: torch.Tensor, z_neg: torch.Tensor) -> Dict[str, float]:
    n = z_text.shape[0]
    if n == 0:
        return {"count": 0, "r1": 0.0, "r5": 0.0, "hard_neg_acc": 0.0, "mean_pos_cos": 0.0, "mean_margin": 0.0}
    sim = z_text @ z_pos.T
    ranks = sim.argsort(dim=-1, descending=True)
    targets = torch.arange(n, device=sim.device).unsqueeze(1)
    r1 = float((ranks[:, :1] == targets).any(dim=-1).float().mean())
    k5 = min(5, n)
    r5 = float((ranks[:, :k5] == targets).any(dim=-1).float().mean())
    pos_sim = (z_text * z_pos).sum(dim=-1)
    neg_sim = (z_text * z_neg).sum(dim=-1)
    hard_acc = float((pos_sim > neg_sim).float().mean())
    return {
        "count": int(n),
        "r1": r1,
        "r5": r5,
        "hard_neg_acc": hard_acc,
        "mean_pos_cos": float(pos_sim.mean()),
        "mean_margin": float((pos_sim - neg_sim).mean()),
    }


@torch.no_grad()
def run_evaluation(
    dataset_dir: str,
    adapter_dir: str,
    device_str: str = "cuda:0",
    output_json: str | None = None,
) -> Dict[str, Any]:
    device = torch.device(device_str)
    dpath = Path(dataset_dir)
    clips_cache = torch.load(dpath / "clips_cache.pt", map_location="cpu", weights_only=False)
    dry_mels_all: torch.Tensor = clips_cache["dry_mels"]
    shard_paths = sorted(dpath.glob("test_shard_*.pt"))
    if not shard_paths:
        raise FileNotFoundError("No test shards found in %s" % dataset_dir)

    clip_idx_list: List[torch.Tensor] = []
    wet_list: List[torch.Tensor] = []
    neg_list: List[torch.Tensor] = []
    txt_list: List[torch.Tensor] = []
    ntxt_list: List[torch.Tensor] = []
    has_ntxt_list: List[torch.Tensor] = []
    source_types: List[str] = []
    for sp in shard_paths:
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        clip_idx_list.append(sh["clip_idx"])
        wet_list.append(sh["wet_mels"])
        neg_list.append(sh["neg_mels"])
        txt_list.append(sh["text_embs"])
        ntxt_list.append(sh["neg_text_embs"])
        has_ntxt_list.append(sh["has_neg_text"])
        source_types.extend(sh["source_types"])

    clip_idx = torch.cat(clip_idx_list, dim=0)
    wet_mels = torch.cat(wet_list, dim=0)
    neg_mels = torch.cat(neg_list, dim=0)
    txt_embs = F.normalize(torch.cat(txt_list, dim=0).float(), dim=-1)
    ntxt_embs = F.normalize(torch.cat(ntxt_list, dim=0).float(), dim=-1)
    has_ntxt = torch.cat(has_ntxt_list, dim=0)

    model = FXClapModel.from_pretrained(adapter_dir=adapter_dir, device=device, local_files_only=True)
    model.eval()

    n_total = int(clip_idx.shape[0])
    z_van_pos = torch.empty((n_total, 512), dtype=torch.float32)
    z_van_neg = torch.empty((n_total, 512), dtype=torch.float32)
    z_wet_pos = torch.empty((n_total, 512), dtype=torch.float32)
    z_wet_neg = torch.empty((n_total, 512), dtype=torch.float32)
    z_del_pos = torch.empty((n_total, 512), dtype=torch.float32)
    z_del_neg = torch.empty((n_total, 512), dtype=torch.float32)

    batch_size = 64
    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        w = wet_mels[start:end].unsqueeze(1).to(device, dtype=torch.float32)
        ng = neg_mels[start:end].unsqueeze(1).to(device, dtype=torch.float32)
        d = dry_mels_all[clip_idx[start:end]].unsqueeze(1).to(device, dtype=torch.float32)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_van_pos[start:end] = model.encode_mel_vanilla(w).float().cpu()
            z_van_neg[start:end] = model.encode_mel_vanilla(ng).float().cpu()
            dp, wp = model.encode_mel_delta(w, dry_mels=d)
            dn, wn = model.encode_mel_delta(ng, dry_mels=d)
            z_del_pos[start:end] = dp.float().cpu()
            z_del_neg[start:end] = dn.float().cpu()
            z_wet_pos[start:end] = wp.float().cpu()
            z_wet_neg[start:end] = wn.float().cpu()

    buckets = {
        "bucket1_studio_unseen": [i for i, st in enumerate(source_types) if st in ("single", "compound")],
        "bucket2_heldout_socialfx": [i for i, st in enumerate(source_types) if st.startswith("socialfx_")],
        "bucket3_studio_ood": [i for i, st in enumerate(source_types) if st == "ood"],
        "bucket4_creative_unseen": [
            i for i, st in enumerate(source_types) if st in ("creative_single", "creative_compound")
        ],
        "bucket5_creative_ood": [i for i, st in enumerate(source_types) if st == "creative_ood"],
    }

    results: Dict[str, Any] = {"buckets": {}}
    models_map = {
        "vanilla_clap": (z_van_pos, z_van_neg),
        "fx_clap_wet": (z_wet_pos, z_wet_neg),
        "fx_clap_delta": (z_del_pos, z_del_neg),
    }

    for bname, indices in buckets.items():
        if not indices:
            continue
        idx_t = torch.tensor(indices, dtype=torch.long)
        results["buckets"][bname] = {}
        for mname, (zp, zn) in models_map.items():
            metrics = _retrieval_metrics(txt_embs[idx_t], zp[idx_t], zn[idx_t])
            if bname == "bucket2_heldout_socialfx":
                valid_nt = has_ntxt[idx_t]
                if valid_nt.any():
                    sub_idx = idx_t[valid_nt]
                    pos_t = (txt_embs[sub_idx] * zp[sub_idx]).sum(dim=-1)
                    neg_t = (ntxt_embs[sub_idx] * zp[sub_idx]).sum(dim=-1)
                    metrics["didnotagree_acc"] = float((pos_t > neg_t).float().mean())
                    metrics["didnotagree_count"] = int(sub_idx.numel())
            results["buckets"][bname][mname] = metrics

    test_clip_indices = clips_cache["split_indices"]["test"][:24]
    loud_deltas_van: List[float] = []
    loud_deltas_wet: List[float] = []
    loud_deltas_del: List[float] = []
    clean_wins_van = 0
    clean_wins_del = 0
    clean_total = 0

    clean_text_emb = model.encode_text(["clean and unchanged, completely dry transparent audio"]).cpu()
    demo_chains = [
        REFERENCE_RECIPES["telephone"],
        REFERENCE_RECIPES["cathedral"],
        ALL_CONCEPTS["arcade_8bit"],
        ALL_CONCEPTS["metallic_bell_resonator"],
        ALL_CONCEPTS["alien_sci_fi_shifter"],
        ALL_CONCEPTS["rhythmic_stutter_chop"],
    ]

    for ci_i, cidx in enumerate(test_clip_indices):
        wav = load_stereo_wav(clips_cache["clips"][cidx]["path"]).unsqueeze(0).to(device)
        chain = demo_chains[ci_i % len(demo_chains)]
        wet = torch.clamp(render_chain(wav, CLAP_SAMPLE_RATE, chain, fast=True), -1.5, 1.5)
        for db_shift in (-6.0, 6.0):
            gain = 10.0 ** (db_shift / 20.0)
            wet_s = wet * gain
            z_v0 = model.encode_audio_vanilla(wet).float()
            z_v1 = model.encode_audio_vanilla(wet_s).float()
            loud_deltas_van.append(float((1.0 - (z_v0 * z_v1).sum(dim=-1)).abs().item()))

            z_d0, z_w0 = model.encode_audio_delta(wet, dry_audio=wav)
            z_d1, z_w1 = model.encode_audio_delta(wet_s, dry_audio=wav)
            loud_deltas_wet.append(float((1.0 - (z_w0 * z_w1).sum(dim=-1)).abs().item()))
            loud_deltas_del.append(float((1.0 - (z_d0 * z_d1).sum(dim=-1)).abs().item()))

        z_v_dry = model.encode_audio_vanilla(wav).float().cpu()
        z_v_wet = model.encode_audio_vanilla(wet).float().cpu()
        if float((z_v_dry * clean_text_emb).sum()) > float((z_v_wet * clean_text_emb).sum()):
            clean_wins_van += 1

        z_d_dry, _ = model.encode_audio_delta(wav, dry_audio=wav)
        z_d_wet, _ = model.encode_audio_delta(wet, dry_audio=wav)
        if float((z_d_dry.float().cpu() * clean_text_emb).sum()) > float((z_d_wet.float().cpu() * clean_text_emb).sum()):
            clean_wins_del += 1
        clean_total += 1

    results["loudness_invariance_6db"] = {
        "vanilla_mean_delta": sum(loud_deltas_van) / max(1, len(loud_deltas_van)),
        "vanilla_max_delta": max(loud_deltas_van) if loud_deltas_van else 0.0,
        "fx_clap_wet_mean_delta": sum(loud_deltas_wet) / max(1, len(loud_deltas_wet)),
        "fx_clap_wet_max_delta": max(loud_deltas_wet) if loud_deltas_wet else 0.0,
        "fx_clap_delta_mean_delta": sum(loud_deltas_del) / max(1, len(loud_deltas_del)),
        "fx_clap_delta_max_delta": max(loud_deltas_del) if loud_deltas_del else 0.0,
    }
    results["clean_transparency_check"] = {
        "vanilla_clean_acc": clean_wins_van / max(1, clean_total),
        "fx_clap_delta_clean_acc": clean_wins_del / max(1, clean_total),
        "samples": clean_total,
    }

    if output_json:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="/home/obo/data/semantifx_v2/dataset_v23")
    parser.add_argument("--adapter-dir", type=str, default="/home/obo/data/semantifx_v2/checkpoints/fx_clap")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output-json", type=str, default="/home/obo/data/semantifx_v2/checkpoints/fx_clap/eval_report.json")
    args = parser.parse_args()
    run_evaluation(args.dataset_dir, args.adapter_dir, args.device, args.output_json)


if __name__ == "__main__":
    main()
