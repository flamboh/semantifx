import hashlib
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from ..dsp.chain import ensure_stereo_batch, render_chain
from ..ml.clap_frontend import CLAP_SAMPLE_RATE, audio_stats_to_vector, extract_audio_stats
from ..ml.fx_clap import FXClapModel
from ..ml.fx_prior import FXPriorNet
from ..ml.param_codec import normalize_chain_params
from .acceptance import (
    compute_ab_makeup_db,
    extract_loudest_window_with_bounds,
    score_candidates_independent,
)
from .engineer_note import build_engineer_note
from .optimizer import optimize_chains_batched
from .refine_parser import apply_refine_heuristics, prompt_requests_structure_change


def select_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_checkpoint_paths(
    fx_clap_dir: Optional[str | Path] = None,
    fx_prior_path: Optional[str | Path] = None,
) -> Tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parents[3]
    default_clap_candidates = [
        repo_root / "checkpoints" / "fx_clap",
        Path("/home/obo/data/semantifx_v2/checkpoints/fx_clap"),
    ]
    default_prior_candidates = [
        repo_root / "checkpoints" / "fx_prior" / "prior.pt",
        Path("/home/obo/data/semantifx_v2/checkpoints/fx_prior/prior.pt"),
    ]
    clap_p = Path(fx_clap_dir) if fx_clap_dir is not None else next(
        (p for p in default_clap_candidates if (p / "fx_clap_adapter.pt").exists()),
        default_clap_candidates[0],
    )
    prior_p = Path(fx_prior_path) if fx_prior_path is not None else next(
        (p for p in default_prior_candidates if p.exists()),
        default_prior_candidates[0],
    )
    return clap_p, prior_p


class LocalEngine:
    def __init__(
        self,
        device: Optional[str] = None,
        fx_clap_dir: Optional[str | Path] = None,
        fx_prior_path: Optional[str | Path] = None,
        local_files_only: bool = True,
        cache_capacity: int = 32,
    ) -> None:
        self.device = select_device(device)
        clap_dir, prior_path = resolve_checkpoint_paths(fx_clap_dir, fx_prior_path)
        self.clap_dir = clap_dir
        self.prior_path = prior_path
        adapter = clap_dir if (clap_dir / "fx_clap_adapter.pt").exists() else None
        self.fx_clap = FXClapModel.from_pretrained(
            adapter_dir=adapter,
            device=self.device,
            local_files_only=local_files_only,
            high_precision=False,
        )
        self.fx_clap.eval()
        self.prior = FXPriorNet.load_checkpoint(prior_path, map_location=self.device)
        self.prior.eval()
        self._dry_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._cache_capacity = int(cache_capacity)
        with torch.no_grad():
            dummy_txt = self.fx_clap.encode_text("warm studio tone", normalize=True)
            dummy_stats = torch.zeros((1, 10), device=self.device, dtype=torch.float32)
            self.prior.predict_instant(dummy_txt, dummy_txt, dummy_stats)

    def _audio_cache_key(self, audio: torch.Tensor, capture_id: Optional[str]) -> str:
        if capture_id:
            return "cid:" + capture_id
        arr = audio.detach().cpu().float().numpy()
        step = max(1, arr.size // 4096)
        h = hashlib.sha1(arr.reshape(-1)[::step].tobytes()).hexdigest()
        return "sha1:" + h

    @torch.no_grad()
    def get_dry_features(
        self,
        audio: torch.Tensor,
        sr: int = CLAP_SAMPLE_RATE,
        capture_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        key = self._audio_cache_key(audio, capture_id)
        cached = self._dry_cache.get(key)
        if cached is not None:
            self._dry_cache.move_to_end(key)
            return cached

        stereo, _ = ensure_stereo_batch(audio.to(device=self.device, dtype=torch.float32))
        window, win_start_s, win_end_s = extract_loudest_window_with_bounds(stereo, sr=sr, window_s=4.5)
        dry_mel = self.fx_clap.frontend(window)
        dry_vanilla_emb = self.fx_clap.encode_mel_vanilla(dry_mel).detach()
        dry_fx_emb = self.fx_clap.encode_mel_wet(dry_mel, normalize=True).detach()
        stats = extract_audio_stats(window, sr=sr)
        stats_vec = audio_stats_to_vector(stats, sr=sr).detach()
        entry: Dict[str, Any] = {
            "window": window,
            "window_start_s": float(win_start_s),
            "window_end_s": float(win_end_s),
            "dry_vanilla_emb": dry_vanilla_emb,
            "dry_fx_emb": dry_fx_emb,
            "dry_stats": stats_vec,
        }
        self._dry_cache[key] = entry
        while len(self._dry_cache) > self._cache_capacity:
            self._dry_cache.popitem(last=False)
        return entry

    def analyze(
        self,
        audio: torch.Tensor,
        prompt: str,
        sr: int = CLAP_SAMPLE_RATE,
        mode: str = "shape",
        current_chain: Optional[Sequence[Mapping[str, Any]]] = None,
        capture_id: Optional[str] = None,
        optimize: bool = True,
        refine_steps: int = 64,
        event_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        dry_feats = self.get_dry_features(audio, sr=sr, capture_id=capture_id)
        window = dry_feats["window"]
        win_start_s = float(dry_feats["window_start_s"])
        win_end_s = float(dry_feats["window_end_s"])
        text_emb = self.fx_clap.encode_text(prompt, normalize=True)

        if mode == "refine" and current_chain is not None and len(current_chain) > 0:
            allow_struct = prompt_requests_structure_change(prompt)
            seed_chain, applied = apply_refine_heuristics(
                current_chain,
                prompt,
                allow_structure_change=allow_struct,
            )
            preview_source = "refine_seed"
            intent_hint = ("Applied %s" % ", ".join(applied)) if applied else None
            prior_pred_extra: Dict[str, Any] = {"mode_weights": [1.0, 0.0, 0.0, 0.0]}
        else:
            prior_out = self.prior.predict_instant(
                text_emb=text_emb,
                dry_emb=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
            )
            seed_chain = prior_out["chain"]
            preview_source = "prior_instant"
            intent_hint = None
            prior_pred_extra = {"mode_weights": prior_out["mode_weights"]}

        with torch.no_grad():
            short_win = window[..., : min(int(window.shape[-1]), int(sr))]
            preview_wet = render_chain(short_win, sr, seed_chain) if seed_chain else short_win
            preview_ab_db = compute_ab_makeup_db(short_win, preview_wet)
        preview_ms = (time.perf_counter() - t0) * 1000.0
        preview_note = build_engineer_note(
            seed_chain,
            mode=mode,
            previous_chain=current_chain,
            intent_hint=intent_hint,
            ab_makeup_db=preview_ab_db,
        )

        if event_cb is not None:
            event_cb(
                {
                    "type": "preview",
                    "chain": seed_chain,
                    "ab_makeup_db": preview_ab_db,
                    "engineer_note": preview_note,
                    "qwen_intent": intent_hint or "",
                    "analyzed_window_start_s": win_start_s,
                    "analyzed_window_end_s": win_end_s,
                    "source": preview_source,
                    "latency_ms": preview_ms,
                }
            )

        if not optimize or refine_steps <= 0 or not seed_chain or (cancel_check is not None and cancel_check()):
            if event_cb is not None:
                event_cb({"type": "stage", "stage": "ranking"})
            total_ms = (time.perf_counter() - t0) * 1000.0
            scored = score_candidates_independent(
                fx_clap=self.fx_clap,
                dry_audio=window,
                text_emb=text_emb,
                candidates=[(preview_source, seed_chain)],
                sr=sr,
            )
            win = scored["winner"]
            return {
                "chain": win["chain"],
                "ab_makeup_db": win["ab_makeup_db"],
                "engineer_note": preview_note,
                "qwen_intent": intent_hint or "",
                "analyzed_window_start_s": win_start_s,
                "analyzed_window_end_s": win_end_s,
                "source": win["source"],
                "accepted_optimization": False,
                "scores": {
                    "fx_clap_cos": win["fx_clap_cos"],
                    "vanilla_clap_cos": win["vanilla_clap_cos"],
                    "ensemble_score": win["ensemble_score"],
                },
                "preview_latency_ms": preview_ms,
                "latency_ms": total_ms,
                **prior_pred_extra,
            }

        if event_cb is not None:
            event_cb({"type": "stage", "stage": "optimizing"})

        def _prog(step: int, total: int, best_cos: float) -> None:
            if event_cb is not None:
                event_cb(
                    {
                        "type": "progress",
                        "step": step,
                        "total_steps": total,
                        "fraction": float(step) / float(max(1, total)),
                        "score": best_cos,
                    }
                )

        anchor_w = 0.22 if mode == "refine" else 0.10
        opt_chains = optimize_chains_batched(
            fx_clap=self.fx_clap,
            dry_window=window,
            text_emb=text_emb,
            seed_chains=[seed_chain],
            sr=sr,
            steps=refine_steps,
            lr=0.045,
            anchor_weight=anchor_w,
            progress_cb=_prog,
            cancel_check=cancel_check,
        )
        if event_cb is not None:
            event_cb({"type": "stage", "stage": "ranking"})
        candidates: List[Tuple[str, List[Dict[str, Any]]]] = [
            (preview_source, normalize_chain_params(seed_chain)),
            ("local_refined", opt_chains[0]),
        ]
        scored = score_candidates_independent(
            fx_clap=self.fx_clap,
            dry_audio=window,
            text_emb=text_emb,
            candidates=candidates,
            sr=sr,
        )
        win = scored["winner"]
        total_ms = (time.perf_counter() - t0) * 1000.0
        final_note = build_engineer_note(
            win["chain"],
            mode=mode,
            previous_chain=current_chain,
            intent_hint=intent_hint,
            ab_makeup_db=win["ab_makeup_db"],
        )
        return {
            "chain": win["chain"],
            "ab_makeup_db": win["ab_makeup_db"],
            "engineer_note": final_note,
            "qwen_intent": intent_hint or "",
            "analyzed_window_start_s": win_start_s,
            "analyzed_window_end_s": win_end_s,
            "source": win["source"],
            "accepted_optimization": scored["accepted_optimization"],
            "scores": {
                "fx_clap_cos": win["fx_clap_cos"],
                "vanilla_clap_cos": win["vanilla_clap_cos"],
                "ensemble_score": win["ensemble_score"],
                "seed_ensemble_score": scored["best_seed"]["ensemble_score"],
            },
            "preview_latency_ms": preview_ms,
            "latency_ms": total_ms,
            **prior_pred_extra,
        }
