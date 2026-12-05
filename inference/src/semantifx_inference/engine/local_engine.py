import hashlib
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from ..dsp.chain import ensure_stereo_batch, render_chain
from ..dsp.reverb import _get_reverb_basis
from ..ml.clap_frontend import CLAP_SAMPLE_RATE, audio_stats_to_vector, extract_audio_stats
from ..ml.fx_clap import FXClapModel
from ..ml.fx_prior import FXPriorNet
from ..ml.fx_turbo import FXTurboNet
from ..ml.param_codec import (
    EFFECT_ORDER,
    INSTANCE_PARAM_DIM,
    NUM_EFFECT_TYPES,
    chain_distance,
    normalize_chain_params,
)
from ..ml.taste_store import (
    compact_float_list,
    compute_schema_fingerprint,
    default_taste_adapter_path,
)
from .acceptance import (
    acoustic_sanity_penalty,
    compute_ab_makeup_db,
    extract_loudest_window_with_bounds,
    score_candidates_independent,
)
from .engineer_note import build_engineer_note
from .optimizer import optimize_chains_batched
from .refine_parser import (
    apply_refine_heuristics,
    project_params_onto_structure,
    prompt_requests_structure_change,
)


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


def resolve_turbo_checkpoint_path(fx_turbo_path: Optional[str | Path] = None) -> Path:
    if fx_turbo_path is not None:
        return Path(fx_turbo_path)
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "checkpoints" / "fx_turbo" / "turbo.pt",
        Path("/home/obo/data/semantifx_v2/checkpoints/fx_turbo/turbo.pt"),
    ]
    return next((p for p in candidates if p.exists()), candidates[0])


def _select_diverse_seeds(
    seed_pool: Sequence[List[Dict[str, Any]]],
    max_seeds: int,
    avoid_list: Sequence[List[Dict[str, Any]]],
) -> List[List[Dict[str, Any]]]:
    cleaned = [normalize_chain_params(c) for c in seed_pool if len(c) > 0]
    if not cleaned:
        return []
    if avoid_list:
        cleaned.sort(
            key=lambda c: min(chain_distance(c, av) for av in avoid_list),
            reverse=True,
        )
    chosen: List[List[Dict[str, Any]]] = []
    seen_sigs: set[Tuple[str, ...]] = set()
    for c in cleaned:
        if len(chosen) >= max_seeds:
            break
        sig = tuple(s["effect_type"] for s in c if not s.get("bypassed", False))
        if sig not in seen_sigs:
            chosen.append(c)
            seen_sigs.add(sig)
    for c in cleaned:
        if len(chosen) >= max_seeds:
            break
        if c not in chosen:
            chosen.append(c)
    return chosen


class LocalEngine:
    def __init__(
        self,
        device: Optional[str] = None,
        fx_clap_dir: Optional[str | Path] = None,
        fx_prior_path: Optional[str | Path] = None,
        fx_turbo_path: Optional[str | Path] = None,
        local_files_only: bool = True,
        cache_capacity: int = 32,
        taste_adapter_path: Optional[str | Path] = None,
        taste_strength: float = 1.0,
        load_personal_taste: bool = True,
    ) -> None:
        self.device = select_device(device)
        self.prior_device = torch.device("cpu") if self.device.type == "mps" else self.device
        clap_dir, prior_path = resolve_checkpoint_paths(fx_clap_dir, fx_prior_path)
        turbo_path = resolve_turbo_checkpoint_path(fx_turbo_path)
        self.clap_dir = clap_dir
        self.prior_path = prior_path
        self.turbo_path = turbo_path
        self.taste_adapter_path = (
            Path(taste_adapter_path) if taste_adapter_path is not None else default_taste_adapter_path()
        )
        adapter = clap_dir if (clap_dir / "fx_clap_adapter.pt").exists() else None
        self.fx_clap_fingerprint = self._compute_clap_fingerprint(adapter)
        self.fx_clap = FXClapModel.from_pretrained(
            adapter_dir=adapter,
            device=self.device,
            local_files_only=local_files_only,
            high_precision=False,
        )
        self.fx_clap.eval()
        self.fx_clap.build_fast_inference_clones()
        self.prior = FXPriorNet.load_checkpoint(prior_path, map_location=self.prior_device)
        self.prior.eval()
        self.turbo: Optional[FXTurboNet] = None
        if turbo_path.exists():
            self.turbo = FXTurboNet.load_checkpoint(turbo_path, map_location=self.prior_device)
            self.turbo.eval()
            if load_personal_taste and self.taste_adapter_path.exists():
                self.turbo.load_taste_adapter(self.taste_adapter_path, strength=taste_strength)
        self._dry_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._cache_capacity = int(cache_capacity)
        with torch.no_grad():
            dummy_txt = self.fx_clap.encode_text("warm studio tone", normalize=True)
            stats_dim = self.turbo.stats_dim if self.turbo is not None else 10
            dummy_stats = torch.zeros((1, stats_dim), device=self.prior_device, dtype=torch.float32)
            self.prior.predict_instant(dummy_txt, dummy_txt, dummy_stats)
            if self.turbo is not None:
                dummy_cnt = torch.zeros((1, NUM_EFFECT_TYPES), device=self.prior_device, dtype=torch.float32)
                dummy_u = torch.full((1, INSTANCE_PARAM_DIM), 0.5, device=self.prior_device, dtype=torch.float32)
                self.turbo(dummy_txt, dummy_txt, dummy_txt, dummy_stats, dummy_cnt, dummy_u)
            _get_reverb_basis(CLAP_SAMPLE_RATE, self.device, torch.float32)
            dummy_wav = torch.zeros((1, 2, 1024), device=self.device, dtype=torch.float32)
            render_chain(
                dummy_wav,
                CLAP_SAMPLE_RATE,
                [{"effect_type": eff, "parameters": {}} for eff in EFFECT_ORDER],
                fast=True,
            )

    @staticmethod
    def _compute_clap_fingerprint(adapter_dir: Optional[Path]) -> str:
        if adapter_dir is None:
            return "vanilla"
        pt = adapter_dir / "fx_clap_adapter.pt"
        if not pt.exists():
            return "vanilla"
        try:
            st = pt.stat()
            raw = ("%s:%d:%d" % (pt.name, st.st_size, st.st_mtime_ns)).encode("utf-8")
            return hashlib.sha256(raw).hexdigest()[:16]
        except OSError:
            return "vanilla"

    @staticmethod
    def _parse_candidate_index(source: str) -> int:
        if source.startswith("turbo_k"):
            parts = source.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                return int(parts[1])
        return 0

    def _build_taste_context(
        self,
        dry_feats: Mapping[str, Any],
        text_emb: torch.Tensor,
        seed_chain: Sequence[Mapping[str, Any]],
        suggested_chain: Sequence[Mapping[str, Any]],
        source: str,
        prompt: str,
        mode: str,
    ) -> Dict[str, Any]:
        turbo_fp = self.turbo.base_fingerprint() if self.turbo is not None else ""
        adapter_id = ""
        if self.turbo is not None and self.turbo.has_active_taste_adapter():
            adapter_id = str(self.turbo.taste_adapter_meta.get("adapter_id", ""))
        return {
            "prompt": str(prompt),
            "mode": str(mode),
            "source": str(source),
            "candidate_index": self._parse_candidate_index(str(source)),
            "adapter_id": adapter_id,
            "base_turbo_fingerprint": turbo_fp,
            "fx_clap_fingerprint": self.fx_clap_fingerprint,
            "schema_fingerprint": compute_schema_fingerprint(),
            "dry_stats": compact_float_list(dry_feats["dry_stats"]),
            "dry_fx_emb": compact_float_list(dry_feats["dry_fx_emb"]),
            "dry_van_emb": compact_float_list(dry_feats["dry_vanilla_emb"]),
            "text_emb": compact_float_list(text_emb),
            "seed_chain": normalize_chain_params(seed_chain) if seed_chain else [],
            "suggested_chain": normalize_chain_params(suggested_chain) if suggested_chain else [],
        }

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
        dry_corr = float(stats["lr_correlation"][0].item())
        entry: Dict[str, Any] = {
            "window": window,
            "window_start_s": float(win_start_s),
            "window_end_s": float(win_end_s),
            "dry_mel": dry_mel,
            "dry_vanilla_emb": dry_vanilla_emb,
            "dry_fx_emb": dry_fx_emb,
            "dry_stats": stats_vec,
            "dry_corr": dry_corr,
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
        refine_steps: int = 8,
        k_candidates: int = 4,
        explore: float = 0.0,
        deep_polish: bool = True,
        polish_steps: int = 6,
        avoid_chains: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
        event_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        include_taste_context: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        exp_val = max(0.0, min(1.0, float(explore)))
        avoid_list = [normalize_chain_params(c) for c in (avoid_chains or []) if c]
        dry_feats = self.get_dry_features(audio, sr=sr, capture_id=capture_id)
        window = dry_feats["window"]
        win_start_s = float(dry_feats["window_start_s"])
        win_end_s = float(dry_feats["window_end_s"])
        text_emb = self.fx_clap.encode_text(prompt, normalize=True)

        allow_struct = True
        extra_prior_cands: List[List[Dict[str, Any]]] = []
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
            prior_exp = max(exp_val, 0.45 if avoid_list else 0.0)
            if exp_val > 0.05 or avoid_list:
                sampled = self.prior.sample_candidates(
                    text_emb=text_emb,
                    dry_emb=dry_feats["dry_vanilla_emb"],
                    dry_stats=dry_feats["dry_stats"],
                    k=max(6, k_candidates + 2),
                    explore=prior_exp,
                )
                diverse = _select_diverse_seeds(sampled, max_seeds=3 if (optimize and refine_steps > 0) else 1, avoid_list=avoid_list)
                seed_chain = diverse[0] if diverse else (sampled[0] if sampled else [])
                extra_prior_cands = diverse[1:]
                prior_pred_extra = {"mode_weights": [0.25, 0.25, 0.25, 0.25]}
            else:
                prior_out = self.prior.predict_instant(
                    text_emb=text_emb,
                    dry_emb=dry_feats["dry_vanilla_emb"],
                    dry_stats=dry_feats["dry_stats"],
                    explore=0.0,
                )
                seed_chain = prior_out["chain"]
                prior_pred_extra = {"mode_weights": prior_out["mode_weights"]}
                if optimize and self.turbo is None and k_candidates > 1:
                    sampled = self.prior.sample_candidates(
                        text_emb=text_emb,
                        dry_emb=dry_feats["dry_vanilla_emb"],
                        dry_stats=dry_feats["dry_stats"],
                        k=k_candidates,
                        explore=0.0,
                    )
                    extra_prior_cands = sampled[1:]
            preview_source = "prior_instant"
            intent_hint = None

        turbo_k = max(1, min(self.turbo.num_candidates, int(k_candidates))) if self.turbo is not None else 1
        turbo_cands: List[List[Dict[str, Any]]] = []
        turbo_scores: List[float] = []
        turbo_instant_chain: Optional[List[Dict[str, Any]]] = None
        if self.turbo is not None and seed_chain:
            if mode == "shape" or (optimize and refine_steps > 0):
                turbo_exp = max(exp_val, 0.35 if avoid_list else 0.0)
                if optimize and refine_steps > 0 and (exp_val > 0.05 or avoid_list) and extra_prior_cands:
                    seed_batch = [seed_chain] + extra_prior_cands[:2]
                    per_seed_k = max(2, min(4, (turbo_k + 2) // len(seed_batch) + 1))
                else:
                    seed_batch = [seed_chain]
                    per_seed_k = turbo_k if (optimize and refine_steps > 0) else 1
                turbo_cands, turbo_scores = self.turbo.refine_seed_chains(
                    z_text=text_emb,
                    z_dry_fx=dry_feats["dry_fx_emb"],
                    z_dry_van=dry_feats["dry_vanilla_emb"],
                    dry_stats=dry_feats["dry_stats"],
                    seed_chains=seed_batch,
                    top_k_per_seed=per_seed_k,
                    explore=turbo_exp,
                )
                if mode == "shape" and turbo_cands:
                    turbo_instant_chain = normalize_chain_params(turbo_cands[0])

        taste_active = self.turbo is not None and self.turbo.has_active_taste_adapter()
        preview_chain = turbo_instant_chain if turbo_instant_chain is not None else seed_chain
        returning_instant = (not optimize) or (refine_steps <= 0) or (not seed_chain)
        need_preview_render = (event_cb is not None) or returning_instant
        preview_ab_db = 0.0
        if need_preview_render:
            with torch.no_grad():
                short_win = window[..., : min(int(window.shape[-1]), int(sr))]
                preview_wet = render_chain(short_win, sr, preview_chain, fast=True) if preview_chain else short_win
                if taste_active and turbo_instant_chain is not None:
                    san_pen, _san_issues = acoustic_sanity_penalty(
                        short_win,
                        preview_wet,
                        sr=sr,
                        dry_corr=dry_feats["dry_corr"],
                        peak_limit=0.99,
                    )
                    if san_pen > 0.0 and self.turbo is not None:
                        base_cands, base_scores = self.turbo.refine_seed_chains(
                            z_text=text_emb,
                            z_dry_fx=dry_feats["dry_fx_emb"],
                            z_dry_van=dry_feats["dry_vanilla_emb"],
                            dry_stats=dry_feats["dry_stats"],
                            seed_chains=[seed_chain],
                            top_k_per_seed=1,
                            taste_strength_override=0.0,
                        )
                        if base_cands:
                            turbo_instant_chain = normalize_chain_params(base_cands[0])
                            turbo_scores = base_scores
                            preview_chain = turbo_instant_chain
                            preview_wet = render_chain(short_win, sr, preview_chain, fast=True)
                preview_ab_db = compute_ab_makeup_db(short_win, preview_wet)
        preview_ms = (time.perf_counter() - t0) * 1000.0
        preview_note = build_engineer_note(
            preview_chain,
            mode=mode,
            previous_chain=current_chain,
            intent_hint=intent_hint,
            ab_makeup_db=preview_ab_db,
        )

        if event_cb is not None:
            event_cb(
                {
                    "type": "preview",
                    "chain": preview_chain,
                    "ab_makeup_db": preview_ab_db,
                    "engineer_note": preview_note,
                    "qwen_intent": intent_hint or "",
                    "analyzed_window_start_s": win_start_s,
                    "analyzed_window_end_s": win_end_s,
                    "source": "turbo_instant" if turbo_instant_chain is not None else preview_source,
                    "latency_ms": preview_ms,
                }
            )

        if not optimize or refine_steps <= 0 or not seed_chain or (cancel_check is not None and cancel_check()):
            if turbo_instant_chain is not None:
                total_ms = (time.perf_counter() - t0) * 1000.0
                out_res: Dict[str, Any] = {
                    "chain": turbo_instant_chain,
                    "ab_makeup_db": preview_ab_db,
                    "engineer_note": preview_note,
                    "qwen_intent": intent_hint or "",
                    "analyzed_window_start_s": win_start_s,
                    "analyzed_window_end_s": win_end_s,
                    "source": "turbo_instant",
                    "accepted_optimization": True,
                    "scores": {
                        "predicted_ensemble_score": float(turbo_scores[0]) if turbo_scores else 0.0,
                        "explore": exp_val,
                    },
                    "preview_latency_ms": preview_ms,
                    "latency_ms": total_ms,
                    **prior_pred_extra,
                }
                if include_taste_context:
                    out_res["taste_context"] = self._build_taste_context(
                        dry_feats=dry_feats,
                        text_emb=text_emb,
                        seed_chain=seed_chain,
                        suggested_chain=turbo_instant_chain,
                        source="turbo_instant",
                        prompt=prompt,
                        mode=mode,
                    )
                return out_res
            if event_cb is not None:
                event_cb({"type": "stage", "stage": "ranking"})
            eval_cands: List[Tuple[str, List[Dict[str, Any]]]] = [(preview_source, normalize_chain_params(seed_chain))]
            scored = score_candidates_independent(
                fx_clap=self.fx_clap,
                dry_audio=window,
                text_emb=text_emb,
                candidates=eval_cands,
                sr=sr,
                explore=exp_val,
                avoid_chains=avoid_list,
                dry_fx_emb=dry_feats["dry_fx_emb"],
                dry_mel=dry_feats["dry_mel"],
                dry_corr=dry_feats["dry_corr"],
                fast_dsp=True,
            )
            win = scored["winner"]
            total_ms = (time.perf_counter() - t0) * 1000.0
            out_seed: Dict[str, Any] = {
                "chain": win["chain"],
                "ab_makeup_db": win["ab_makeup_db"],
                "engineer_note": preview_note,
                "qwen_intent": intent_hint or "",
                "analyzed_window_start_s": win_start_s,
                "analyzed_window_end_s": win_end_s,
                "source": win["source"],
                "accepted_optimization": scored["accepted_optimization"],
                "scores": {
                    "fx_clap_cos": win["fx_clap_cos"],
                    "vanilla_clap_cos": win["vanilla_clap_cos"],
                    "ensemble_score": win["ensemble_score"],
                    "min_avoid_distance": win["min_avoid_distance"],
                    "explore": exp_val,
                },
                "preview_latency_ms": preview_ms,
                "latency_ms": total_ms,
                **prior_pred_extra,
            }
            if include_taste_context:
                out_seed["taste_context"] = self._build_taste_context(
                    dry_feats=dry_feats,
                    text_emb=text_emb,
                    seed_chain=seed_chain,
                    suggested_chain=win["chain"],
                    source=win["source"],
                    prompt=prompt,
                    mode=mode,
                )
            return out_seed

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

        if self.turbo is not None:
            if event_cb is not None:
                event_cb({"type": "stage", "stage": "optimizing"})
            preserve_structure = mode == "refine" and not allow_struct
            candidates: List[Tuple[str, List[Dict[str, Any]]]] = [
                (preview_source, normalize_chain_params(seed_chain)),
            ]
            for idx_ep, ep in enumerate(extra_prior_cands):
                proj_ep = project_params_onto_structure(seed_chain, ep) if preserve_structure else ep
                candidates.append(("prior_alt_%d" % idx_ep, normalize_chain_params(proj_ep)))
            for idx_t, tc in enumerate(turbo_cands):
                proj = project_params_onto_structure(seed_chain, tc) if preserve_structure else tc
                candidates.append(("turbo_k%d_%d" % (turbo_k, idx_t), normalize_chain_params(proj)))
            if event_cb is not None:
                event_cb({"type": "stage", "stage": "ranking"})
            taste_margin = -0.03 * min(1.0, float(self.turbo.taste_strength)) if taste_active else 0.0
            scored = score_candidates_independent(
                fx_clap=self.fx_clap,
                dry_audio=window,
                text_emb=text_emb,
                candidates=candidates,
                sr=sr,
                accept_margin=taste_margin,
                explore=exp_val,
                avoid_chains=avoid_list,
                dry_fx_emb=dry_feats["dry_fx_emb"],
                dry_mel=dry_feats["dry_mel"],
                dry_corr=dry_feats["dry_corr"],
                fast_dsp=True,
                peak_limit=0.99 if taste_active else 1.5,
            )
            win = scored["winner"]
            accepted_opt = bool(scored["accepted_optimization"])
            deep_polished = False

            if (
                deep_polish
                and polish_steps > 0
                and len(win["chain"]) > 0
                and (cancel_check is None or not cancel_check())
            ):
                if event_cb is not None:
                    event_cb({"type": "stage", "stage": "polishing"})
                anchor_w = 0.14 if mode == "refine" else 0.02
                polished = optimize_chains_batched(
                    fx_clap=self.fx_clap,
                    dry_window=window,
                    text_emb=text_emb,
                    seed_chains=[win["chain"]],
                    sr=sr,
                    steps=int(polish_steps),
                    lr=0.095,
                    anchor_weight=anchor_w,
                    dry_fx_emb=dry_feats["dry_fx_emb"],
                    fast=True,
                    ensemble_loss=True,
                    explore=exp_val,
                    avoid_chains=avoid_list,
                    progress_cb=_prog,
                    cancel_check=cancel_check,
                )
                if polished and (cancel_check is None or not cancel_check()):
                    proj_p = project_params_onto_structure(seed_chain, polished[0]) if preserve_structure else polished[0]
                    polish_pool: List[Tuple[str, List[Dict[str, Any]]]] = [
                        ("prior_instant", win["chain"]),
                        ("local_deep_polish", normalize_chain_params(proj_p)),
                    ]
                    rescored = score_candidates_independent(
                        fx_clap=self.fx_clap,
                        dry_audio=window,
                        text_emb=text_emb,
                        candidates=polish_pool,
                        sr=sr,
                        accept_margin=0.0,
                        explore=exp_val,
                        avoid_chains=None,
                        dry_fx_emb=dry_feats["dry_fx_emb"],
                        dry_mel=dry_feats["dry_mel"],
                        dry_corr=dry_feats["dry_corr"],
                        fast_dsp=True,
                        two_stage_mps=False,
                        peak_limit=0.99 if taste_active else 1.5,
                    )
                    cand_p = rescored["candidates"][1]
                    cand_base = rescored["candidates"][0]
                    dist_ok = True
                    p_avoid_d = 1.0
                    if avoid_list:
                        p_avoid_d = min(chain_distance(cand_p["chain"], av) for av in avoid_list)
                        dist_ok = p_avoid_d >= min(0.06, float(win["min_avoid_distance"]))
                    if (
                        cand_p["sanity_penalty"] == 0.0
                        and cand_p["ensemble_score"] > cand_base["ensemble_score"]
                        and dist_ok
                    ):
                        win = dict(cand_p)
                        win["min_avoid_distance"] = float(p_avoid_d)
                        accepted_opt = True
                        deep_polished = True

            total_ms = (time.perf_counter() - t0) * 1000.0
            final_note = build_engineer_note(
                win["chain"],
                mode=mode,
                previous_chain=current_chain,
                intent_hint=intent_hint,
                ab_makeup_db=win["ab_makeup_db"],
            )
            out_turbo: Dict[str, Any] = {
                "chain": win["chain"],
                "ab_makeup_db": win["ab_makeup_db"],
                "engineer_note": final_note,
                "qwen_intent": intent_hint or "",
                "analyzed_window_start_s": win_start_s,
                "analyzed_window_end_s": win_end_s,
                "source": win["source"],
                "accepted_optimization": accepted_opt,
                "scores": {
                    "fx_clap_cos": win["fx_clap_cos"],
                    "vanilla_clap_cos": win["vanilla_clap_cos"],
                    "ensemble_score": win["ensemble_score"],
                    "seed_ensemble_score": scored["best_seed"]["ensemble_score"],
                    "min_avoid_distance": win["min_avoid_distance"],
                    "deep_polished": deep_polished,
                    "explore": exp_val,
                },
                "preview_latency_ms": preview_ms,
                "latency_ms": total_ms,
                **prior_pred_extra,
            }
            if include_taste_context:
                out_turbo["taste_context"] = self._build_taste_context(
                    dry_feats=dry_feats,
                    text_emb=text_emb,
                    seed_chain=seed_chain,
                    suggested_chain=win["chain"],
                    source=win["source"],
                    prompt=prompt,
                    mode=mode,
                )
            return out_turbo

        if event_cb is not None:
            event_cb({"type": "stage", "stage": "optimizing"})

        anchor_w = 0.22 if mode == "refine" else 0.10
        opt_chains = optimize_chains_batched(
            fx_clap=self.fx_clap,
            dry_window=window,
            text_emb=text_emb,
            seed_chains=[seed_chain],
            sr=sr,
            steps=refine_steps,
            lr=0.055,
            anchor_weight=anchor_w,
            dry_fx_emb=dry_feats["dry_fx_emb"],
            fast=True,
            ensemble_loss=True,
            explore=exp_val,
            avoid_chains=avoid_list,
            progress_cb=_prog,
            cancel_check=cancel_check,
        )
        if event_cb is not None:
            event_cb({"type": "stage", "stage": "ranking"})
        candidates = [
            (preview_source, normalize_chain_params(seed_chain)),
            ("local_refined", opt_chains[0]),
        ]
        for idx_p, pc in enumerate(extra_prior_cands):
            candidates.append(("prior_mode_%d" % (idx_p + 1), normalize_chain_params(pc)))
        scored = score_candidates_independent(
            fx_clap=self.fx_clap,
            dry_audio=window,
            text_emb=text_emb,
            candidates=candidates,
            sr=sr,
            explore=exp_val,
            avoid_chains=avoid_list,
            dry_fx_emb=dry_feats["dry_fx_emb"],
            dry_mel=dry_feats["dry_mel"],
            dry_corr=dry_feats["dry_corr"],
            fast_dsp=True,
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
        out_fallback: Dict[str, Any] = {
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
                "min_avoid_distance": win["min_avoid_distance"],
                "explore": exp_val,
            },
            "preview_latency_ms": preview_ms,
            "latency_ms": total_ms,
            **prior_pred_extra,
        }
        if include_taste_context:
            out_fallback["taste_context"] = self._build_taste_context(
                dry_feats=dry_feats,
                text_emb=text_emb,
                seed_chain=seed_chain,
                suggested_chain=win["chain"],
                source=win["source"],
                prompt=prompt,
                mode=mode,
            )
        return out_fallback
