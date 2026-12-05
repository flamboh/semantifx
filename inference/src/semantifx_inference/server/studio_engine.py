import asyncio
import hashlib
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from ..dsp.chain import ensure_stereo_batch, render_chain
from ..dsp.reverb import _get_reverb_basis
from ..engine.acceptance import (
    compute_ab_makeup_db,
    extract_loudest_window_with_bounds,
    score_candidates_independent,
)
from ..engine.engineer_note import build_engineer_note
from ..engine.local_engine import resolve_checkpoint_paths, resolve_turbo_checkpoint_path
from ..engine.optimizer import optimize_chains_batched
from ..engine.refine_parser import (
    apply_refine_heuristics,
    project_params_onto_structure,
    prompt_requests_structure_change,
)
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
from .qwen_planner import QwenAudioPlanner, apply_qwen_plan_to_chain


class StudioServerEngine:
    def __init__(
        self,
        qwen_device: str = "cuda:0",
        dsp_device: str = "cuda:1",
        fx_clap_dir: Optional[str | Path] = None,
        fx_prior_path: Optional[str | Path] = None,
        fx_turbo_path: Optional[str | Path] = None,
        enable_qwen: bool = False,
        qwen_timeout_s: float = 4.0,
        local_files_only: bool = True,
        cache_capacity: int = 64,
        compile_clap: bool = False,
    ) -> None:
        self.qwen_device = qwen_device
        if torch.cuda.is_available():
            if not enable_qwen and dsp_device == "cuda:1" and torch.cuda.device_count() == 1:
                self.dsp_device = torch.device("cuda:0")
            else:
                self.dsp_device = torch.device(dsp_device)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.dsp_device = torch.device("mps")
        else:
            self.dsp_device = torch.device("cpu")

        clap_dir, prior_path = resolve_checkpoint_paths(fx_clap_dir, fx_prior_path)
        turbo_path = resolve_turbo_checkpoint_path(fx_turbo_path)
        adapter = clap_dir if (clap_dir / "fx_clap_adapter.pt").exists() else None
        self.fx_clap = FXClapModel.from_pretrained(
            adapter_dir=adapter,
            device=self.dsp_device,
            local_files_only=local_files_only,
            high_precision=False,
        )
        self.fx_clap.eval()

        vanilla_dev: Optional[torch.device] = None
        if self.dsp_device.type == "cuda" and torch.cuda.device_count() >= 2 and not enable_qwen:
            other_idx = 0 if (self.dsp_device.index or 0) == 1 else 1
            vanilla_dev = torch.device("cuda:%d" % other_idx)
        self.vanilla_device = vanilla_dev if vanilla_dev is not None else self.dsp_device
        self.fx_clap.build_fast_inference_clones(
            vanilla_device=self.vanilla_device,
            compile_audio=bool(compile_clap),
        )

        prior_dev = torch.device("cpu") if self.dsp_device.type == "mps" else self.dsp_device
        self.prior = FXPriorNet.load_checkpoint(prior_path, map_location=prior_dev)
        self.prior.eval()
        self.turbo: Optional[FXTurboNet] = None
        if turbo_path.exists():
            self.turbo = FXTurboNet.load_checkpoint(turbo_path, map_location=prior_dev)
            self.turbo.eval()
        self.qwen: Optional[QwenAudioPlanner] = None
        if enable_qwen:
            self.qwen = QwenAudioPlanner(
                device=qwen_device,
                timeout_s=qwen_timeout_s,
                local_files_only=local_files_only,
            )
        self._dry_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._cache_capacity = int(cache_capacity)
        with torch.no_grad():
            dummy_txt = self.fx_clap.encode_text("warm studio tone", normalize=True)
            stats_dim = self.turbo.stats_dim if self.turbo is not None else 10
            dummy_stats = torch.zeros((1, stats_dim), device=prior_dev, dtype=torch.float32)
            self.prior.predict_instant(dummy_txt, dummy_txt, dummy_stats)
            if self.turbo is not None:
                dummy_cnt = torch.zeros((1, NUM_EFFECT_TYPES), device=prior_dev, dtype=torch.float32)
                dummy_u = torch.full((1, INSTANCE_PARAM_DIM), 0.5, device=prior_dev, dtype=torch.float32)
                self.turbo(dummy_txt, dummy_txt, dummy_txt, dummy_stats, dummy_cnt, dummy_u)
            _get_reverb_basis(CLAP_SAMPLE_RATE, self.dsp_device, torch.float32)
            dummy_wav = torch.zeros((1, 2, 1024), device=self.dsp_device, dtype=torch.float32)
            render_chain(
                dummy_wav,
                CLAP_SAMPLE_RATE,
                [{"effect_type": eff, "parameters": {}} for eff in EFFECT_ORDER],
                fast=True,
            )

    def _audio_cache_key(self, audio: torch.Tensor, capture_id: Optional[str]) -> str:
        if capture_id:
            return "cid:" + capture_id
        arr = audio.detach().cpu().float().numpy()
        step = max(1, arr.size // 4096)
        return "sha1:" + hashlib.sha1(arr.reshape(-1)[::step].tobytes()).hexdigest()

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

        stereo, _ = ensure_stereo_batch(audio.to(device=self.dsp_device, dtype=torch.float32))
        window, win_start_s, win_end_s = extract_loudest_window_with_bounds(stereo, sr=sr, window_s=4.5)
        dry_mel = self.fx_clap.frontend(window)
        dry_vanilla_emb = self.fx_clap.encode_mel_vanilla(dry_mel).detach()
        dry_fx_emb = self.fx_clap.encode_mel_wet(dry_mel, normalize=True).detach()
        stats = extract_audio_stats(window, sr=sr)
        stats_vec = audio_stats_to_vector(stats, sr=sr).detach()
        dry_corr = float(stats["lr_correlation"][0].item())
        entry: Dict[str, Any] = {
            "window": window,
            "window_cpu": window.detach().cpu(),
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

    async def _emit(
        self,
        event_cb: Optional[Callable[[Dict[str, Any]], Any]],
        evt: Dict[str, Any],
    ) -> None:
        if event_cb is None:
            return
        maybe_coro = event_cb(evt)
        if asyncio.iscoroutine(maybe_coro):
            await maybe_coro

    async def analyze_async(
        self,
        audio: torch.Tensor,
        prompt: str,
        sr: int = CLAP_SAMPLE_RATE,
        mode: str = "shape",
        current_chain: Optional[Sequence[Mapping[str, Any]]] = None,
        capture_id: Optional[str] = None,
        optimize: bool = True,
        steps: int = 16,
        k_candidates: int = 8,
        polish_steps: int = 0,
        polish_top_k: int = 2,
        explore: float = 0.0,
        deep_polish: bool = True,
        avoid_chains: Optional[Sequence[Sequence[Mapping[str, Any]]]] = None,
        event_cb: Optional[Callable[[Dict[str, Any]], Any]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        _ = deep_polish
        t0 = time.perf_counter()
        exp_val = max(0.0, min(1.0, float(explore)))
        avoid_list = [normalize_chain_params(c) for c in (avoid_chains or []) if c]
        dry_feats = self.get_dry_features(audio, sr=sr, capture_id=capture_id)
        window = dry_feats["window"]
        win_start_s = float(dry_feats["window_start_s"])
        win_end_s = float(dry_feats["window_end_s"])
        text_emb = self.fx_clap.encode_text(prompt, normalize=True)

        preserve_structure = (
            mode == "refine"
            and current_chain is not None
            and len(current_chain) > 0
            and not prompt_requests_structure_change(prompt)
        )

        qwen_task: Optional[asyncio.Task] = None
        if self.qwen is not None:
            await self._emit(event_cb, {"type": "stage", "stage": "qwen_planning"})
            qwen_task = asyncio.create_task(
                self.qwen.plan_async(
                    audio=dry_feats["window_cpu"],
                    sr=sr,
                    prompt=prompt,
                    mode=mode,
                    current_chain=current_chain,
                )
            )

        prior_exp = max(exp_val, 0.45 if avoid_list else 0.0)
        if mode == "refine" and current_chain is not None and len(current_chain) > 0:
            instant_chain, applied = apply_refine_heuristics(
                current_chain,
                prompt,
                allow_structure_change=not preserve_structure,
            )
            preview_source = "refine_seed"
            refine_hint = ("Applied %s" % ", ".join(applied)) if applied else None
            prior_cands: List[List[Dict[str, Any]]] = [instant_chain]
            active_types = [s["effect_type"] for s in instant_chain if not s.get("bypassed", False)]
            prior_pred = self.prior.sample_candidates(
                text_emb=text_emb,
                dry_emb=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
                k=max(2, k_candidates - 2),
                forced_effects=active_types if active_types else None,
                explore=prior_exp,
            )
            for pc in prior_pred[: max(1, k_candidates - 2)]:
                prior_cands.append(
                    project_params_onto_structure(instant_chain, pc) if preserve_structure else pc
                )
        else:
            prior_out = self.prior.predict_instant(
                text_emb=text_emb,
                dry_emb=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
                explore=exp_val,
            )
            instant_chain = prior_out["chain"]
            preview_source = "prior_instant"
            refine_hint = None
            prior_cands = self.prior.sample_candidates(
                text_emb=text_emb,
                dry_emb=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
                k=max(16, k_candidates) if self.turbo is not None else k_candidates,
                explore=prior_exp,
            )

        need_preview_render = (event_cb is not None) or (not optimize) or (steps <= 0)
        preview_ab_db = 0.0
        if need_preview_render:
            with torch.no_grad():
                short_win = window[..., : min(int(window.shape[-1]), int(sr))]
                preview_wet = render_chain(short_win, sr, instant_chain, fast=True) if instant_chain else short_win
                preview_ab_db = compute_ab_makeup_db(short_win, preview_wet)
        preview_ms = (time.perf_counter() - t0) * 1000.0
        preview_note = build_engineer_note(
            instant_chain,
            mode=mode,
            previous_chain=current_chain,
            intent_hint=refine_hint,
            ab_makeup_db=preview_ab_db,
        )

        await self._emit(
            event_cb,
            {
                "type": "preview",
                "chain": instant_chain,
                "ab_makeup_db": preview_ab_db,
                "engineer_note": preview_note,
                "qwen_intent": refine_hint or "",
                "analyzed_window_start_s": win_start_s,
                "analyzed_window_end_s": win_end_s,
                "source": preview_source,
                "latency_ms": preview_ms,
            },
        )

        qwen_plan: Optional[Dict[str, Any]] = None
        qwen_ms: Optional[float] = None
        if qwen_task is not None:
            try:
                qwen_plan, qwen_ms = await qwen_task
            except asyncio.CancelledError:
                qwen_task.cancel()
                raise

        qwen_chain: Optional[List[Dict[str, Any]]] = None
        qwen_intent: Optional[str] = refine_hint
        if qwen_plan is not None:
            qwen_intent = qwen_plan.get("intent") or refine_hint
            forced_effs = (
                [s["effect_type"] for s in instant_chain if not s.get("bypassed", False)]
                if preserve_structure
                else qwen_plan["effects"]
            )
            qwen_forced = self.prior.predict_instant(
                text_emb=text_emb,
                dry_emb=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
                forced_effects=forced_effs if forced_effs else None,
            )
            qwen_chain = apply_qwen_plan_to_chain(
                plan=qwen_plan,
                base_prior_chain=qwen_forced["chain"],
                mode=mode,
                current_chain=current_chain,
                prompt=prompt,
                allow_structure_change=not preserve_structure,
            )

        unopt_pool: List[Tuple[str, List[Dict[str, Any]]]] = [
            (preview_source, normalize_chain_params(instant_chain)),
        ]
        if qwen_chain is not None:
            unopt_pool.append(("qwen_seed", normalize_chain_params(qwen_chain)))

        if not optimize or steps <= 0 or (cancel_check is not None and cancel_check()):
            await self._emit(event_cb, {"type": "stage", "stage": "ranking"})
            scored = score_candidates_independent(
                fx_clap=self.fx_clap,
                dry_audio=window,
                text_emb=text_emb,
                candidates=unopt_pool,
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
            note = build_engineer_note(
                win["chain"],
                mode=mode,
                previous_chain=current_chain,
                intent_hint=qwen_intent,
                ab_makeup_db=win["ab_makeup_db"],
            )
            return {
                "chain": win["chain"],
                "ab_makeup_db": win["ab_makeup_db"],
                "engineer_note": note,
                "qwen_intent": qwen_intent or "",
                "analyzed_window_start_s": win_start_s,
                "analyzed_window_end_s": win_end_s,
                "source": win["source"],
                "accepted_optimization": False,
                "scores": {
                    "fx_clap_cos": win["fx_clap_cos"],
                    "vanilla_clap_cos": win["vanilla_clap_cos"],
                    "ensemble_score": win["ensemble_score"],
                    "min_avoid_distance": win["min_avoid_distance"],
                    "explore": exp_val,
                },
                "preview_latency_ms": preview_ms,
                "latency_ms": total_ms,
                "qwen_used": qwen_plan is not None,
                "qwen_latency_ms": qwen_ms,
            }

        if self.turbo is not None:
            await self._emit(event_cb, {"type": "stage", "stage": "optimizing"})
            turbo_seeds: List[List[Dict[str, Any]]] = []
            seen_sigs: set[Tuple[str, ...]] = set()
            if qwen_chain is not None and len(qwen_chain) > 0:
                norm_q = normalize_chain_params(qwen_chain)
                turbo_seeds.append(norm_q)
                seen_sigs.add(tuple(s["effect_type"] for s in norm_q if not s.get("bypassed", False)))

            cleaned_prior: List[List[Dict[str, Any]]] = []
            for pc in prior_cands:
                if len(pc) > 0:
                    cleaned_prior.append(
                        normalize_chain_params(
                            project_params_onto_structure(instant_chain, pc) if preserve_structure else pc
                        )
                    )

            if avoid_list and cleaned_prior:
                cleaned_prior.sort(
                    key=lambda c: min(chain_distance(c, av) for av in avoid_list),
                    reverse=True,
                )

            if cleaned_prior and len(turbo_seeds) < 4:
                turbo_seeds.append(cleaned_prior[0])
                seen_sigs.add(tuple(s["effect_type"] for s in cleaned_prior[0] if not s.get("bypassed", False)))

            for pc in cleaned_prior[1:]:
                if len(turbo_seeds) >= 4:
                    break
                sig_pc = tuple(s["effect_type"] for s in pc if not s.get("bypassed", False))
                if sig_pc not in seen_sigs:
                    turbo_seeds.append(pc)
                    seen_sigs.add(sig_pc)

            for pc in cleaned_prior[1:]:
                if len(turbo_seeds) >= 4:
                    break
                if pc not in turbo_seeds:
                    turbo_seeds.append(pc)

            if not turbo_seeds and instant_chain:
                turbo_seeds.append(normalize_chain_params(instant_chain))

            turbo_exp = max(exp_val, 0.30 if avoid_list else 0.0)
            turbo_refined, _ = self.turbo.refine_seed_chains(
                z_text=text_emb,
                z_dry_fx=dry_feats["dry_fx_emb"],
                z_dry_van=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
                seed_chains=turbo_seeds,
                top_k_per_seed=self.turbo.num_candidates,
                explore=turbo_exp,
            )
            await self._emit(event_cb, {"type": "stage", "stage": "ranking"})
            all_candidates: List[Tuple[str, List[Dict[str, Any]]]] = list(unopt_pool)
            for idx_tr, tr_ch in enumerate(turbo_refined):
                proj = project_params_onto_structure(instant_chain, tr_ch) if preserve_structure else tr_ch
                all_candidates.append(("turbo_k32_%d" % idx_tr, normalize_chain_params(proj)))

            scored = score_candidates_independent(
                fx_clap=self.fx_clap,
                dry_audio=window,
                text_emb=text_emb,
                candidates=all_candidates,
                sr=sr,
                accept_margin=0.0,
                explore=exp_val,
                avoid_chains=avoid_list,
                dry_fx_emb=dry_feats["dry_fx_emb"],
                dry_mel=dry_feats["dry_mel"],
                dry_corr=dry_feats["dry_corr"],
                fast_dsp=True,
            )
            win = scored["winner"]
            accepted_opt = bool(scored["accepted_optimization"])
            num_eval_cands = len(all_candidates)

            if polish_steps > 0 and polish_top_k > 0 and (cancel_check is None or not cancel_check()):
                ranked_cands = sorted(
                    scored["candidates"],
                    key=lambda c: float(c["selection_score"]),
                    reverse=True,
                )
                win_sig = tuple(s["effect_type"] for s in win["chain"] if not s.get("bypassed", False))
                top_chains: List[List[Dict[str, Any]]] = []
                if len(win["chain"]) > 0:
                    top_chains.append(win["chain"])
                for rc in ranked_cands:
                    if len(top_chains) >= int(polish_top_k):
                        break
                    rc_ch = rc["chain"]
                    if not rc_ch or rc_ch == win["chain"]:
                        continue
                    rc_sig = tuple(s["effect_type"] for s in rc_ch if not s.get("bypassed", False))
                    if rc_sig == win_sig:
                        top_chains.append(rc_ch)
                if top_chains:
                    anchor_w = 0.14 if mode == "refine" else 0.02
                    polished = optimize_chains_batched(
                        fx_clap=self.fx_clap,
                        dry_window=window,
                        text_emb=text_emb,
                        seed_chains=top_chains,
                        sr=sr,
                        steps=int(polish_steps),
                        lr=0.095,
                        anchor_weight=anchor_w,
                        dry_fx_emb=dry_feats["dry_fx_emb"],
                        fast=True,
                        ensemble_loss=True,
                        explore=exp_val,
                        avoid_chains=avoid_list,
                        cancel_check=cancel_check,
                    )
                    polish_pool: List[Tuple[str, List[Dict[str, Any]]]] = [
                        ("prior_instant", win["chain"]),
                    ]
                    for idx_p, pch in enumerate(polished):
                        proj_p = project_params_onto_structure(instant_chain, pch) if preserve_structure else pch
                        polish_pool.append(("turbo_polish_%d" % idx_p, normalize_chain_params(proj_p)))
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
                    )
                    num_eval_cands += len(polished)
                    best_p = max(rescored["candidates"][1:], key=lambda x: x["ensemble_score"])
                    base_p = rescored["candidates"][0]
                    dist_ok = True
                    p_avoid_d = 1.0
                    if avoid_list:
                        p_avoid_d = min(chain_distance(best_p["chain"], av) for av in avoid_list)
                        dist_ok = p_avoid_d >= min(0.06, float(win["min_avoid_distance"]))
                    if (
                        best_p["sanity_penalty"] == 0.0
                        and best_p["ensemble_score"] > base_p["ensemble_score"]
                        and dist_ok
                    ):
                        win = dict(best_p)
                        win["min_avoid_distance"] = float(p_avoid_d)
                        accepted_opt = True

            total_ms = (time.perf_counter() - t0) * 1000.0
            note = build_engineer_note(
                win["chain"],
                mode=mode,
                previous_chain=current_chain,
                intent_hint=qwen_intent,
                ab_makeup_db=win["ab_makeup_db"],
            )
            return {
                "chain": win["chain"],
                "ab_makeup_db": win["ab_makeup_db"],
                "engineer_note": note,
                "qwen_intent": qwen_intent or "",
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
                    "num_candidates": num_eval_cands,
                    "explore": exp_val,
                },
                "preview_latency_ms": preview_ms,
                "latency_ms": total_ms,
                "qwen_used": qwen_plan is not None,
                "qwen_latency_ms": qwen_ms,
            }

        batch_seeds: List[List[Dict[str, Any]]] = []
        batch_labels: List[str] = []
        if qwen_chain is not None and len(qwen_chain) > 0:
            batch_seeds.append(qwen_chain)
            batch_labels.append("qwen_optimized")
            qwen_active_types = [s["effect_type"] for s in qwen_chain if not s.get("bypassed", False)]
            qwen_modes = self.prior.sample_candidates(
                text_emb=text_emb,
                dry_emb=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
                k=3,
                forced_effects=qwen_active_types if qwen_active_types else None,
                explore=prior_exp,
            )
            for idx_qm, qm in enumerate(qwen_modes):
                batch_seeds.append(
                    project_params_onto_structure(instant_chain, qm) if preserve_structure else qm
                )
                batch_labels.append("qwen_prior_opt_%d" % idx_qm)
        if preserve_structure:
            for idx_pc, pc in enumerate(prior_cands):
                if len(batch_seeds) >= k_candidates:
                    break
                batch_seeds.append(project_params_onto_structure(instant_chain, pc))
                batch_labels.append("prior_opt_%d" % idx_pc)
        else:
            active_types = [s["effect_type"] for s in instant_chain if not s.get("bypassed", False)]
            primary_prior_modes = self.prior.sample_candidates(
                text_emb=text_emb,
                dry_emb=dry_feats["dry_vanilla_emb"],
                dry_stats=dry_feats["dry_stats"],
                k=max(4, k_candidates - len(batch_seeds)),
                forced_effects=active_types if active_types else None,
                explore=prior_exp,
            )
            for idx_pc, pc in enumerate(primary_prior_modes):
                if len(batch_seeds) >= k_candidates:
                    break
                batch_seeds.append(pc)
                batch_labels.append("prior_opt_%d" % idx_pc)

        await self._emit(event_cb, {"type": "stage", "stage": "optimizing"})
        loop = asyncio.get_running_loop()

        def _sync_progress(step: int, total: int, best_cos: float) -> None:
            if event_cb is None:
                return
            evt = {
                "type": "progress",
                "step": step,
                "total_steps": total,
                "fraction": float(step) / float(max(1, total)),
                "score": best_cos,
            }
            res = event_cb(evt)
            if asyncio.iscoroutine(res):
                asyncio.run_coroutine_threadsafe(res, loop)

        anchor_w = 0.22 if mode == "refine" else 0.08
        opt_chains = await loop.run_in_executor(
            None,
            lambda: optimize_chains_batched(
                fx_clap=self.fx_clap,
                dry_window=window,
                text_emb=text_emb,
                seed_chains=batch_seeds,
                sr=sr,
                steps=steps,
                lr=0.05,
                anchor_weight=anchor_w,
                dry_fx_emb=dry_feats["dry_fx_emb"],
                fast=True,
                ensemble_loss=True,
                explore=exp_val,
                avoid_chains=avoid_list,
                progress_cb=_sync_progress,
                cancel_check=cancel_check,
            ),
        )

        await self._emit(event_cb, {"type": "stage", "stage": "ranking"})
        all_candidates: List[Tuple[str, List[Dict[str, Any]]]] = list(unopt_pool)
        for lbl, ch in zip(batch_labels, opt_chains):
            all_candidates.append((lbl, ch))

        scored = score_candidates_independent(
            fx_clap=self.fx_clap,
            dry_audio=window,
            text_emb=text_emb,
            candidates=all_candidates,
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
        note = build_engineer_note(
            win["chain"],
            mode=mode,
            previous_chain=current_chain,
            intent_hint=qwen_intent,
            ab_makeup_db=win["ab_makeup_db"],
        )
        return {
            "chain": win["chain"],
            "ab_makeup_db": win["ab_makeup_db"],
            "engineer_note": note,
            "qwen_intent": qwen_intent or "",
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
                "num_candidates": len(all_candidates),
                "explore": exp_val,
            },
            "preview_latency_ms": preview_ms,
            "latency_ms": total_ms,
            "qwen_used": qwen_plan is not None,
            "qwen_latency_ms": qwen_ms,
        }
