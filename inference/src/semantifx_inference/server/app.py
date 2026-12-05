import argparse
import asyncio
import contextlib
import inspect
import ipaddress
import json
import os
import threading
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect

from ..engine.local_engine import LocalEngine
from ..ml.taste_store import (
    FeedbackContextCache,
    TastePreferences,
    TasteStore,
    default_taste_adapter_path,
    default_taste_log_path,
    default_preferences_path,
)
from ..ml.train_taste_dpo import train_taste_adapter
from .protocol_v2 import (
    AnalyzeRequestV2,
    AnalyzeResponseV2,
    TasteFeedbackRequest,
    TastePreferencesRequest,
    decode_audio_payload,
)
from .studio_engine import StudioServerEngine


def _is_loopback_host(host: Optional[str]) -> bool:
    if not host:
        return False
    h = str(host).strip().lower()
    if h in ("localhost", "testclient", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _gpu_inventory() -> List[Dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    items: List[Dict[str, Any]] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        items.append(
            {
                "index": idx,
                "name": props.name,
                "total_mb": round(total_b / (1024 * 1024), 1),
                "free_mb": round(free_b / (1024 * 1024), 1),
                "allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 1),
            }
        )
    return items


def _clamp_explore(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def create_app(
    runtime_mode: str = "local",
    device: Optional[str] = None,
    qwen_device: str = "cuda:0",
    dsp_device: str = "cuda:1",
    fx_clap_dir: Optional[str] = None,
    fx_prior_path: Optional[str] = None,
    fx_turbo_path: Optional[str] = None,
    enable_qwen: bool = False,
    qwen_timeout_s: float = 4.0,
    local_files_only: bool = True,
    engine_override: Any = None,
    bind_host: Optional[str] = None,
    taste_log_path: Optional[str] = None,
    taste_adapter_path: Optional[str] = None,
    taste_prefs_path: Optional[str] = None,
    auto_train_taste: bool = True,
) -> FastAPI:
    resolved_bind = bind_host or ("0.0.0.0" if runtime_mode == "server" else "127.0.0.1")
    taste_enabled_on_server = runtime_mode == "local" and _is_loopback_host(resolved_bind)
    t_log = taste_log_path or str(default_taste_log_path())
    t_adapter = taste_adapter_path or str(default_taste_adapter_path())
    t_prefs = taste_prefs_path or str(default_preferences_path())

    state: Dict[str, Any] = {
        "mode": runtime_mode,
        "bind_host": resolved_bind,
        "taste_enabled": taste_enabled_on_server,
        "auto_train_taste": bool(auto_train_taste),
        "warm": engine_override is not None,
        "engine": engine_override,
        "analysis_sem": asyncio.Semaphore(1),
        "feedback_cache": FeedbackContextCache(capacity=128, ttl_s=3600.0),
        "taste_store": TasteStore(log_path=t_log, adapter_path=t_adapter),
        "taste_prefs": TastePreferences(path=t_prefs),
        "train_lock": threading.Lock(),
        "training_in_progress": False,
        "last_trained_settled_count": 0,
    }

    def _check_taste_access(client_host: Optional[str]) -> None:
        if not state["taste_enabled"] or not _is_loopback_host(client_host):
            raise HTTPException(status_code=403, detail="Personal taste endpoints are restricted to local loopback mode")

    def _current_taste_stats() -> Dict[str, Any]:
        eng = state["engine"]
        turbo = getattr(eng, "turbo", None) if eng is not None else None
        adapter_active = bool(turbo is not None and hasattr(turbo, "has_active_taste_adapter") and turbo.has_active_taste_adapter())
        needs_retrain = bool(turbo is not None and getattr(turbo, "taste_adapter_needs_retrain", False))
        edits_trained = 0
        if adapter_active and turbo is not None:
            meta = getattr(turbo, "taste_adapter_meta", {}) or {}
            edits_trained = int(meta.get("edits_trained", 0))
        logging_on = state["taste_prefs"].is_logging_enabled()
        return state["taste_store"].stats(
            adapter_active=adapter_active,
            adapter_needs_retrain=needs_retrain,
            edits_trained=edits_trained,
            logging_enabled=logging_on,
        )

    def _run_taste_training_sync(expected_generation: int) -> Dict[str, Any]:
        with state["train_lock"]:
            if state["feedback_cache"].generation() != expected_generation:
                return {"trained": False, "reason": "invalidated"}
            eng = state["engine"]
            turbo = getattr(eng, "turbo", None) if eng is not None else None
            if turbo is None:
                return {"trained": False, "reason": "no_turbo_model"}
            state["training_in_progress"] = True
            try:
                records = state["taste_store"].read_all()
                fx_clap = getattr(eng, "fx_clap", None)
                text_enc = (
                    (lambda p: fx_clap.encode_text(p, normalize=True))
                    if fx_clap is not None and hasattr(fx_clap, "encode_text")
                    else None
                )
                res = train_taste_adapter(
                    turbo=turbo,
                    records=records,
                    output_path=None,
                    text_encoder=text_enc,
                    attach_to_turbo=False,
                )
                if not res.get("trained"):
                    return {"trained": False, "reason": str(res.get("reason", "not_trained"))}
                if state["feedback_cache"].generation() != expected_generation:
                    return {"trained": False, "reason": "invalidated"}
                adapter = res["adapter"]
                meta = {
                    "edits_trained": int(res.get("edits_trained", 0)),
                    "elapsed_s": round(float(res.get("elapsed_s", 0.0)), 3),
                }
                turbo.set_taste_adapter(adapter, strength=1.0, meta=meta)
                turbo.save_taste_adapter(state["taste_store"].adapter_path, meta=meta)
                state["last_trained_settled_count"] = int(res.get("edits_trained", 0))
                return {
                    "trained": True,
                    "edits_trained": int(res.get("edits_trained", 0)),
                    "elapsed_s": round(float(res.get("elapsed_s", 0.0)), 3),
                    "artifact_bytes": int(state["taste_store"].adapter_path.stat().st_size)
                    if state["taste_store"].adapter_path.exists()
                    else 0,
                }
            finally:
                state["training_in_progress"] = False

    def _maybe_schedule_auto_train() -> None:
        if not state["auto_train_taste"] or state["training_in_progress"]:
            return
        if not state["taste_store"].should_auto_train(int(state["last_trained_settled_count"])):
            return
        gen = state["feedback_cache"].generation()
        worker = threading.Thread(
            target=_run_taste_training_sync,
            args=(gen,),
            daemon=True,
        )
        worker.start()

    def _issue_token_if_allowed(res: Dict[str, Any], client_host: Optional[str]) -> str:
        ctx = res.pop("taste_context", None)
        if not ctx or not state["taste_enabled"] or not _is_loopback_host(client_host):
            return ""
        if not state["taste_prefs"].is_logging_enabled():
            return ""
        return state["feedback_cache"].issue(ctx)

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if state["engine"] is None:
            if runtime_mode == "server":
                state["engine"] = StudioServerEngine(
                    qwen_device=qwen_device,
                    dsp_device=dsp_device,
                    fx_clap_dir=fx_clap_dir,
                    fx_prior_path=fx_prior_path,
                    fx_turbo_path=fx_turbo_path,
                    enable_qwen=enable_qwen,
                    qwen_timeout_s=qwen_timeout_s,
                    local_files_only=local_files_only,
                )
            else:
                state["engine"] = LocalEngine(
                    device=device,
                    fx_clap_dir=fx_clap_dir,
                    fx_prior_path=fx_prior_path,
                    fx_turbo_path=fx_turbo_path,
                    local_files_only=local_files_only,
                    taste_adapter_path=t_adapter,
                    load_personal_taste=taste_enabled_on_server,
                )
        state["warm"] = True
        yield

    app = FastAPI(title="SemantiFX v2 Engine", version="2.3.0", lifespan=_lifespan)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        eng = state["engine"]
        loaded = []
        qwen_ready = False
        turbo_ready = False
        if isinstance(eng, StudioServerEngine):
            loaded = ["FXPriorNet", "FX-CLAP"]
            if eng.turbo is not None:
                loaded.append("FXTurboNet")
                turbo_ready = True
            if eng.qwen is not None:
                loaded.append("Qwen2-Audio-7B-Instruct")
                qwen_ready = True
        elif isinstance(eng, LocalEngine):
            loaded = ["FXPriorNet", "FX-CLAP"]
            if eng.turbo is not None:
                loaded.append("FXTurboNet")
                turbo_ready = True
        return {
            "status": "ok" if state["warm"] else "loading",
            "mode": state["mode"],
            "ready": bool(state["warm"]),
            "warm": bool(state["warm"]),
            "qwen_ready": qwen_ready,
            "turbo_ready": turbo_ready,
            "models": loaded,
            "gpus": _gpu_inventory(),
        }

    @app.post("/v2/taste/feedback")
    async def post_taste_feedback(req: TasteFeedbackRequest, request: Request) -> Dict[str, Any]:
        client_host = request.client.host if request.client is not None else None
        _check_taste_access(client_host)
        if not state["taste_prefs"].is_logging_enabled():
            return {
                "status": "ignored",
                "stored": False,
                "reason": "logging_disabled",
                "stats": _current_taste_stats(),
            }
        ctx, reason = state["feedback_cache"].consume(req.feedback_token, req.signal_type)
        if ctx is None:
            return {
                "status": "ignored",
                "stored": False,
                "reason": reason,
                "stats": _current_taste_stats(),
            }
        rec_payload: Dict[str, Any] = {
            "feedback_token": req.feedback_token,
            "request_id": req.request_id,
            "prompt": req.prompt or str(ctx.get("prompt", "")),
            "mode": req.mode,
            "explore": req.explore,
            "source": str(ctx.get("source", "")),
            "candidate_index": int(ctx.get("candidate_index", 0)),
            "adapter_id": str(ctx.get("adapter_id", "")),
            "base_turbo_fingerprint": str(ctx.get("base_turbo_fingerprint", "")),
            "fx_clap_fingerprint": str(ctx.get("fx_clap_fingerprint", "")),
            "schema_fingerprint": str(ctx.get("schema_fingerprint", "")),
            "dry_stats": ctx.get("dry_stats", []),
            "dry_fx_emb": ctx.get("dry_fx_emb", []),
            "dry_van_emb": ctx.get("dry_van_emb", []),
            "text_emb": ctx.get("text_emb", []),
            "seed_chain": ctx.get("seed_chain", []),
            "suggested_chain": ctx.get("suggested_chain") or req.suggested_chain,
            "settled_chain": req.settled_chain,
            "signal_type": req.signal_type,
            "dwell_s": req.dwell_s,
            "edit_delta_l2": req.edit_delta_l2,
        }
        state["taste_store"].append(rec_payload)
        _maybe_schedule_auto_train()
        return {
            "status": "ok",
            "stored": True,
            "stats": _current_taste_stats(),
        }

    @app.get("/v2/taste/stats")
    async def get_taste_stats(request: Request) -> Dict[str, Any]:
        client_host = request.client.host if request.client is not None else None
        _check_taste_access(client_host)
        return _current_taste_stats()

    @app.put("/v2/taste/preferences")
    async def put_taste_preferences(req: TastePreferencesRequest, request: Request) -> Dict[str, Any]:
        client_host = request.client.host if request.client is not None else None
        _check_taste_access(client_host)
        state["taste_prefs"].set_logging_enabled(req.taste_logging_enabled)
        return {
            "status": "ok",
            "stats": _current_taste_stats(),
        }

    @app.delete("/v2/taste/log")
    async def delete_taste_log(request: Request, reset_adapter: bool = True) -> Dict[str, Any]:
        client_host = request.client.host if request.client is not None else None
        _check_taste_access(client_host)
        state["feedback_cache"].invalidate_all()
        with state["train_lock"]:
            state["taste_store"].clear(reset_adapter=reset_adapter)
            state["last_trained_settled_count"] = 0
            if reset_adapter:
                eng = state["engine"]
                turbo = getattr(eng, "turbo", None) if eng is not None else None
                if turbo is not None and hasattr(turbo, "clear_taste_adapter"):
                    turbo.clear_taste_adapter()
        return {
            "status": "ok",
            "stats": _current_taste_stats(),
        }

    @app.post("/v2/taste/train")
    async def post_taste_train(request: Request) -> Dict[str, Any]:
        client_host = request.client.host if request.client is not None else None
        _check_taste_access(client_host)
        gen = state["feedback_cache"].generation()
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, lambda: _run_taste_training_sync(gen))
        return {
            "status": "ok" if res.get("trained") else "skipped",
            **res,
            "stats": _current_taste_stats(),
        }

    @app.post("/v2/analyze", response_model=AnalyzeResponseV2)
    async def analyze(req: AnalyzeRequestV2, request: Request) -> AnalyzeResponseV2:
        eng = state["engine"]
        client_host = request.client.host if request.client is not None else None
        want_taste_ctx = bool(
            state["taste_enabled"]
            and _is_loopback_host(client_host)
            and state["taste_prefs"].is_logging_enabled()
        )
        audio, sr = decode_audio_payload(
            audio_b64=req.audio_b64,
            audio_format=req.audio_format,
            sample_rate=req.sample_rate,
            channels=req.channels,
        )
        explore_clamped = _clamp_explore(req.explore)
        async with state["analysis_sem"]:
            if hasattr(eng, "analyze_async"):
                steps = req.steps if req.steps is not None else 16
                sig = inspect.signature(eng.analyze_async)
                kwargs: Dict[str, Any] = {
                    "audio": audio,
                    "prompt": req.prompt,
                    "sr": sr,
                    "mode": req.mode,
                    "current_chain": req.current_chain,
                    "capture_id": req.capture_id or None,
                    "optimize": req.optimize,
                    "steps": steps,
                }
                if "explore" in sig.parameters:
                    kwargs["explore"] = explore_clamped
                if "deep_polish" in sig.parameters:
                    kwargs["deep_polish"] = bool(req.deep_polish)
                if "polish_steps" in sig.parameters:
                    kwargs["polish_steps"] = 6 if req.deep_polish else 0
                if "avoid_chains" in sig.parameters:
                    kwargs["avoid_chains"] = req.avoid_chains
                res = await eng.analyze_async(**kwargs)
            else:
                steps = req.steps if req.steps is not None else 8
                loop = asyncio.get_running_loop()
                sig = inspect.signature(eng.analyze)
                sync_kwargs: Dict[str, Any] = {
                    "audio": audio,
                    "prompt": req.prompt,
                    "sr": sr,
                    "mode": req.mode,
                    "current_chain": req.current_chain,
                    "capture_id": req.capture_id or None,
                    "optimize": req.optimize,
                    "refine_steps": steps,
                }
                if "explore" in sig.parameters:
                    sync_kwargs["explore"] = explore_clamped
                if "deep_polish" in sig.parameters:
                    sync_kwargs["deep_polish"] = bool(req.deep_polish)
                if "avoid_chains" in sig.parameters:
                    sync_kwargs["avoid_chains"] = req.avoid_chains
                if "include_taste_context" in sig.parameters:
                    sync_kwargs["include_taste_context"] = want_taste_ctx
                res = await loop.run_in_executor(None, lambda: eng.analyze(**sync_kwargs))
        feedback_token = _issue_token_if_allowed(res, client_host)
        return AnalyzeResponseV2(
            request_id=req.request_id,
            capture_id=req.capture_id,
            base_revision=req.base_revision,
            mode=req.mode,
            chain=res["chain"],
            ab_makeup_db=float(res["ab_makeup_db"]),
            engineer_note=str(res["engineer_note"]),
            qwen_intent=str(res.get("qwen_intent", "")),
            analyzed_window_start_s=float(res.get("analyzed_window_start_s", 0.0)),
            analyzed_window_end_s=float(res.get("analyzed_window_end_s", 0.0)),
            source=str(res["source"]),
            accepted_optimization=bool(res["accepted_optimization"]),
            scores=dict(res["scores"]),
            preview_latency_ms=float(res["preview_latency_ms"]),
            latency_ms=float(res["latency_ms"]),
            qwen_used=bool(res.get("qwen_used", False)),
            qwen_latency_ms=res.get("qwen_latency_ms"),
            feedback_token=feedback_token,
        )

    @app.websocket("/v2/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        eng = state["engine"]
        client_host = ws.client.host if ws.client is not None else None
        send_lock = asyncio.Lock()
        active_task: Optional[asyncio.Task] = None
        active_req_id: str = ""
        active_cancel_evt: Optional[threading.Event] = None

        async def _send_json(payload: Dict[str, Any]) -> None:
            async with send_lock:
                await ws.send_text(json.dumps(payload))

        async def _cancel_active(send_ack: bool = False) -> None:
            nonlocal active_task, active_req_id, active_cancel_evt
            if active_cancel_evt is not None:
                active_cancel_evt.set()
            req_to_ack = active_req_id
            if active_task is not None and not active_task.done():
                active_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await active_task
            active_task = None
            active_cancel_evt = None
            active_req_id = ""
            if send_ack and req_to_ack:
                with contextlib.suppress(Exception):
                    await _send_json({"type": "cancelled", "request_id": req_to_ack})

        async def _run_analysis(req: AnalyzeRequestV2, cancel_evt: threading.Event) -> None:
            async def _send_evt(evt: Dict[str, Any]) -> None:
                if cancel_evt.is_set():
                    return
                frame = {
                    "request_id": req.request_id,
                    "capture_id": req.capture_id,
                    "base_revision": req.base_revision,
                    **evt,
                }
                await _send_json(frame)

            try:
                want_taste_ctx = bool(
                    state["taste_enabled"]
                    and _is_loopback_host(client_host)
                    and state["taste_prefs"].is_logging_enabled()
                )
                audio, sr = decode_audio_payload(
                    audio_b64=req.audio_b64,
                    audio_format=req.audio_format,
                    sample_rate=req.sample_rate,
                    channels=req.channels,
                )
                explore_clamped = _clamp_explore(req.explore)
                sem: asyncio.Semaphore = state["analysis_sem"]
                if sem.locked():
                    await _send_evt({"type": "stage", "stage": "queued"})
                async with sem:
                    if cancel_evt.is_set():
                        return
                    if hasattr(eng, "analyze_async"):
                        steps = req.steps if req.steps is not None else 16
                        sig = inspect.signature(eng.analyze_async)
                        kwargs: Dict[str, Any] = {
                            "audio": audio,
                            "prompt": req.prompt,
                            "sr": sr,
                            "mode": req.mode,
                            "current_chain": req.current_chain,
                            "capture_id": req.capture_id or None,
                            "optimize": req.optimize,
                            "steps": steps,
                            "event_cb": _send_evt,
                        }
                        if "explore" in sig.parameters:
                            kwargs["explore"] = explore_clamped
                        if "deep_polish" in sig.parameters:
                            kwargs["deep_polish"] = bool(req.deep_polish)
                        if "polish_steps" in sig.parameters:
                            kwargs["polish_steps"] = 6 if req.deep_polish else 0
                        if "avoid_chains" in sig.parameters:
                            kwargs["avoid_chains"] = req.avoid_chains
                        if "cancel_check" in sig.parameters:
                            kwargs["cancel_check"] = cancel_evt.is_set
                        res = await eng.analyze_async(**kwargs)
                    else:
                        steps = req.steps if req.steps is not None else 8
                        loop = asyncio.get_running_loop()

                        def _sync_cb(evt: Dict[str, Any]) -> None:
                            if not cancel_evt.is_set():
                                asyncio.run_coroutine_threadsafe(_send_evt(evt), loop)

                        sig = inspect.signature(eng.analyze)
                        sync_kwargs: Dict[str, Any] = {
                            "audio": audio,
                            "prompt": req.prompt,
                            "sr": sr,
                            "mode": req.mode,
                            "current_chain": req.current_chain,
                            "capture_id": req.capture_id or None,
                            "optimize": req.optimize,
                            "refine_steps": steps,
                            "event_cb": _sync_cb,
                        }
                        if "explore" in sig.parameters:
                            sync_kwargs["explore"] = explore_clamped
                        if "deep_polish" in sig.parameters:
                            sync_kwargs["deep_polish"] = bool(req.deep_polish)
                        if "avoid_chains" in sig.parameters:
                            sync_kwargs["avoid_chains"] = req.avoid_chains
                        if "cancel_check" in sig.parameters:
                            sync_kwargs["cancel_check"] = cancel_evt.is_set
                        if "include_taste_context" in sig.parameters:
                            sync_kwargs["include_taste_context"] = want_taste_ctx
                        res = await loop.run_in_executor(None, lambda: eng.analyze(**sync_kwargs))
                if cancel_evt.is_set():
                    return
                feedback_token = _issue_token_if_allowed(res, client_host)
                final_payload = {
                    "type": "final",
                    "mode": req.mode,
                    "qwen_intent": str(res.get("qwen_intent", "")),
                    "analyzed_window_start_s": float(res.get("analyzed_window_start_s", 0.0)),
                    "analyzed_window_end_s": float(res.get("analyzed_window_end_s", 0.0)),
                    "feedback_token": feedback_token,
                    **res,
                }
                await _send_evt(final_payload)
            except asyncio.CancelledError:
                cancel_evt.set()
                raise
            except Exception as exc:
                with contextlib.suppress(Exception):
                    await _send_json(
                        {
                            "type": "error",
                            "request_id": req.request_id,
                            "capture_id": req.capture_id,
                            "base_revision": req.base_revision,
                            "error": str(exc),
                        }
                    )

        try:
            while True:
                raw_msg = await ws.receive_text()
                req_id_hint = ""
                try:
                    data = json.loads(raw_msg)
                    if not isinstance(data, dict):
                        raise ValueError("WebSocket message must be a JSON object")
                    req_id_hint = str(data.get("request_id", ""))
                    if data.get("type") == "cancel":
                        target_id = str(data.get("request_id", ""))
                        if active_task is not None and (not target_id or target_id == active_req_id):
                            await _cancel_active(send_ack=True)
                        else:
                            await _send_json({"type": "cancelled", "request_id": target_id})
                        continue
                    req = AnalyzeRequestV2(**data)
                except Exception as exc:
                    await _send_json(
                        {
                            "type": "error",
                            "request_id": req_id_hint,
                            "error": str(exc),
                        }
                    )
                    continue

                await _cancel_active(send_ack=False)
                active_req_id = req.request_id
                active_cancel_evt = threading.Event()
                active_task = asyncio.create_task(_run_analysis(req, active_cancel_evt))
        except WebSocketDisconnect:
            await _cancel_active(send_ack=False)
            return
        except Exception as exc:
            await _cancel_active(send_ack=False)
            with contextlib.suppress(Exception):
                await _send_json({"type": "error", "request_id": active_req_id, "error": str(exc)})

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default=os.environ.get("SEMANTIFX_MODE", "local"), choices=("local", "server"))
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--qwen-device", type=str, default="cuda:0")
    parser.add_argument("--dsp-device", type=str, default="cuda:1")
    parser.add_argument("--fx-clap-dir", type=str, default=None)
    parser.add_argument("--fx-prior-path", type=str, default=None)
    parser.add_argument("--fx-turbo-path", type=str, default=None)
    parser.add_argument("--enable-qwen", action="store_true")
    parser.add_argument("--no-qwen", action="store_true")
    parser.add_argument("--qwen-timeout", type=float, default=4.0)
    args = parser.parse_args()

    host = args.host or ("0.0.0.0" if args.mode == "server" else "127.0.0.1")
    port = args.port or (8420 if args.mode == "server" else 8421)
    use_qwen = bool(args.enable_qwen and not args.no_qwen)
    app = create_app(
        runtime_mode=args.mode,
        device=args.device,
        qwen_device=args.qwen_device,
        dsp_device=args.dsp_device,
        fx_clap_dir=args.fx_clap_dir,
        fx_prior_path=args.fx_prior_path,
        fx_turbo_path=args.fx_turbo_path,
        enable_qwen=use_qwen,
        qwen_timeout_s=args.qwen_timeout,
        local_files_only=True,
        bind_host=host,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
