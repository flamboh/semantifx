import argparse
import asyncio
import contextlib
import inspect
import json
import os
import threading
from typing import Any, Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from ..engine.local_engine import LocalEngine
from .protocol_v2 import AnalyzeRequestV2, AnalyzeResponseV2, decode_audio_payload
from .studio_engine import StudioServerEngine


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
) -> FastAPI:
    state: Dict[str, Any] = {
        "mode": runtime_mode,
        "warm": engine_override is not None,
        "engine": engine_override,
        "analysis_sem": asyncio.Semaphore(1),
    }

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

    @app.post("/v2/analyze", response_model=AnalyzeResponseV2)
    async def analyze(req: AnalyzeRequestV2) -> AnalyzeResponseV2:
        eng = state["engine"]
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
                res = await loop.run_in_executor(None, lambda: eng.analyze(**sync_kwargs))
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
        )

    @app.websocket("/v2/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        eng = state["engine"]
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
                        res = await loop.run_in_executor(None, lambda: eng.analyze(**sync_kwargs))
                if cancel_evt.is_set():
                    return
                final_payload = {
                    "type": "final",
                    "mode": req.mode,
                    "qwen_intent": str(res.get("qwen_intent", "")),
                    "analyzed_window_start_s": float(res.get("analyzed_window_start_s", 0.0)),
                    "analyzed_window_end_s": float(res.get("analyzed_window_end_s", 0.0)),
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
    )
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
