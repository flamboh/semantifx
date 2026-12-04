import asyncio
import json
import math
import random
import tempfile
import time
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from semantifx_inference.dsp.chain import default_parameters, render_chain, validate_chain
from semantifx_inference.engine.acceptance import acoustic_sanity_penalty, compute_ab_makeup_db, extract_loudest_window
from semantifx_inference.engine.engineer_note import build_engineer_note
from semantifx_inference.engine.local_engine import LocalEngine, resolve_checkpoint_paths
from semantifx_inference.engine.optimizer import optimize_chains_batched
from semantifx_inference.engine.refine_parser import apply_refine_heuristics, prompt_requests_structure_change
from semantifx_inference.ml.clap_frontend import CLAP_SAMPLE_RATE
from semantifx_inference.ml.fx_clap import FXClapModel, LoRALinear, ResidualDeltaFXHead
from semantifx_inference.ml.fx_prior import FXPriorNet
from semantifx_inference.ml.param_codec import (
    CLAP_OPT_MASK,
    EFFECT_ORDER,
    EQ_BAND_INDICES,
    MAX_PRIOR_SLOTS,
    NUM_EFFECT_TYPES,
    PARAM_DIM,
    decode_chain,
    encode_chain,
    normalize_chain_params,
)
from semantifx_inference.ml.taxonomy import (
    ALL_CONCEPTS,
    HELD_OUT_OOD_CONCEPTS,
    TEST_TEMPLATES,
    TRAIN_TEMPLATES,
    VAL_TEMPLATES,
    build_hard_negative_chain,
    sample_compound_concept,
    sample_single_concept,
    socialfx_row_to_chain,
)
from semantifx_inference.ml.train_fx_prior import compute_prior_loss
from semantifx_inference.recipes import REFERENCE_RECIPES
from semantifx_inference.server.app import create_app
from semantifx_inference.server.protocol_v2 import decode_audio_payload, encode_wav_b64
from semantifx_inference.server.qwen_planner import (
    apply_qwen_plan_to_chain,
    extract_json_object,
    validate_qwen_plan,
)


class _DummyBlock(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.dense = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense(self.query(x) + self.key(x) + self.value(x))


class _DummyOutput:
    def __init__(self, pooler_output: torch.Tensor) -> None:
        self.pooler_output = pooler_output


class _DummyAudioModel(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(64, dim)
        self.block = _DummyBlock(dim)

    def forward(self, input_features: torch.Tensor) -> _DummyOutput:
        h = input_features.mean(dim=(1, 2))
        return _DummyOutput(self.block(self.proj(h)))


class _DummyProj(nn.Module):
    def __init__(self, in_dim: int = 32, out_dim: int = 512) -> None:
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(torch.relu(self.linear1(x)))


class _DummyClap(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.audio_model = _DummyAudioModel(32)
        self.audio_projection = _DummyProj(32, 512)
        self.text_model = nn.Linear(16, 32)
        self.text_projection = _DummyProj(32, 512)


class TestParamCodecAndTaxonomy(unittest.TestCase):
    def test_param_dim_is_54(self) -> None:
        self.assertEqual(PARAM_DIM, 54)
        self.assertEqual(len(CLAP_OPT_MASK), 54)
        self.assertEqual(NUM_EFFECT_TYPES, 7)

    def test_reference_recipes_roundtrip_and_eq_unity_mask(self) -> None:
        for name, chain in REFERENCE_RECIPES.items():
            enc = encode_chain(chain)
            effs = [item["effect_type"] for item in chain]
            decoded = decode_chain(effs, enc["param_vec"])
            validate_chain(decoded)
            self.assertEqual([d["effect_type"] for d in decoded], effs, msg=name)
            for orig, dec in zip(chain, decoded):
                for k, v in orig["parameters"].items():
                    self.assertAlmostEqual(dec["parameters"][k], v, delta=max(0.05, abs(v) * 0.01))

        eq_only = REFERENCE_RECIPES["cathedral"]
        enc = encode_chain(eq_only)
        g_idx, f_idx, q_idx = EQ_BAND_INDICES[2]
        self.assertEqual(float(enc["loss_mask"][g_idx]), 1.0)
        self.assertEqual(float(enc["loss_mask"][f_idx]), 0.0)
        self.assertEqual(float(enc["loss_mask"][q_idx]), 0.0)

    def test_taxonomy_splits_and_socialfx_converters(self) -> None:
        self.assertGreaterEqual(len(ALL_CONCEPTS), 60)
        self.assertEqual(len(HELD_OUT_OOD_CONCEPTS), 6)
        self.assertTrue(set(ALL_CONCEPTS.keys()).isdisjoint(set(HELD_OUT_OOD_CONCEPTS.keys())))
        self.assertTrue(set(TRAIN_TEMPLATES).isdisjoint(set(TEST_TEMPLATES)))
        self.assertTrue(set(VAL_TEMPLATES).isdisjoint(set(TEST_TEMPLATES)))

        for name, ch in ALL_CONCEPTS.items():
            validate_chain(ch)
        for name, spec in HELD_OUT_OOD_CONCEPTS.items():
            validate_chain(spec["chain"])

        rng = random.Random(123)
        for sp in ("train", "val", "test"):
            _c, _p, ch1 = sample_single_concept(sp, rng)
            validate_chain(ch1)
            _c2, _p2, ch2 = sample_compound_concept(sp, rng)
            validate_chain(ch2)
            neg = build_hard_negative_chain(ch2, rng)
            validate_chain(neg)

        eq_chain = socialfx_row_to_chain({"effect_type": "eq", "param_values": [1.0] * 10 + [-1.0] * 30})
        validate_chain(eq_chain)
        rev_chain = socialfx_row_to_chain({"effect_type": "reverb", "param_values": [0.03, 0.85, 0.005, 4500.0, 12.0]})
        validate_chain(rev_chain)
        cmp_chain = socialfx_row_to_chain({"effect_type": "comp", "param_values": [-55.0, 10.0, 12.0, 0.025, 0.5]})
        validate_chain(cmp_chain)


class TestFXClapAndPrior(unittest.TestCase):
    def test_fx_clap_zero_init_and_frozen_text(self) -> None:
        dummy = _DummyClap()
        model = FXClapModel(clap_model=dummy, lora_r=8, lora_alpha=16.0, lora_dropout=0.0)
        for p in model.clap.text_model.parameters():
            self.assertFalse(p.requires_grad)
        for p in model.clap.text_projection.parameters():
            self.assertFalse(p.requires_grad)
        self.assertGreater(model.num_audio_lora, 0)
        self.assertEqual(model.num_proj_lora, 2)

        wet_mel = torch.randn(2, 1, 100, 64)
        dry_mel = torch.randn(2, 1, 100, 64)
        with torch.no_grad():
            z_van = model.encode_mel_vanilla(wet_mel)
            z_fx, z_wet = model.encode_mel_delta(wet_mel, dry_mels=dry_mel)
        self.assertLess((z_van - z_wet).abs().max().item(), 1e-5)
        self.assertLess((z_van - z_fx).abs().max().item(), 1e-5)

        with tempfile.TemporaryDirectory() as td:
            model.save_adapter(td)
            model.load_adapter(td)

    def test_fx_prior_architecture_masking_and_speed(self) -> None:
        model = FXPriorNet(text_dim=512, audio_dim=512, stats_dim=10, d_model=384, ff_dim=640, num_modes=4)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertGreater(n_params, 2_800_000)
        self.assertLess(n_params, 5_000_000)

        bsz = 4
        txt = torch.randn(bsz, 512)
        dry = torch.randn(bsz, 512)
        stats = torch.randn(bsz, 10)
        enc = encode_chain(REFERENCE_RECIPES["telephone"])
        seq_t = enc["seq_tokens"].unsqueeze(0).expand(bsz, -1)
        mh = enc["effect_multihot"].unsqueeze(0).expand(bsz, -1)
        pvec = enc["param_vec"].unsqueeze(0).expand(bsz, -1)
        lmask = enc["loss_mask"].unsqueeze(0).expand(bsz, -1)

        out = model(txt, dry, stats, seq_t, mh)
        self.assertEqual(tuple(out["seq_logits"].shape), (bsz, MAX_PRIOR_SLOTS + 1, NUM_EFFECT_TYPES + 1))
        self.assertEqual(tuple(out["pi_logits"].shape), (bsz, 4))
        self.assertEqual(tuple(out["mu"].shape), (bsz, 4, PARAM_DIM))
        loss, metrics = compute_prior_loss(out, seq_t, pvec, lmask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        model.eval()
        t0 = time.perf_counter()
        pred = model.predict_instant(txt[:1], dry[:1], stats[:1])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        validate_chain(pred["chain"])
        self.assertLess(elapsed_ms, 150.0)

        cands = model.sample_candidates(txt[:1], dry[:1], stats[:1], k=8)
        self.assertEqual(len(cands), 8)
        for ch in cands:
            validate_chain(ch)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "prior.pt"
            model.save_checkpoint(ckpt)
            reloaded = FXPriorNet.load_checkpoint(ckpt)
            pred2 = reloaded.predict_instant(txt[:1], dry[:1], stats[:1])
            self.assertEqual(pred["effect_types"], pred2["effect_types"])


class TestEngineAndServerHelpers(unittest.TestCase):
    def test_refine_heuristics_and_engineer_note(self) -> None:
        base = REFERENCE_RECIPES["dreamy_shoegaze"]
        refined, applied = apply_refine_heuristics(base, "warmer, less reverb, slightly cleaner")
        validate_chain(refined)
        self.assertGreaterEqual(len(applied), 2)
        orig_rev = [s for s in base if s["effect_type"] == "reverb"][0]["parameters"]["mix"]
        new_rev = [s for s in refined if s["effect_type"] == "reverb"][0]["parameters"]["mix"]
        self.assertLess(new_rev, orig_rev)

        note = build_engineer_note(refined, mode="refine", previous_chain=base, ab_makeup_db=1.2)
        self.assertIn("Reverb", note)
        self.assertIn("+1.2 dB", note)

    def test_loudest_window_and_ab_makeup(self) -> None:
        sr = CLAP_SAMPLE_RATE
        audio = torch.zeros(2, sr * 8)
        t = torch.linspace(0, 2.0, sr * 2)
        audio[:, sr * 5 : sr * 7] = 0.4 * torch.sin(2.0 * math.pi * 440.0 * t).unsqueeze(0)
        win = extract_loudest_window(audio, sr=sr, window_s=4.5)
        self.assertEqual(win.shape[-1], int(round(4.5 * sr)))
        self.assertGreater(float(win.square().mean()), 0.01)

        half_audio = audio * 0.5
        db = compute_ab_makeup_db(audio, half_audio)
        self.assertAlmostEqual(db, 6.02, delta=0.2)
        self.assertEqual(compute_ab_makeup_db(torch.zeros(2, 4096), torch.zeros(2, 4096)), 0.0)

        pen, issues = acoustic_sanity_penalty(win, win, sr=sr)
        self.assertEqual(pen, 0.0)
        self.assertEqual(issues, [])

    def test_qwen_json_validation_and_audio_codec(self) -> None:
        raw = 'Sure! {"effects": ["saturation", "filter", "filter", "filter", "reverb"], "recipe_hint": "shortwave_radio", "intensity": 0.9, "modifiers": {"brightness": "dark", "reverb_size": "medium"}, "intent": "Gritty radio in a dark hallway"}'
        parsed = extract_json_object(raw)
        self.assertIsNotNone(parsed)
        plan = validate_qwen_plan(parsed)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["effects"].count("filter"), 2)
        chain = apply_qwen_plan_to_chain(plan, REFERENCE_RECIPES["telephone"])
        validate_chain(chain)
        self.assertIsNone(extract_json_object("not json at all"))

        wav = torch.randn(2, 4800) * 0.1
        b64 = encode_wav_b64(wav, CLAP_SAMPLE_RATE)
        decoded, sr = decode_audio_payload(b64, audio_format="wav")
        self.assertEqual(sr, CLAP_SAMPLE_RATE)
        self.assertEqual(tuple(decoded.shape), (2, 4800))

    def test_fastapi_http_and_websocket_transport(self) -> None:
        class _StubEngine:
            async def analyze_async(
                self,
                audio,
                prompt,
                sr=CLAP_SAMPLE_RATE,
                mode="shape",
                current_chain=None,
                capture_id=None,
                optimize=True,
                steps=80,
                event_cb=None,
            ):
                ch = REFERENCE_RECIPES["telephone"]
                if event_cb is not None:
                    await event_cb(
                        {
                            "type": "preview",
                            "chain": ch,
                            "ab_makeup_db": 0.5,
                            "engineer_note": "Preview note",
                            "source": "prior_instant",
                            "latency_ms": 12.0,
                        }
                    )
                    await event_cb({"type": "progress", "step": 10, "total_steps": 20, "fraction": 0.5, "score": 0.42})
                return {
                    "chain": ch,
                    "ab_makeup_db": 0.5,
                    "engineer_note": "Final note",
                    "qwen_intent": "Vintage narrowband phone",
                    "analyzed_window_start_s": 0.25,
                    "analyzed_window_end_s": 4.75,
                    "source": "server_qwen_k8",
                    "accepted_optimization": True,
                    "scores": {"fx_clap_cos": 0.55, "vanilla_clap_cos": 0.32, "ensemble_score": 0.45},
                    "preview_latency_ms": 12.0,
                    "latency_ms": 120.0,
                    "qwen_used": True,
                    "qwen_latency_ms": 85.0,
                }

        app = create_app(runtime_mode="server", engine_override=_StubEngine())
        wav = torch.randn(2, 4800) * 0.1
        b64 = encode_wav_b64(wav, CLAP_SAMPLE_RATE)
        payload = {
            "request_id": "req-42",
            "capture_id": "cap-7",
            "base_revision": 3,
            "mode": "shape",
            "prompt": "vintage telephone",
            "audio_b64": b64,
            "audio_format": "wav",
            "sample_rate": CLAP_SAMPLE_RATE,
            "channels": 2,
        }
        with TestClient(app) as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertTrue(h.json()["warm"])
            self.assertTrue(h.json()["ready"])

            resp = client.post("/v2/analyze", json=payload)
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["request_id"], "req-42")
            self.assertEqual(body["capture_id"], "cap-7")
            self.assertEqual(body["base_revision"], 3)
            self.assertEqual(body["qwen_intent"], "Vintage narrowband phone")
            self.assertAlmostEqual(body["analyzed_window_start_s"], 0.25)
            self.assertAlmostEqual(body["analyzed_window_end_s"], 4.75)
            validate_chain(body["chain"])

            with client.websocket_connect("/v2/stream") as ws:
                ws.send_text(json.dumps(payload))
                frames = [json.loads(ws.receive_text()) for _ in range(3)]
                self.assertEqual([f["type"] for f in frames], ["preview", "progress", "final"])
                for f in frames:
                    self.assertEqual(f["request_id"], "req-42")
                    self.assertEqual(f["base_revision"], 3)
                self.assertEqual(frames[2]["qwen_intent"], "Vintage narrowband phone")
                self.assertAlmostEqual(frames[2]["analyzed_window_end_s"], 4.75)

                ws.send_text(json.dumps({"request_id": "bad-99", "mode": "invalid"}))
                err = json.loads(ws.receive_text())
                self.assertEqual(err["type"], "error")
                self.assertEqual(err["request_id"], "bad-99")

    def test_bypassed_optimizer_id_preservation_and_ws_cancel(self) -> None:
        raw_chain = [
            {
                "instance_id": "filter-1",
                "effect_type": "filter",
                "bypassed": True,
                "parameters": default_parameters("filter"),
            },
            {
                "instance_id": "eq-2",
                "effect_type": "eq",
                "bypassed": False,
                "parameters": default_parameters("eq"),
            },
        ]
        norm = normalize_chain_params(raw_chain)
        self.assertEqual([s["instance_id"] for s in norm], ["filter-1", "eq-2"])
        self.assertTrue(norm[0]["bypassed"])
        self.assertFalse(norm[1]["bypassed"])

        refined, _ = apply_refine_heuristics(norm, "warmer and more reverb")
        self.assertEqual([s["instance_id"] for s in refined], ["filter-1", "eq-2"])
        self.assertFalse(prompt_requests_structure_change("warmer and less mud"))
        self.assertTrue(prompt_requests_structure_change("add reverb and remove delay"))

        refined_add, _ = apply_refine_heuristics(norm, "add reverb")
        self.assertEqual([s["effect_type"] for s in refined_add], ["filter", "eq", "reverb"])
        self.assertEqual(refined_add[1]["instance_id"], "eq-2")

        dummy_clap = FXClapModel(clap_model=_DummyClap(), lora_r=4, lora_alpha=8.0, lora_dropout=0.0)
        dry = torch.randn(1, 2, 4800) * 0.1
        txt = torch.randn(1, 512)
        opt_out = optimize_chains_batched(dummy_clap, dry, txt, [norm], sr=CLAP_SAMPLE_RATE, steps=2)
        self.assertEqual(len(opt_out), 1)
        self.assertEqual([s["instance_id"] for s in opt_out[0]], ["filter-1", "eq-2"])
        self.assertTrue(opt_out[0][0]["bypassed"])
        self.assertFalse(opt_out[0][1]["bypassed"])

        class _SlowEngine:
            async def analyze_async(
                self,
                audio,
                prompt,
                sr=CLAP_SAMPLE_RATE,
                mode="shape",
                current_chain=None,
                capture_id=None,
                optimize=True,
                steps=80,
                event_cb=None,
                cancel_check=None,
            ):
                if event_cb is not None:
                    await event_cb({"type": "stage", "stage": "qwen_planning"})
                await asyncio.sleep(5.0)
                return {
                    "chain": [],
                    "ab_makeup_db": 0.0,
                    "engineer_note": "",
                    "source": "slow",
                    "accepted_optimization": False,
                    "scores": {},
                    "preview_latency_ms": 0.0,
                    "latency_ms": 0.0,
                }

        app = create_app(runtime_mode="server", engine_override=_SlowEngine())
        wav = torch.randn(2, 4800) * 0.1
        b64 = encode_wav_b64(wav, CLAP_SAMPLE_RATE)
        with TestClient(app) as client:
            with client.websocket_connect("/v2/stream") as ws:
                ws.send_text(
                    json.dumps(
                        {
                            "request_id": "req-cancel-1",
                            "capture_id": "cap-1",
                            "base_revision": 1,
                            "mode": "shape",
                            "prompt": "warm",
                            "audio_b64": b64,
                            "audio_format": "wav",
                            "sample_rate": CLAP_SAMPLE_RATE,
                            "channels": 2,
                        }
                    )
                )
                stage_frame = json.loads(ws.receive_text())
                self.assertEqual(stage_frame["type"], "stage")
                self.assertEqual(stage_frame["stage"], "qwen_planning")
                ws.send_text(json.dumps({"type": "cancel", "request_id": "req-cancel-1"}))
                ack = json.loads(ws.receive_text())
                self.assertEqual(ack["type"], "cancelled")
                self.assertEqual(ack["request_id"], "req-cancel-1")


class TestLocalCheckpointsIntegration(unittest.TestCase):
    def test_local_engine_when_checkpoints_present(self) -> None:
        clap_dir, prior_path = resolve_checkpoint_paths()
        if not (clap_dir / "fx_clap_adapter.pt").exists() or not prior_path.exists():
            self.skipTest("Local checkpoints not yet synced")
        eng = LocalEngine(fx_clap_dir=clap_dir, fx_prior_path=prior_path, local_files_only=True)
        t = torch.linspace(0.0, 2.0, CLAP_SAMPLE_RATE * 2)
        dry = (0.25 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.1 * torch.sin(2.0 * math.pi * 660.0 * t)).unsqueeze(0).repeat(2, 1)
        eng.get_dry_features(dry, sr=CLAP_SAMPLE_RATE, capture_id="unit_test_cap")
        res_prior = eng.analyze(
            audio=dry,
            prompt="vintage telephone voice",
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="unit_test_cap",
            optimize=False,
        )
        validate_chain(res_prior["chain"])
        self.assertLess(res_prior["preview_latency_ms"], 150.0)
        res_refine = eng.analyze(
            audio=dry,
            prompt="warmer, less reverb",
            sr=CLAP_SAMPLE_RATE,
            mode="refine",
            current_chain=res_prior["chain"],
            capture_id="unit_test_cap",
            optimize=True,
            refine_steps=6,
        )
        validate_chain(res_refine["chain"])
        self.assertTrue(len(res_refine["engineer_note"]) > 5)


if __name__ == "__main__":
    unittest.main()
