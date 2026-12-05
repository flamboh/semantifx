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

from semantifx_inference.dsp.chain import (
    RENDERERS,
    DifferentiableChain,
    default_parameters,
    render_chain,
    validate_chain,
)
from semantifx_inference.engine.acceptance import (
    acoustic_sanity_penalty,
    compute_ab_makeup_db,
    explore_objective_weights,
    extract_loudest_window,
    score_candidates_independent,
)
from semantifx_inference.engine.engineer_note import build_engineer_note
from semantifx_inference.engine.local_engine import LocalEngine, resolve_checkpoint_paths
from semantifx_inference.engine.optimizer import optimize_chains_batched
from semantifx_inference.engine.refine_parser import apply_refine_heuristics, prompt_requests_structure_change
from semantifx_inference.ml.clap_frontend import CLAP_SAMPLE_RATE
from semantifx_inference.ml.fx_clap import FXClapModel, LoRALinear, ResidualDeltaFXHead
from semantifx_inference.ml.fx_prior import FXPriorNet
from semantifx_inference.ml.fx_turbo import FXTurboNet
from semantifx_inference.ml.param_codec import (
    CLAP_OPT_MASK,
    EFFECT_ORDER,
    EQ_BAND_INDICES,
    INSTANCE_PARAM_DIM,
    MAX_PRIOR_SLOTS,
    NUM_EFFECT_TYPES,
    PARAM_DIM,
    chain_distance,
    decode_chain,
    encode_chain,
    normalize_chain_params,
)
from semantifx_inference.ml.taxonomy import (
    ALL_CONCEPTS,
    HELD_OUT_CREATIVE_OOD_CONCEPTS,
    HELD_OUT_OOD_CONCEPTS,
    HELD_OUT_STUDIO_OOD_CONCEPTS,
    TEST_TEMPLATES,
    TRAIN_TEMPLATES,
    VAL_TEMPLATES,
    build_hard_negative_chain,
    sample_compound_concept,
    sample_creative_compound_concept,
    sample_creative_single_concept,
    sample_single_concept,
    socialfx_row_to_chain,
)
from semantifx_inference.ml.train_fx_prior import compute_prior_loss
from semantifx_inference.ml.train_fx_turbo import compute_turbo_step_loss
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
    def test_param_dim_is_75_and_11_effects_22_slots(self) -> None:
        self.assertEqual(NUM_EFFECT_TYPES, 11)
        self.assertEqual(PARAM_DIM, 75)
        self.assertEqual(INSTANCE_PARAM_DIM, 150)
        self.assertEqual(MAX_PRIOR_SLOTS, 22)
        self.assertEqual(len(CLAP_OPT_MASK), 75)
        self.assertEqual(len(EFFECT_ORDER), 11)

    def test_reordered_two_resonator_roundtrip_and_chain_distance(self) -> None:
        reordered = [
            {
                "instance_id": "resonator-2",
                "effect_type": "resonator",
                "bypassed": False,
                "parameters": {
                    "root_hz": 440.0,
                    "character": 0.92,
                    "decay": 0.85,
                    "brightness": 0.82,
                    "stereo_spread": 0.72,
                    "mix": 0.74,
                },
            },
            {
                "instance_id": "bitcrusher-1",
                "effect_type": "bitcrusher",
                "bypassed": False,
                "parameters": {
                    "bit_depth": 5.0,
                    "downsample": 12.0,
                    "jitter": 0.25,
                    "tone_hz": 7500.0,
                    "mix": 0.80,
                },
            },
            {
                "instance_id": "resonator-1",
                "effect_type": "resonator",
                "bypassed": False,
                "parameters": {
                    "root_hz": 110.0,
                    "character": 0.12,
                    "decay": 0.35,
                    "brightness": 0.30,
                    "stereo_spread": 0.20,
                    "mix": 0.42,
                },
            },
        ]
        enc = encode_chain(reordered)
        self.assertEqual(int(enc["effect_counts"][EFFECT_ORDER.index("resonator")].item()), 2)
        dec = decode_chain(enc["effect_types"], enc["instance_param_vec"], instance_ids=enc["instance_ids"])
        validate_chain(dec)
        self.assertEqual([s["instance_id"] for s in dec], ["resonator-2", "bitcrusher-1", "resonator-1"])
        self.assertAlmostEqual(dec[0]["parameters"]["root_hz"], 440.0, delta=0.5)
        self.assertAlmostEqual(dec[0]["parameters"]["character"], 0.92, delta=0.005)
        self.assertAlmostEqual(dec[2]["parameters"]["root_hz"], 110.0, delta=0.5)
        self.assertAlmostEqual(dec[2]["parameters"]["character"], 0.12, delta=0.005)
        self.assertAlmostEqual(chain_distance(reordered, dec), 0.0, delta=0.005)

        with_bypassed = list(reordered) + [
            {
                "instance_id": "shifter-1",
                "effect_type": "shifter",
                "bypassed": True,
                "parameters": {
                    "shift_hz": 300.0,
                    "stereo_offset": 20.0,
                    "feedback": 0.6,
                    "tone_hz": 8000.0,
                    "mix": 0.9,
                },
            }
        ]
        self.assertAlmostEqual(chain_distance(reordered, with_bypassed), 0.0, delta=1e-6)

        swapped_order = [reordered[2], reordered[1], reordered[0]]
        self.assertGreater(chain_distance(reordered, swapped_order), 0.25)

    def test_reference_recipes_roundtrip_and_eq_unity_mask(self) -> None:
        for name, chain in REFERENCE_RECIPES.items():
            enc = encode_chain(chain)
            effs = [item["effect_type"] for item in chain]
            decoded = decode_chain(effs, enc["instance_param_vec"])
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

    def test_taxonomy_splits_creative_and_socialfx_converters(self) -> None:
        self.assertGreaterEqual(len(ALL_CONCEPTS), 100)
        self.assertEqual(len(HELD_OUT_STUDIO_OOD_CONCEPTS), 6)
        self.assertEqual(len(HELD_OUT_CREATIVE_OOD_CONCEPTS), 6)
        self.assertEqual(len(HELD_OUT_OOD_CONCEPTS), 12)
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
            _c3, _p3, ch3 = sample_creative_single_concept(sp, rng)
            validate_chain(ch3)
            _c4, _p4, ch4 = sample_creative_compound_concept(sp, rng)
            validate_chain(ch4)
            neg = build_hard_negative_chain(ch4, rng)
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

    def test_fx_prior_architecture_explore_and_speed(self) -> None:
        model = FXPriorNet(text_dim=512, audio_dim=512, stats_dim=10, d_model=384, ff_dim=640, num_modes=4)
        n_params = sum(p.numel() for p in model.parameters())
        self.assertGreater(n_params, 3_500_000)
        self.assertLess(n_params, 6_000_000)

        bsz = 4
        txt = torch.randn(bsz, 512)
        dry = torch.randn(bsz, 512)
        stats = torch.randn(bsz, 10)
        enc = encode_chain(ALL_CONCEPTS["dual_resonator_chord"])
        seq_t = enc["seq_tokens"].unsqueeze(0).expand(bsz, -1)
        cnt = enc["effect_counts"].unsqueeze(0).expand(bsz, -1)
        ord_p = enc["order_positions"].unsqueeze(0).expand(bsz, -1)
        pvec = enc["instance_param_vec"].unsqueeze(0).expand(bsz, -1)
        lmask = enc["instance_loss_mask"].unsqueeze(0).expand(bsz, -1)

        out = model(txt, dry, stats, seq_t, cnt, effect_counts=cnt, order_positions=ord_p)
        self.assertEqual(tuple(out["seq_logits"].shape), (bsz, MAX_PRIOR_SLOTS + 1, NUM_EFFECT_TYPES + 1))
        self.assertEqual(tuple(out["pi_logits"].shape), (bsz, 4))
        self.assertEqual(tuple(out["mu"].shape), (bsz, 4, INSTANCE_PARAM_DIM))
        loss, metrics = compute_prior_loss(out, seq_t, pvec, lmask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        model.eval()
        t0 = time.perf_counter()
        pred = model.predict_instant(txt[:1], dry[:1], stats[:1], explore=0.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        validate_chain(pred["chain"])
        self.assertLess(elapsed_ms, 150.0)

        for exp_val in (0.0, 0.5, 1.0):
            cands = model.sample_candidates(txt[:1], dry[:1], stats[:1], k=6, explore=exp_val)
            self.assertEqual(len(cands), 6)
            for ch in cands:
                validate_chain(ch)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "prior.pt"
            model.save_checkpoint(ckpt)
            reloaded = FXPriorNet.load_checkpoint(ckpt)
            pred2 = reloaded.predict_instant(txt[:1], dry[:1], stats[:1], explore=0.0)
            self.assertEqual(pred["effect_types"], pred2["effect_types"])


class TestEngineAndServerHelpers(unittest.TestCase):
    def test_explore_weights_and_vary_repulsion(self) -> None:
        fx0, van0, reg0 = explore_objective_weights(0.0)
        fx5, van5, reg5 = explore_objective_weights(0.5)
        fx1, van1, reg1 = explore_objective_weights(1.0)
        self.assertAlmostEqual(fx0, 0.55, places=4)
        self.assertAlmostEqual(van0, 0.45, places=4)
        self.assertAlmostEqual(fx5, 0.375, places=4)
        self.assertAlmostEqual(van5, 0.625, places=4)
        self.assertAlmostEqual(fx1, 0.20, places=4)
        self.assertAlmostEqual(van1, 0.80, places=4)
        self.assertGreater(reg0, reg5)
        self.assertGreater(reg5, reg1)

        torch.manual_seed(42)
        dummy_clap = FXClapModel(clap_model=_DummyClap(), lora_r=4, lora_alpha=8.0, lora_dropout=0.0).eval()
        dry = torch.randn(1, 2, 4800) * 0.15
        txt = torch.randn(1, 512)
        cands = [
            ("cand_phone", REFERENCE_RECIPES["telephone"]),
            ("cand_arcade", ALL_CONCEPTS["arcade_8bit"]),
            ("cand_bell", ALL_CONCEPTS["metallic_bell_resonator"]),
            ("cand_alien", ALL_CONCEPTS["alien_sci_fi_shifter"]),
        ]
        res1 = score_candidates_independent(
            fx_clap=dummy_clap,
            dry_audio=dry,
            text_emb=txt,
            candidates=cands,
            sr=CLAP_SAMPLE_RATE,
            fast_dsp=True,
            two_stage_mps=False,
        )
        first_win = res1["winner"]["chain"]
        res2 = score_candidates_independent(
            fx_clap=dummy_clap,
            dry_audio=dry,
            text_emb=txt,
            candidates=cands,
            sr=CLAP_SAMPLE_RATE,
            avoid_chains=[first_win],
            fast_dsp=True,
            two_stage_mps=False,
        )
        dist = chain_distance(first_win, res2["winner"]["chain"])
        self.assertGreater(dist, 0.15)
        self.assertEqual(res2["winner"]["sanity_penalty"], 0.0)

    def test_refine_heuristics_and_engineer_note_all_11_effects(self) -> None:
        base = ALL_CONCEPTS["crushed_bell_alien"]
        refined, applied = apply_refine_heuristics(base, "more crush, less metallic, shift higher")
        validate_chain(refined)
        self.assertGreaterEqual(len(applied), 2)

        note = build_engineer_note(refined, mode="shape", ab_makeup_db=1.2)
        self.assertIn("Bitcrusher", note)
        self.assertIn("Resonator", note)
        self.assertIn("Shifter", note)
        self.assertIn("+1.2 dB", note)

        trem_note = build_engineer_note(ALL_CONCEPTS["rhythmic_stutter_chop"], mode="shape")
        self.assertIn("Tremolo", trem_note)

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
        raw = 'Sure! {"effects": ["bitcrusher", "resonator", "resonator", "resonator", "shifter"], "recipe_hint": "crushed_bell_alien", "intensity": 0.9, "modifiers": {"brightness": "bright"}, "intent": "Cybernetic bell alien"}'
        parsed = extract_json_object(raw)
        self.assertIsNotNone(parsed)
        plan = validate_qwen_plan(parsed)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["effects"].count("resonator"), 2)
        chain = apply_qwen_plan_to_chain(plan, ALL_CONCEPTS["crushed_bell_alien"])
        validate_chain(chain)
        self.assertIsNone(extract_json_object("not json at all"))

        wav = torch.randn(2, 4800) * 0.1
        b64 = encode_wav_b64(wav, CLAP_SAMPLE_RATE)
        decoded, sr = decode_audio_payload(b64, audio_format="wav")
        self.assertEqual(sr, CLAP_SAMPLE_RATE)
        self.assertEqual(tuple(decoded.shape), (2, 4800))

    def test_fastapi_http_and_websocket_v23_fields(self) -> None:
        seen_calls = []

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
                explore=0.0,
                deep_polish=True,
                polish_steps=6,
                avoid_chains=None,
                event_cb=None,
            ):
                seen_calls.append(
                    {
                        "explore": explore,
                        "deep_polish": deep_polish,
                        "polish_steps": polish_steps,
                        "avoid_len": len(avoid_chains or []),
                    }
                )
                ch = ALL_CONCEPTS["arcade_8bit"]
                if event_cb is not None:
                    await event_cb(
                        {
                            "type": "preview",
                            "chain": ch,
                            "ab_makeup_db": 0.5,
                            "engineer_note": "Preview note",
                            "source": "turbo_instant",
                            "latency_ms": 12.0,
                        }
                    )
                    await event_cb({"type": "progress", "step": 3, "total_steps": 6, "fraction": 0.5, "score": 0.42})
                return {
                    "chain": ch,
                    "ab_makeup_db": 0.5,
                    "engineer_note": "Final note",
                    "qwen_intent": "8-bit arcade crunch",
                    "analyzed_window_start_s": 0.25,
                    "analyzed_window_end_s": 4.75,
                    "source": "local_deep_polish",
                    "accepted_optimization": True,
                    "scores": {"fx_clap_cos": 0.55, "vanilla_clap_cos": 0.32, "ensemble_score": 0.45},
                    "preview_latency_ms": 12.0,
                    "latency_ms": 120.0,
                    "qwen_used": False,
                    "qwen_latency_ms": None,
                }

        app = create_app(runtime_mode="server", engine_override=_StubEngine())
        wav = torch.randn(2, 4800) * 0.1
        b64 = encode_wav_b64(wav, CLAP_SAMPLE_RATE)
        payload = {
            "request_id": "req-42",
            "capture_id": "cap-7",
            "base_revision": 3,
            "mode": "shape",
            "prompt": "8-bit arcade drums",
            "audio_b64": b64,
            "audio_format": "wav",
            "sample_rate": CLAP_SAMPLE_RATE,
            "channels": 2,
            "explore": 0.5,
            "deep_polish": False,
            "avoid_chains": [REFERENCE_RECIPES["telephone"]],
        }
        with TestClient(app) as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertTrue(h.json()["warm"])

            resp = client.post("/v2/analyze", json=payload)
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["request_id"], "req-42")
            validate_chain(body["chain"])
            self.assertAlmostEqual(seen_calls[-1]["explore"], 0.5)
            self.assertFalse(seen_calls[-1]["deep_polish"])
            self.assertEqual(seen_calls[-1]["polish_steps"], 0)
            self.assertEqual(seen_calls[-1]["avoid_len"], 1)

            with client.websocket_connect("/v2/stream") as ws:
                ws_payload = dict(payload)
                ws_payload["explore"] = 1.5
                ws_payload["deep_polish"] = True
                ws.send_text(json.dumps(ws_payload))
                frames = [json.loads(ws.receive_text()) for _ in range(3)]
                self.assertEqual([f["type"] for f in frames], ["preview", "progress", "final"])
                self.assertAlmostEqual(seen_calls[-1]["explore"], 1.0)
                self.assertTrue(seen_calls[-1]["deep_polish"])
                self.assertEqual(seen_calls[-1]["polish_steps"], 6)
                self.assertEqual(seen_calls[-1]["avoid_len"], 1)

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
                "instance_id": "resonator-2",
                "effect_type": "resonator",
                "bypassed": False,
                "parameters": default_parameters("resonator"),
            },
        ]
        norm = normalize_chain_params(raw_chain)
        self.assertEqual([s["instance_id"] for s in norm], ["filter-1", "resonator-2"])
        self.assertTrue(norm[0]["bypassed"])
        self.assertFalse(norm[1]["bypassed"])

        refined, _ = apply_refine_heuristics(norm, "more metallic")
        self.assertEqual([s["instance_id"] for s in refined], ["filter-1", "resonator-2"])
        self.assertFalse(prompt_requests_structure_change("warmer and less mud"))
        self.assertTrue(prompt_requests_structure_change("add shifter and remove resonator"))

        dummy_clap = FXClapModel(clap_model=_DummyClap(), lora_r=4, lora_alpha=8.0, lora_dropout=0.0)
        dry = torch.randn(1, 2, 4800) * 0.1
        txt = torch.randn(1, 512)
        opt_out = optimize_chains_batched(dummy_clap, dry, txt, [norm], sr=CLAP_SAMPLE_RATE, steps=2, explore=0.5)
        self.assertEqual(len(opt_out), 1)
        self.assertEqual([s["instance_id"] for s in opt_out[0]], ["filter-1", "resonator-2"])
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
    def test_local_engine_deep_polish_explore_and_vary_when_checkpoints_present(self) -> None:
        clap_dir, prior_path = resolve_checkpoint_paths()
        if not (clap_dir / "fx_clap_adapter.pt").exists() or not prior_path.exists():
            self.skipTest("Local checkpoints not yet synced")
        eng = LocalEngine(fx_clap_dir=clap_dir, fx_prior_path=prior_path, local_files_only=True)
        t = torch.linspace(0.0, 2.0, CLAP_SAMPLE_RATE * 2)
        dry = (0.25 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.1 * torch.sin(2.0 * math.pi * 660.0 * t)).unsqueeze(0).repeat(2, 1)
        eng.get_dry_features(dry, sr=CLAP_SAMPLE_RATE, capture_id="unit_test_cap")

        res_t1 = eng.analyze(
            audio=dry,
            prompt="8-bit arcade video game bitcrusher",
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="unit_test_cap",
            optimize=False,
        )
        validate_chain(res_t1["chain"])
        self.assertLess(res_t1["preview_latency_ms"], 150.0)

        res_k4 = eng.analyze(
            audio=dry,
            prompt="8-bit arcade video game bitcrusher",
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="unit_test_cap",
            optimize=True,
            deep_polish=False,
        )
        validate_chain(res_k4["chain"])
        self.assertFalse(res_k4["scores"].get("deep_polished", False))

        res_dp = eng.analyze(
            audio=dry,
            prompt="8-bit arcade video game bitcrusher",
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="unit_test_cap",
            optimize=True,
            deep_polish=True,
            polish_steps=4,
        )
        validate_chain(res_dp["chain"])
        self.assertGreaterEqual(res_dp["scores"]["ensemble_score"], res_k4["scores"]["ensemble_score"] - 1e-4)

        res_wild = eng.analyze(
            audio=dry,
            prompt="haunted melting piano",
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="unit_test_cap",
            optimize=True,
            explore=1.0,
            deep_polish=False,
        )
        validate_chain(res_wild["chain"])

        res_vary = eng.analyze(
            audio=dry,
            prompt="8-bit arcade video game bitcrusher",
            sr=CLAP_SAMPLE_RATE,
            mode="shape",
            capture_id="unit_test_cap",
            optimize=True,
            explore=0.5,
            deep_polish=False,
            avoid_chains=[res_k4["chain"]],
        )
        validate_chain(res_vary["chain"])
        self.assertGreater(chain_distance(res_k4["chain"], res_vary["chain"]), 0.05)

    def test_fast_dsp_vs_exact_clap_parity_all_11_effects(self) -> None:
        clap_dir, _prior_path = resolve_checkpoint_paths()
        if not (clap_dir / "fx_clap_adapter.pt").exists():
            self.skipTest("Local FX-CLAP checkpoint not present")
        dev = torch.device("mps") if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else torch.device("cpu")
        fx_clap = FXClapModel.from_pretrained(adapter_dir=clap_dir, device=dev, local_files_only=True, high_precision=False).eval()

        sr = CLAP_SAMPLE_RATE
        torch.manual_seed(7)
        t = torch.linspace(0.0, 2.0, sr * 2)
        env = torch.exp(-2.0 * (t % 0.5))
        sig = env * (
            0.25 * torch.sin(2.0 * math.pi * 220.0 * t)
            + 0.15 * torch.sin(2.0 * math.pi * 660.0 * t)
            + 0.08 * torch.sin(2.0 * math.pi * 1760.0 * t)
        ) + 0.015 * torch.randn_like(t)
        dry = torch.stack([sig, torch.roll(sig, 9)], dim=0).unsqueeze(0).to(dev)

        configs = {
            "filter": {"hpf_freq_hz": 220.0, "hpf_q": 1.4, "lpf_freq_hz": 3600.0, "lpf_q": 1.3},
            "eq": {"low_shelf_gain_db": 4.0, "band1_gain_db": -4.5, "band2_gain_db": 5.0, "high_shelf_gain_db": -3.5},
            "saturation": {"drive_db": 12.0, "topology": 0.35, "asymmetry": 0.08, "tone_hz": 8000.0, "grit": 0.0, "hiss": 0.0, "mix": 0.7},
            "compressor": {"threshold_db": -14.0, "ratio": 5.0, "attack_ms": 10.0, "release_ms": 80.0, "knee_db": 6.0, "makeup_db": 3.0, "mix": 0.9},
            "modulation": {"base_delay_ms": 8.0, "rate_hz": 1.5, "depth_cents": 18.0, "drift": 0.35, "stereo_phase": 0.5, "mix": 0.6},
            "delay": {"time_ms": 220.0, "feedback": 0.45, "ping_pong": 0.6, "damping_hz": 4200.0, "highpass_hz": 200.0, "mix": 0.45},
            "reverb": {"predelay_ms": 18.0, "size": 0.65, "decay_s": 2.0, "damping": 0.4, "width": 0.85, "mix": 0.4},
            "bitcrusher": {"bit_depth": 6.0, "downsample": 8.0, "jitter": 0.2, "tone_hz": 8500.0, "mix": 0.8},
            "tremolo": {"rate_hz": 6.0, "depth": 0.8, "shape": 0.5, "stereo_phase": 90.0, "symmetry": 0.5},
            "resonator": {"root_hz": 220.0, "character": 0.7, "decay": 0.75, "brightness": 0.65, "stereo_spread": 0.5, "mix": 0.65},
            "shifter": {"shift_hz": 85.0, "stereo_offset": 10.0, "feedback": 0.35, "tone_hz": 9000.0, "mix": 0.65},
        }
        with torch.no_grad():
            for name, cfg in configs.items():
                y_exact = RENDERERS[name](dry, sr, cfg, fast=False)
                y_fast = RENDERERS[name](dry, sr, cfg, fast=True)
                self.assertEqual(y_fast.device.type, dev.type)
                z_ex_v = fx_clap.encode_audio_vanilla(y_exact)
                z_fa_v = fx_clap.encode_audio_vanilla(y_fast)
                van_cos = float(torch.nn.functional.cosine_similarity(z_ex_v, z_fa_v, dim=-1).item())
                self.assertGreater(van_cos, 0.995, msg="%s van_cos=%f" % (name, van_cos))
                z_ex_f = fx_clap.encode_audio_wet(y_exact)
                z_fa_f = fx_clap.encode_audio_wet(y_fast)
                fx_cos = float(torch.nn.functional.cosine_similarity(z_ex_f, z_fa_f, dim=-1).item())
                self.assertGreater(fx_cos, 0.995, msg="%s fx_cos=%f" % (name, fx_cos))

            fused_chain = [
                {"instance_id": "filter-1", "effect_type": "filter", "parameters": configs["filter"]},
                {"instance_id": "eq-1", "effect_type": "eq", "parameters": configs["eq"]},
            ]
            y_seq = RENDERERS["eq"](RENDERERS["filter"](dry, sr, configs["filter"], fast=True), sr, configs["eq"], fast=True)
            y_fused = render_chain(dry, sr, fused_chain, fast=True)
            diff = float((y_seq - y_fused).abs().max().item())
            self.assertLess(diff, 1e-4)

            diff_chain = DifferentiableChain(fused_chain)
            y_diff_fast = diff_chain(dry, sr, fast=True)
            self.assertLess(float((y_diff_fast - y_fused).abs().max().item()), 1e-6)


class TestFastInferenceAndTurbo(unittest.TestCase):
    def test_merged_lora_fast_clones_parity_and_clean_state(self) -> None:
        torch.manual_seed(17)
        dummy = _DummyClap()
        model = FXClapModel(clap_model=dummy, lora_r=4, lora_alpha=8.0, lora_dropout=0.0)
        with torch.no_grad():
            for layer in model._lora_layers:
                layer.lora_b.weight.normal_(0.0, 0.05)
        model.eval()
        model.auto_fast_clones = False
        orig_param_count = sum(p.numel() for p in model.parameters())
        orig_adapter_keys = set(model.adapter_state_dict().keys())

        wet_mel = torch.randn(3, 1, 64, 64)
        dry_mel = torch.randn(3, 1, 64, 64)
        with torch.no_grad():
            z_fx_ref, z_wet_ref = model.encode_mel_delta(wet_mel, dry_mels=dry_mel)
            z_van_ref = model.encode_mel_vanilla(wet_mel)

        model.build_fast_inference_clones(dtype=torch.float32)
        self.assertEqual(sum(p.numel() for p in model.parameters()), orig_param_count)
        self.assertEqual(set(model.adapter_state_dict().keys()), orig_adapter_keys)

        with torch.no_grad():
            z_fx_fast, z_wet_fast = model.encode_mel_delta(wet_mel, dry_mels=dry_mel)
            z_van_fast = model.encode_mel_vanilla(wet_mel)
            z_dry_ref = model.encode_mel_wet(dry_mel, normalize=True)
            z_fx_b, z_wet_b, z_van_b = model.encode_mel_both(wet_mel, dry_emb=z_dry_ref)

        self.assertLess((z_fx_ref - z_fx_fast).abs().max().item(), 1e-5)
        self.assertLess((z_wet_ref - z_wet_fast).abs().max().item(), 1e-5)
        self.assertLess((z_van_ref - z_van_fast).abs().max().item(), 1e-5)
        self.assertLess((z_fx_ref - z_fx_b).abs().max().item(), 1e-5)
        self.assertLess((z_wet_ref - z_wet_b).abs().max().item(), 1e-5)
        self.assertLess((z_van_ref - z_van_b).abs().max().item(), 1e-5)

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev_mps = torch.device("mps")
            model_mps = model.to(dev_mps).eval()
            model_mps.build_fast_inference_clones(dtype=torch.bfloat16)
            with torch.no_grad():
                z_fx_bf, z_wet_bf = model_mps.encode_mel_delta(wet_mel.to(dev_mps), dry_mels=dry_mel.to(dev_mps))
            cos_bf = float(torch.nn.functional.cosine_similarity(z_fx_ref, z_fx_bf.cpu(), dim=-1).min().item())
            self.assertGreater(cos_bf, 0.995)

    def test_vectorized_acceptance_and_two_stage_screening(self) -> None:
        torch.manual_seed(23)
        dummy_clap = FXClapModel(clap_model=_DummyClap(), lora_r=4, lora_alpha=8.0, lora_dropout=0.0).eval()
        dry = torch.randn(1, 2, 8192) * 0.15
        txt = torch.randn(1, 512)
        cands = [
            ("prior_instant", REFERENCE_RECIPES["telephone"]),
            ("cand_eq", REFERENCE_RECIPES["warm_analog"]),
            ("cand_crusher", ALL_CONCEPTS["arcade_8bit"]),
            ("cand_empty", []),
        ]
        with torch.no_grad():
            dry_mel = dummy_clap.frontend(dry)
            dry_fx_emb = dummy_clap.encode_mel_wet(dry_mel, normalize=True)
        res_full = score_candidates_independent(
            fx_clap=dummy_clap,
            dry_audio=dry,
            text_emb=txt,
            candidates=cands,
            sr=CLAP_SAMPLE_RATE,
            dry_fx_emb=dry_fx_emb,
            fast_dsp=True,
            two_stage_mps=False,
        )
        self.assertEqual(len(res_full["candidates"]), 4)
        for idx, (_src, ch) in enumerate(cands):
            single = score_candidates_independent(
                fx_clap=dummy_clap,
                dry_audio=dry,
                text_emb=txt,
                candidates=[(cands[idx][0], ch)],
                sr=CLAP_SAMPLE_RATE,
                dry_fx_emb=dry_fx_emb,
                fast_dsp=True,
                two_stage_mps=False,
            )
            self.assertAlmostEqual(
                res_full["candidates"][idx]["ensemble_score"],
                single["candidates"][0]["ensemble_score"],
                places=4,
            )

        res_two = score_candidates_independent(
            fx_clap=dummy_clap,
            dry_audio=dry,
            text_emb=txt,
            candidates=cands,
            sr=CLAP_SAMPLE_RATE,
            dry_fx_emb=dry_fx_emb,
            fast_dsp=True,
            two_stage_mps=True,
        )
        self.assertEqual(len(res_two["candidates"]), 4)
        self.assertIn("ensemble_score", res_two["winner"])

    def test_fx_turbo_net_forward_backward_masking_and_e2e_step(self) -> None:
        torch.manual_seed(31)
        turbo = FXTurboNet()
        n_params = sum(p.numel() for p in turbo.parameters())
        self.assertGreater(n_params, 5_500_000)
        self.assertLess(n_params, 7_000_000)

        bsz = 2
        z_txt = torch.randn(bsz, 512)
        z_dfx = torch.randn(bsz, 512)
        z_dvan = torch.randn(bsz, 512)
        stats = torch.randn(bsz, 10)
        enc = encode_chain(ALL_CONCEPTS["dual_resonator_chord"])
        cnt = enc["effect_counts"].unsqueeze(0).expand(bsz, -1)
        ord_p = enc["order_positions"].unsqueeze(0).expand(bsz, -1)
        u0 = enc["instance_param_vec"].unsqueeze(0).expand(bsz, -1).clone()

        out = turbo(z_txt, z_dfx, z_dvan, stats, cnt, u0, order_positions=ord_p)
        self.assertEqual(tuple(out["u_candidates"].shape), (bsz, 8, INSTANCE_PARAM_DIM))
        self.assertEqual(tuple(out["pred_scores"].shape), (bsz, 8))
        inactive = out["active_param_mask"] < 0.5
        for m_idx in range(8):
            diff_inactive = (out["u_candidates"][:, m_idx, :][inactive] - u0[inactive]).abs().max().item()
            self.assertLess(diff_inactive, 1e-4)

        dummy_clap = FXClapModel(clap_model=_DummyClap(), lora_r=4, lora_alpha=8.0, lora_dropout=0.0).eval()
        for p in dummy_clap.parameters():
            p.requires_grad_(False)
        dry_wins = [torch.randn(2, 4800) * 0.15 for _ in range(bsz)]
        effs = [list(enc["effect_types"]) for _ in range(bsz)]
        loss, metrics = compute_turbo_step_loss(
            turbo=turbo,
            fx_clap=dummy_clap,
            dry_windows=dry_wins,
            z_text=z_txt,
            z_dry_fx=z_dfx,
            z_dry_van=z_dvan,
            dry_stats=stats,
            effect_lists=effs,
            active_multihot=cnt,
            u_prior=u0,
            order_positions=ord_p,
            fast_dsp=True,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("best_ens", metrics)
        loss.backward()
        grad_norm = sum(p.grad.norm().item() for p in turbo.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

        turbo.eval()
        reordered_seed = [
            {
                "instance_id": "resonator-2",
                "effect_type": "resonator",
                "parameters": {
                    "root_hz": 440.0,
                    "character": 0.9,
                    "decay": 0.8,
                    "brightness": 0.7,
                    "stereo_spread": 0.6,
                    "mix": 0.7,
                },
            },
            {
                "instance_id": "resonator-1",
                "effect_type": "resonator",
                "parameters": {
                    "root_hz": 110.0,
                    "character": 0.2,
                    "decay": 0.4,
                    "brightness": 0.3,
                    "stereo_spread": 0.2,
                    "mix": 0.5,
                },
            },
        ]
        refined, scores = turbo.refine_seed_chains(
            z_txt[0],
            z_dfx[0],
            z_dvan[0],
            stats[0],
            [reordered_seed],
            top_k_per_seed=4,
            explore=0.5,
        )
        self.assertEqual(len(refined), 4)
        self.assertEqual(len(scores), 4)
        for ch in refined:
            validate_chain(ch)
            self.assertEqual([s["instance_id"] for s in ch], ["resonator-2", "resonator-1"])

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "turbo.pt"
            turbo.save_checkpoint(ckpt)
            reloaded = FXTurboNet.load_checkpoint(ckpt)
            out1 = turbo(z_txt[:1], z_dfx[:1], z_dvan[:1], stats[:1], cnt[:1], u0[:1], order_positions=ord_p[:1])
            out2 = reloaded(z_txt[:1], z_dfx[:1], z_dvan[:1], stats[:1], cnt[:1], u0[:1], order_positions=ord_p[:1])
            self.assertLess((out1["u_candidates"] - out2["u_candidates"]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
