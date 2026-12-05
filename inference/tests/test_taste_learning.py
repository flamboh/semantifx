import tempfile
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from semantifx_inference.engine.acceptance import score_candidates_independent
from semantifx_inference.ml.fx_turbo import FXTurboNet, PersonalTasteAdapter
from semantifx_inference.ml.param_codec import (
    EFFECT_ORDER,
    INSTANCE_CLAP_OPT_MASK,
    INSTANCE_PARAM_DIM,
    NUM_EFFECT_TYPES,
    PARAM_DIM,
    PARAM_INDEX,
)
from semantifx_inference.ml.taste_store import (
    FeedbackContextCache,
    TastePreferences,
    TasteStore,
    compute_chain_edit_delta_l2,
)
from semantifx_inference.ml.train_taste_dpo import prepare_taste_examples, train_taste_adapter
from semantifx_inference.server.app import create_app
from semantifx_inference.server.protocol_v2 import encode_wav_b64


def _sample_chain(drive_db: float = 10.0, tone_hz: float = 12000.0, rev_mix: float = 0.35, rev_decay: float = 1.8):
    return [
        {
            "instance_id": "saturation-1",
            "effect_type": "saturation",
            "bypassed": False,
            "parameters": {
                "drive_db": drive_db,
                "topology": 0.35,
                "asymmetry": 0.0,
                "tone_hz": tone_hz,
                "grit": 0.1,
                "hiss": 0.0,
                "mix": 0.75,
            },
        },
        {
            "instance_id": "reverb-1",
            "effect_type": "reverb",
            "bypassed": False,
            "parameters": {
                "predelay_ms": 18.0,
                "size": 0.55,
                "decay_s": rev_decay,
                "damping": 0.4,
                "width": 0.85,
                "mix": rev_mix,
            },
        },
    ]


class _FakeClapForRanking:
    def __init__(self, scores_by_call):
        self.device = torch.device("cpu")
        self._scores = list(scores_by_call)

    def frontend(self, wav):
        return torch.zeros((wav.shape[0], 1, 8, 8), dtype=torch.float32)

    def encode_mel_both(self, mels, dry_emb=None):
        _ = dry_emb
        n = mels.shape[0]
        z_fx = torch.zeros((n, 4), dtype=torch.float32)
        z_wet = torch.zeros((n, 4), dtype=torch.float32)
        z_van = torch.zeros((n, 4), dtype=torch.float32)
        for i in range(n):
            fx_s, van_s = self._scores[i]
            z_fx[i, 0] = float(fx_s)
            z_wet[i, 0] = float(fx_s)
            z_van[i, 0] = float(van_s)
        return z_fx, z_wet, z_van


class _DummyEngineForApp:
    def __init__(self, turbo: FXTurboNet):
        self.turbo = turbo
        self.fx_clap = None

    def analyze(
        self,
        audio,
        prompt,
        sr=48000,
        mode="shape",
        current_chain=None,
        capture_id=None,
        optimize=True,
        refine_steps=8,
        event_cb=None,
        cancel_check=None,
        include_taste_context=False,
    ):
        _ = (audio, sr, current_chain, capture_id, optimize, refine_steps, event_cb, cancel_check)
        chain = _sample_chain()
        res = {
            "chain": chain,
            "ab_makeup_db": 0.0,
            "engineer_note": "Saturation and reverb",
            "qwen_intent": "",
            "analyzed_window_start_s": 0.0,
            "analyzed_window_end_s": 1.0,
            "source": "turbo_k4_0",
            "accepted_optimization": True,
            "scores": {"ensemble_score": 0.32},
            "preview_latency_ms": 10.0,
            "latency_ms": 20.0,
        }
        if include_taste_context:
            res["taste_context"] = {
                "prompt": prompt,
                "mode": mode,
                "source": "turbo_k4_0",
                "candidate_index": 0,
                "adapter_id": "",
                "base_turbo_fingerprint": self.turbo.base_fingerprint(),
                "fx_clap_fingerprint": "testclap",
                "dry_stats": [0.1] * self.turbo.stats_dim,
                "dry_fx_emb": [0.05] * self.turbo.audio_dim,
                "dry_van_emb": [0.05] * self.turbo.audio_dim,
                "text_emb": [0.05] * self.turbo.text_dim,
                "seed_chain": chain,
                "suggested_chain": chain,
            }
        return res


class TasteStoreTests(unittest.TestCase):
    def test_store_append_stats_clear_and_rejects_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "taste_log.jsonl"
            adp_p = Path(td) / "adapter.pt"
            adp_p.write_bytes(b"dummy")
            store = TasteStore(log_path=log_p, adapter_path=adp_p, max_records=16, train_trigger_min=2)

            with self.assertRaises(ValueError):
                store.append(
                    {
                        "signal_type": "settled_edit",
                        "audio_b64": "AAAA",
                        "suggested_chain": _sample_chain(),
                        "settled_chain": _sample_chain(drive_db=18.0),
                    }
                )

            rec1 = store.append(
                {
                    "signal_type": "settled_edit",
                    "prompt": "warm tape guitar",
                    "suggested_chain": _sample_chain(drive_db=10.0),
                    "settled_chain": _sample_chain(drive_db=20.0),
                    "dwell_s": 24.0,
                }
            )
            self.assertGreater(rec1["edit_delta_l2"], 0.05)

            store.append(
                {
                    "signal_type": "accepted_as_is",
                    "prompt": "clean room",
                    "suggested_chain": _sample_chain(),
                    "settled_chain": _sample_chain(),
                    "dwell_s": 22.0,
                }
            )
            store.append(
                {
                    "signal_type": "rejected_preview",
                    "prompt": "too harsh",
                    "suggested_chain": _sample_chain(),
                    "settled_chain": [],
                    "dwell_s": 3.0,
                }
            )

            st = store.stats()
            self.assertEqual(st["total_records"], 3)
            self.assertEqual(st["settled_edits"], 1)
            self.assertEqual(st["accepted_as_is"], 1)
            self.assertEqual(st["rejected_previews"], 1)
            self.assertFalse(st["ready_to_train"])

            with log_p.open("a", encoding="utf-8") as fh:
                fh.write("{corrupt json line\n")
            self.assertEqual(len(store.read_all()), 3)

            store.clear(reset_adapter=True)
            self.assertFalse(log_p.exists())
            self.assertFalse(adp_p.exists())
            self.assertEqual(store.stats()["total_records"], 0)

    def test_feedback_cache_token_idempotency_and_invalidation(self) -> None:
        cache = FeedbackContextCache(capacity=8, ttl_s=60.0)
        tok = cache.issue({"prompt": "warm", "window": [1.0, 2.0], "dry_stats": [0.1] * 10})
        ctx, reason = cache.consume(tok, "settled_edit")
        self.assertEqual(reason, "ok")
        self.assertIsNotNone(ctx)
        self.assertNotIn("window", ctx)

        ctx2, reason2 = cache.consume(tok, "settled_edit")
        self.assertIsNone(ctx2)
        self.assertEqual(reason2, "duplicate")

        tok2 = cache.issue({"prompt": "bright"})
        cache.invalidate_all()
        ctx3, reason3 = cache.consume(tok2, "settled_edit")
        self.assertIsNone(ctx3)
        self.assertEqual(reason3, "token_expired")

    def test_preferences_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prefs_p = Path(td) / "preferences.json"
            p1 = TastePreferences(path=prefs_p)
            self.assertTrue(p1.is_logging_enabled())
            p1.set_logging_enabled(False)
            p2 = TastePreferences(path=prefs_p)
            self.assertFalse(p2.is_logging_enabled())
            p2.set_logging_enabled(True)
            self.assertTrue(p1.is_logging_enabled())

    def test_chain_edit_delta_schema_agnostic(self) -> None:
        c1 = _sample_chain(drive_db=10.0)
        c2 = _sample_chain(drive_db=22.0)
        self.assertAlmostEqual(compute_chain_edit_delta_l2(c1, c1), 0.0, places=6)
        self.assertGreater(compute_chain_edit_delta_l2(c1, c2), 0.1)


class PersonalTasteAdapterAndTrainingTests(unittest.TestCase):
    def _make_small_turbo(self) -> FXTurboNet:
        torch.manual_seed(7)
        model = FXTurboNet(
            text_dim=32,
            audio_dim=32,
            stats_dim=10,
            d_model=64,
            ff_dim=64,
            num_blocks=2,
            num_candidates=4,
        )
        model.eval()
        return model

    def test_zero_init_adapter_exact_identity_including_endpoints(self) -> None:
        turbo = self._make_small_turbo()
        z_t = torch.randn(2, 32)
        z_fx = torch.randn(2, 32)
        z_van = torch.randn(2, 32)
        stats = torch.randn(2, 10)
        mh = torch.zeros(2, NUM_EFFECT_TYPES)
        mh[:, 0] = 1.0
        mh[:, 2] = 1.0
        u0 = torch.full((2, INSTANCE_PARAM_DIM), 0.5)
        u0[0, 0] = 0.0
        u0[0, 2] = 1.0
        u0[1, PARAM_INDEX[("saturation", "hiss")]] = 0.0
        u0[1, PARAM_INDEX[("saturation", "mix")]] = 1.0
        u0[1, PARAM_DIM + PARAM_INDEX[("saturation", "hiss")]] = 0.0

        with torch.no_grad():
            base_out = turbo(z_t, z_fx, z_van, stats, mh, u0)

        adapter = PersonalTasteAdapter(d_model=64, param_dim=turbo.param_dim, rank=16)
        turbo.set_taste_adapter(adapter, strength=1.0)
        with torch.no_grad():
            adapted_out = turbo(z_t, z_fx, z_van, stats, mh, u0)

        self.assertTrue(torch.equal(base_out["u_candidates"], adapted_out["u_candidates"]))
        self.assertTrue(torch.equal(base_out["u_logits"], adapted_out["u_logits"]))

        for idx, is_opt in enumerate(INSTANCE_CLAP_OPT_MASK):
            if not is_opt:
                self.assertTrue(torch.equal(adapted_out["u_candidates"][:, :, idx], u0[:, idx].unsqueeze(1).expand(-1, 4)))

    def test_adapter_save_load_weights_only_and_fingerprint_mismatch(self) -> None:
        turbo = self._make_small_turbo()
        adapter = PersonalTasteAdapter(d_model=64, param_dim=turbo.param_dim, rank=16)
        with torch.no_grad():
            adapter.param_bias.fill_(0.25)
        turbo.set_taste_adapter(adapter, strength=1.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "personal_taste_adapter.pt"
            turbo.save_taste_adapter(p, meta={"edits_trained": 12})
            self.assertLess(p.stat().st_size, 1024 * 1024)

            turbo.clear_taste_adapter()
            self.assertFalse(turbo.has_active_taste_adapter())
            loaded_ok = turbo.load_taste_adapter(p, strength=1.0, verify_fingerprint=True)
            self.assertTrue(loaded_ok)
            self.assertTrue(turbo.has_active_taste_adapter())
            self.assertEqual(turbo.taste_adapter_meta.get("edits_trained"), 12)

            other_turbo = FXTurboNet(
                text_dim=32,
                audio_dim=32,
                stats_dim=10,
                d_model=64,
                ff_dim=64,
                num_blocks=2,
                num_candidates=4,
            )
            other_turbo.eval()
            mismatch_ok = other_turbo.load_taste_adapter(p, strength=1.0, verify_fingerprint=True)
            self.assertFalse(mismatch_ok)
            self.assertTrue(other_turbo.taste_adapter_needs_retrain)
            self.assertFalse(other_turbo.has_active_taste_adapter())

            payload = torch.load(p, map_location="cpu", weights_only=True)
            payload["param_keys"] = list(reversed(payload["param_keys"]))
            p_reordered = Path(td) / "reordered.pt"
            torch.save(payload, p_reordered)
            self.assertFalse(turbo.load_taste_adapter(p_reordered, verify_fingerprint=False))

    def test_prepare_examples_filters_non_representable_and_handles_long_chains(self) -> None:
        turbo = self._make_small_turbo()
        base_rec = {
            "dry_stats": [0.1] * 10,
            "dry_fx_emb": [0.05] * 32,
            "dry_van_emb": [0.05] * 32,
            "text_emb": [0.05] * 32,
            "prompt": "test",
            "mode": "shape",
            "source": "turbo_k4_0",
            "candidate_index": 0,
        }

        dup_sug = [
            {"instance_id": "eq-1", "effect_type": "eq", "bypassed": False, "parameters": {"low_shelf_gain_db": 2.0}},
            {"instance_id": "eq-2", "effect_type": "eq", "bypassed": False, "parameters": {"low_shelf_gain_db": 0.0}},
        ]
        dup_set = [
            {"instance_id": "eq-1", "effect_type": "eq", "bypassed": False, "parameters": {"low_shelf_gain_db": 2.0}},
            {"instance_id": "eq-2", "effect_type": "eq", "bypassed": False, "parameters": {"low_shelf_gain_db": 6.0}},
        ]
        non_opt_sug = _sample_chain()
        non_opt_set = _sample_chain()
        non_opt_set[1]["parameters"]["predelay_ms"] = 60.0
        order_sug = _sample_chain()
        order_set = list(reversed(order_sug))
        long_chain = [
            {"instance_id": "%s-%d" % (eff, ordinal), "effect_type": eff, "bypassed": False, "parameters": {}}
            for eff in EFFECT_ORDER
            for ordinal in (1, 2)
        ]

        records = [
            {**base_rec, "signal_type": "settled_edit", "seed_chain": dup_sug, "suggested_chain": dup_sug, "settled_chain": dup_set},
            {**base_rec, "signal_type": "settled_edit", "seed_chain": non_opt_sug, "suggested_chain": non_opt_sug, "settled_chain": non_opt_set},
            {**base_rec, "signal_type": "settled_edit", "seed_chain": order_sug, "suggested_chain": order_sug, "settled_chain": order_set},
            {**base_rec, "signal_type": "accepted_as_is", "seed_chain": long_chain, "suggested_chain": long_chain, "settled_chain": long_chain},
            {**base_rec, "signal_type": "rejected_preview", "seed_chain": order_sug, "suggested_chain": order_sug, "settled_chain": []},
            {
                **base_rec,
                "signal_type": "settled_edit",
                "seed_chain": _sample_chain(drive_db=10.0),
                "suggested_chain": _sample_chain(drive_db=10.0),
                "settled_chain": _sample_chain(drive_db=22.0),
            },
        ]
        examples, stats = prepare_taste_examples(records, turbo)
        self.assertEqual(stats["skipped_non_representable"], 2)
        self.assertEqual(stats["used_accepted_as_is"], 1)
        self.assertEqual(stats["used_settled_edit"], 2)
        self.assertEqual(stats["telemetry_rejected_preview"], 1)
        self.assertEqual(len(examples), 3)

    def test_train_taste_dpo_shifts_held_out_toward_persona_without_nan(self) -> None:
        turbo = self._make_small_turbo()
        gen = torch.Generator().manual_seed(123)
        records = []
        held_out = []

        for idx in range(28):
            z_t = torch.randn(32, generator=gen)
            z_fx = torch.randn(32, generator=gen)
            z_van = torch.randn(32, generator=gen)
            stats = torch.randn(10, generator=gen) * 0.2
            seed = _sample_chain(drive_db=10.0, tone_hz=12000.0, rev_mix=0.40, rev_decay=2.0)
            with torch.no_grad():
                cands, _ = turbo.refine_seed_chains(z_t, z_fx, z_van, stats, [seed], top_k_per_seed=1)
            sug = cands[0]
            settled = _sample_chain(
                drive_db=min(36.0, float(sug[0]["parameters"]["drive_db"]) + 8.0),
                tone_hz=max(800.0, float(sug[0]["parameters"]["tone_hz"]) * 0.45),
                rev_mix=max(0.0, float(sug[1]["parameters"]["mix"]) * 0.55),
                rev_decay=max(0.2, float(sug[1]["parameters"]["decay_s"]) * 0.65),
            )
            item = {
                "signal_type": "settled_edit",
                "prompt": "warm tape tone %d" % idx,
                "mode": "shape",
                "source": "turbo_instant",
                "candidate_index": 0,
                "dry_stats": stats.tolist(),
                "dry_fx_emb": z_fx.tolist(),
                "dry_van_emb": z_van.tolist(),
                "text_emb": z_t.tolist(),
                "seed_chain": seed,
                "suggested_chain": sug,
                "settled_chain": settled,
                "dwell_s": 25.0,
            }
            if idx < 22:
                records.append(item)
            else:
                held_out.append((z_t, z_fx, z_van, stats, seed, sug))

        records.append({**records[0], "signal_type": "rejected_preview", "settled_chain": []})
        records.append({**records[1], "signal_type": "accepted_as_is", "settled_chain": records[1]["suggested_chain"]})

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "personal_taste_adapter.pt"
            res = train_taste_adapter(
                turbo=turbo,
                records=records,
                output_path=out_p,
                device="cpu",
                rank=16,
                epochs=50,
                batch_size=8,
                enable_dsp_sanity=True,
                sanity_every=15,
                sanity_batch_size=1,
            )
            self.assertTrue(res["trained"])
            self.assertTrue(out_p.exists())
            self.assertLess(res["artifact_bytes"], 1024 * 1024)
            self.assertEqual(res["edits_trained"], 22)

            drive_deltas = []
            tone_deltas = []
            rev_mix_deltas = []
            for z_t, z_fx, z_van, stats, seed, base_sug in held_out:
                with torch.no_grad():
                    adapted_cands, _ = turbo.refine_seed_chains(z_t, z_fx, z_van, stats, [seed], top_k_per_seed=1)
                adp = adapted_cands[0]
                drive_deltas.append(adp[0]["parameters"]["drive_db"] - base_sug[0]["parameters"]["drive_db"])
                tone_deltas.append(adp[0]["parameters"]["tone_hz"] - base_sug[0]["parameters"]["tone_hz"])
                rev_mix_deltas.append(adp[1]["parameters"]["mix"] - base_sug[1]["parameters"]["mix"])

            self.assertGreater(sum(drive_deltas) / len(drive_deltas), 2.0)
            self.assertLess(sum(tone_deltas) / len(tone_deltas), -500.0)
            self.assertLess(sum(rev_mix_deltas) / len(rev_mix_deltas), -0.05)


class AcceptanceMarginTests(unittest.TestCase):
    def test_negative_taste_margin_selects_clean_adapted_candidate_over_seed(self) -> None:
        dry = torch.zeros((1, 2, 4800), dtype=torch.float32)
        t = torch.arange(4800, dtype=torch.float32) / 48000.0
        dry[0, 0] = 0.2 * torch.sin(2.0 * 3.14159265 * 440.0 * t)
        dry[0, 1] = 0.2 * torch.sin(2.0 * 3.14159265 * 440.0 * t + 0.1)
        text_emb = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

        seed_ch = _sample_chain(drive_db=4.0)
        opt_ch = _sample_chain(drive_db=8.0)

        fake_clap = _FakeClapForRanking([(0.80, 0.80), (0.79, 0.79)])
        scored = score_candidates_independent(
            fx_clap=fake_clap,
            dry_audio=dry,
            text_emb=text_emb,
            candidates=[("prior_instant", seed_ch), ("turbo_k4_0", opt_ch)],
            sr=48000,
            accept_margin=-0.03,
            dry_fx_emb=text_emb,
            fast_dsp=True,
            two_stage_mps=False,
        )
        self.assertEqual(scored["winner"]["source"], "turbo_k4_0")
        self.assertTrue(scored["accepted_optimization"])

        fake_clap_far = _FakeClapForRanking([(0.80, 0.80), (0.74, 0.74)])
        scored_far = score_candidates_independent(
            fx_clap=fake_clap_far,
            dry_audio=dry,
            text_emb=text_emb,
            candidates=[("prior_instant", seed_ch), ("turbo_k4_0", opt_ch)],
            sr=48000,
            accept_margin=-0.03,
            dry_fx_emb=text_emb,
            fast_dsp=True,
            two_stage_mps=False,
        )
        self.assertEqual(scored_far["winner"]["source"], "prior_instant")
        self.assertFalse(scored_far["accepted_optimization"])


class TasteServerApiTests(unittest.TestCase):
    def _make_wav_b64(self) -> str:
        wav = torch.zeros((2, 2400), dtype=torch.float32)
        return encode_wav_b64(wav, sr=48000)

    def test_local_loopback_taste_api_flow(self) -> None:
        torch.manual_seed(11)
        turbo = FXTurboNet(text_dim=32, audio_dim=32, stats_dim=10, d_model=64, ff_dim=64, num_blocks=2, num_candidates=4)
        turbo.eval()
        eng = _DummyEngineForApp(turbo)

        with tempfile.TemporaryDirectory() as td:
            app = create_app(
                runtime_mode="local",
                engine_override=eng,
                bind_host="127.0.0.1",
                taste_log_path=str(Path(td) / "taste_log.jsonl"),
                taste_adapter_path=str(Path(td) / "adapter.pt"),
                taste_prefs_path=str(Path(td) / "prefs.json"),
                auto_train_taste=False,
            )
            client = TestClient(app)

            an_resp = client.post(
                "/v2/analyze",
                json={
                    "request_id": "req-1",
                    "capture_id": "1",
                    "prompt": "warm tape guitar",
                    "audio_b64": self._make_wav_b64(),
                },
            )
            self.assertEqual(an_resp.status_code, 200)
            token = an_resp.json()["feedback_token"]
            self.assertTrue(len(token) >= 16)

            fb_resp = client.post(
                "/v2/taste/feedback",
                json={
                    "feedback_token": token,
                    "request_id": "req-1",
                    "prompt": "warm tape guitar",
                    "mode": "shape",
                    "suggested_chain": _sample_chain(drive_db=10.0),
                    "settled_chain": _sample_chain(drive_db=22.0),
                    "signal_type": "settled_edit",
                    "dwell_s": 25.0,
                },
            )
            self.assertEqual(fb_resp.status_code, 200)
            self.assertTrue(fb_resp.json()["stored"])
            self.assertEqual(fb_resp.json()["stats"]["edits_collected"], 1)

            dup_resp = client.post(
                "/v2/taste/feedback",
                json={
                    "feedback_token": token,
                    "request_id": "req-1",
                    "prompt": "warm tape guitar",
                    "mode": "shape",
                    "suggested_chain": _sample_chain(drive_db=10.0),
                    "settled_chain": _sample_chain(drive_db=22.0),
                    "signal_type": "settled_edit",
                    "dwell_s": 25.0,
                },
            )
            self.assertEqual(dup_resp.status_code, 200)
            self.assertFalse(dup_resp.json()["stored"])
            self.assertEqual(dup_resp.json()["reason"], "duplicate")

            st_resp = client.get("/v2/taste/stats")
            self.assertEqual(st_resp.status_code, 200)
            st_data = st_resp.json()
            self.assertNotIn("adapter_path", st_data)
            self.assertNotIn("log_path", st_data)
            self.assertEqual(st_data["edits_collected"], 1)

            tr_resp = client.post("/v2/taste/train")
            self.assertEqual(tr_resp.status_code, 200)
            self.assertTrue(tr_resp.json()["trained"])
            self.assertTrue(turbo.has_active_taste_adapter())
            self.assertEqual(tr_resp.json()["stats"]["edits_trained"], 1)

            pref_resp = client.put("/v2/taste/preferences", json={"taste_logging_enabled": False})
            self.assertEqual(pref_resp.status_code, 200)
            self.assertFalse(pref_resp.json()["stats"]["logging_enabled"])

            an_resp2 = client.post(
                "/v2/analyze",
                json={
                    "request_id": "req-2",
                    "capture_id": "2",
                    "prompt": "warm tape guitar",
                    "audio_b64": self._make_wav_b64(),
                },
            )
            self.assertEqual(an_resp2.json()["feedback_token"], "")

            del_resp = client.delete("/v2/taste/log")
            self.assertEqual(del_resp.status_code, 200)
            self.assertFalse(turbo.has_active_taste_adapter())
            self.assertEqual(del_resp.json()["stats"]["total_records"], 0)

    def test_server_mode_and_non_loopback_block_taste_endpoints(self) -> None:
        turbo = FXTurboNet(text_dim=32, audio_dim=32, stats_dim=10, d_model=64, ff_dim=64, num_blocks=2, num_candidates=4)
        eng = _DummyEngineForApp(turbo)
        with tempfile.TemporaryDirectory() as td:
            for mode, host in (("server", "0.0.0.0"), ("local", "0.0.0.0")):
                app = create_app(
                    runtime_mode=mode,
                    engine_override=eng,
                    bind_host=host,
                    taste_log_path=str(Path(td) / "taste_log.jsonl"),
                    taste_adapter_path=str(Path(td) / "adapter.pt"),
                    taste_prefs_path=str(Path(td) / "prefs.json"),
                )
                client = TestClient(app)
                self.assertEqual(client.get("/v2/taste/stats").status_code, 403)
                self.assertEqual(client.delete("/v2/taste/log").status_code, 403)
                an = client.post(
                    "/v2/analyze",
                    json={
                        "request_id": "req-x",
                        "capture_id": "1",
                        "prompt": "warm",
                        "audio_b64": self._make_wav_b64(),
                    },
                )
                self.assertEqual(an.status_code, 200)
                self.assertEqual(an.json()["feedback_token"], "")


if __name__ == "__main__":
    unittest.main()
