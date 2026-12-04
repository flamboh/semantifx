import os
import unittest

import numpy as np
import torch

from semantifx_inference.ml.clap_frontend import (
    CLAP_EMBED_DIM,
    CLAP_MAX_SAMPLES,
    CLAP_N_MELS,
    CLAP_SAMPLE_RATE,
    DEFAULT_CLAP_MODEL_ID,
    DifferentiableClapFrontend,
    DifferentiableClapModel,
    audio_stats_to_vector,
    build_slaney_mel_filterbank,
    extract_audio_stats,
)


def _make_test_clips(sr: int = CLAP_SAMPLE_RATE) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(42)
    t_2s = np.arange(2 * sr, dtype=np.float32) / sr
    t_5s = np.arange(5 * sr, dtype=np.float32) / sr
    t_10s = np.arange(10 * sr, dtype=np.float32) / sr
    t_15s = np.arange(15 * sr, dtype=np.float32) / sr

    clip_2s = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_2s) + 0.1 * rng.randn(2 * sr)).astype(np.float32)
    clip_5s = (
        0.25 * np.sin(2.0 * np.pi * 220.0 * t_5s)
        + 0.15 * np.sin(2.0 * np.pi * 1320.0 * t_5s)
        + 0.08 * rng.randn(5 * sr)
    ).astype(np.float32)
    clip_10s = (0.2 * np.sin(2.0 * np.pi * 880.0 * t_10s) + 0.1 * rng.randn(10 * sr)).astype(np.float32)
    clip_15s = (0.2 * np.sin(2.0 * np.pi * 330.0 * t_15s) + 0.1 * rng.randn(15 * sr)).astype(np.float32)
    clip_silence = np.zeros(5 * sr, dtype=np.float32)
    clip_impulse = np.zeros(5 * sr, dtype=np.float32)
    clip_impulse[1000] = 1.0

    return {
        "2s": clip_2s,
        "5s": clip_5s,
        "10s": clip_10s,
        "15s": clip_15s,
        "silence": clip_silence,
        "impulse": clip_impulse,
    }


class TestClapFrontendMelParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from transformers import ClapFeatureExtractor

        cls.hf_extractor = ClapFeatureExtractor(
            feature_size=CLAP_N_MELS,
            sampling_rate=CLAP_SAMPLE_RATE,
            hop_length=480,
            max_length_s=10,
            fft_window_size=1024,
            frequency_min=50,
            frequency_max=14000,
            top_db=None,
            truncation="rand_trunc",
            padding="repeatpad",
        )
        cls.frontend = DifferentiableClapFrontend(high_precision=True)
        cls.clips = _make_test_clips()

    def test_slaney_filterbank_parity(self) -> None:
        torch_fb = build_slaney_mel_filterbank(dtype=torch.float64).numpy()
        hf_fb = self.hf_extractor.mel_filters_slaney
        max_diff = float(np.max(np.abs(torch_fb - hf_fb)))
        self.assertLess(max_diff, 1e-12)

    def test_mel_parity_across_durations_and_edge_cases(self) -> None:
        for name, wav in self.clips.items():
            with self.subTest(clip=name):
                if name == "15s":
                    crop_offset = (len(wav) - CLAP_MAX_SAMPLES) // 2
                    hf_wav = wav[crop_offset : crop_offset + CLAP_MAX_SAMPLES]
                    diff_mel = self.frontend(torch.from_numpy(wav).unsqueeze(0), crop_mode="center")
                else:
                    hf_wav = wav
                    diff_mel = self.frontend(torch.from_numpy(wav).unsqueeze(0), crop_mode="start")

                hf_mel = self.hf_extractor(
                    hf_wav,
                    sampling_rate=CLAP_SAMPLE_RATE,
                    return_tensors="pt",
                )["input_features"]

                self.assertEqual(tuple(diff_mel.shape), tuple(hf_mel.shape))
                self.assertEqual(tuple(diff_mel.shape), (1, 1, 1001, 64))
                max_diff = float((diff_mel - hf_mel).abs().max().item())
                self.assertLess(max_diff, 1e-4, f"{name} mel max_diff={max_diff:.3e}")

    def test_mel_parity_non_divisor_length_and_stereo_downmix(self) -> None:
        rng = np.random.RandomState(99)
        left = (0.25 * rng.randn(int(3.7 * CLAP_SAMPLE_RATE))).astype(np.float32)
        right = (0.25 * rng.randn(int(3.7 * CLAP_SAMPLE_RATE))).astype(np.float32)
        stereo = torch.from_numpy(np.stack([left, right], axis=0)).unsqueeze(0)
        mono = 0.5 * (left + right)

        diff_mel = self.frontend(stereo, crop_mode="start")
        hf_mel = self.hf_extractor(
            mono,
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
        )["input_features"]

        max_diff = float((diff_mel - hf_mel).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"stereo 3.7s max_diff={max_diff:.3e}")

    def test_waveform_gradients_against_finite_differences(self) -> None:
        torch.manual_seed(7)
        audio = (0.2 * torch.randn(1, 2, 2 * CLAP_SAMPLE_RATE, dtype=torch.float64)).requires_grad_(True)
        frontend = DifferentiableClapFrontend(high_precision=True)

        def scalar_objective(x: torch.Tensor) -> torch.Tensor:
            mel = frontend(x, crop_mode="start")
            weights = torch.linspace(0.5, 1.5, mel.shape[-1], dtype=mel.dtype, device=mel.device)
            return (mel * weights).mean()

        loss = scalar_objective(audio)
        loss.backward()
        grad = audio.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all().item())
        self.assertGreater(float(grad.abs().max().item()), 1e-6)

        eps = 1e-5
        sample_indices = [(0, 0, 1234), (0, 1, 1234), (0, 0, 48000), (0, 1, 80000)]
        with torch.no_grad():
            for b, c, t in sample_indices:
                x_plus = audio.detach().clone()
                x_minus = audio.detach().clone()
                x_plus[b, c, t] += eps
                x_minus[b, c, t] -= eps
                fd = float((scalar_objective(x_plus) - scalar_objective(x_minus)).item()) / (2.0 * eps)
                analytic = float(grad[b, c, t].item())
                scale = max(abs(analytic), abs(fd), 1e-6)
                rel_err = abs(analytic - fd) / scale
                self.assertLess(rel_err, 1e-3, f"idx={(b, c, t)} analytic={analytic:.6e} fd={fd:.6e}")

    def test_silence_gradients_are_finite(self) -> None:
        audio = torch.zeros(1, 2, CLAP_SAMPLE_RATE, dtype=torch.float32, requires_grad=True)
        mel = self.frontend(audio)
        loss = mel.mean()
        loss.backward()
        self.assertIsNotNone(audio.grad)
        self.assertTrue(torch.isfinite(audio.grad).all().item())


class TestAudioStats(unittest.TestCase):
    def test_stereo_and_spectral_properties(self) -> None:
        sr = CLAP_SAMPLE_RATE
        t = torch.arange(sr, dtype=torch.float32) / sr
        low_tone = 0.4 * torch.sin(2.0 * torch.pi * 120.0 * t)
        high_tone = 0.4 * torch.sin(2.0 * torch.pi * 6000.0 * t)

        mono_low = torch.stack([low_tone, low_tone], dim=0).unsqueeze(0)
        anti_high = torch.stack([high_tone, -high_tone], dim=0).unsqueeze(0)
        wide_mix = torch.stack([low_tone + 0.2 * high_tone, low_tone - 0.2 * high_tone], dim=0).unsqueeze(0)
        batch = torch.cat([mono_low, anti_high, wide_mix], dim=0)

        stats = extract_audio_stats(batch, sr=sr)
        self.assertAlmostEqual(float(stats["lr_correlation"][0].item()), 1.0, places=4)
        self.assertAlmostEqual(float(stats["side_mid_ratio"][0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(stats["lr_correlation"][1].item()), -1.0, places=4)
        self.assertGreater(float(stats["side_mid_ratio"][2].item()), 0.01)
        self.assertGreater(float(stats["low_band_ratio"][0].item()), 0.9)
        self.assertLess(float(stats["spectral_centroid"][0].item()), 300.0)
        self.assertGreater(float(stats["spectral_rolloff"][2].item()), float(stats["spectral_rolloff"][0].item()))

        vec = audio_stats_to_vector(stats, sr=sr)
        self.assertEqual(tuple(vec.shape), (3, 10))
        self.assertTrue(torch.isfinite(vec).all().item())

    def test_audio_stats_differentiable_and_finite_on_silence(self) -> None:
        torch.manual_seed(11)
        audio = (0.15 * torch.randn(2, 2, CLAP_SAMPLE_RATE // 2)).requires_grad_(True)
        stats = extract_audio_stats(audio, sr=CLAP_SAMPLE_RATE)
        vec = audio_stats_to_vector(stats, sr=CLAP_SAMPLE_RATE)
        vec.sum().backward()
        self.assertIsNotNone(audio.grad)
        self.assertTrue(torch.isfinite(audio.grad).all().item())
        self.assertGreater(float(audio.grad.abs().max().item()), 1e-6)

        silence = torch.zeros(1, 2, CLAP_SAMPLE_RATE // 4, requires_grad=True)
        s_stats = extract_audio_stats(silence, sr=CLAP_SAMPLE_RATE)
        audio_stats_to_vector(s_stats, sr=CLAP_SAMPLE_RATE).sum().backward()
        self.assertTrue(torch.isfinite(silence.grad).all().item())


class TestClapModelEmbeddingParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        run_model = os.environ.get("SEMANTIFX_RUN_MODEL_TESTS", "1")
        if run_model == "0":
            raise unittest.SkipTest("SEMANTIFX_RUN_MODEL_TESTS=0")
        from transformers import ClapFeatureExtractor, ClapModel

        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.hf_extractor = ClapFeatureExtractor.from_pretrained(DEFAULT_CLAP_MODEL_ID)
        cls.hf_model = ClapModel.from_pretrained(DEFAULT_CLAP_MODEL_ID).to(cls.device).eval()
        cls.diff_model = DifferentiableClapModel.from_pretrained(
            DEFAULT_CLAP_MODEL_ID,
            device=cls.device,
        )
        cls.clips = _make_test_clips()

    def test_embedding_cosine_parity_all_clips(self) -> None:
        for name, wav in self.clips.items():
            with self.subTest(clip=name):
                if name == "15s":
                    crop_offset = (len(wav) - CLAP_MAX_SAMPLES) // 2
                    hf_wav = wav[crop_offset : crop_offset + CLAP_MAX_SAMPLES]
                    audio_t = torch.from_numpy(wav).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        diff_mel = self.diff_model.frontend(audio_t, crop_mode="center")
                        diff_emb = self.diff_model.encode_audio(audio_t, crop_mode="center")
                else:
                    hf_wav = wav
                    audio_t = torch.from_numpy(wav).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        diff_mel = self.diff_model.frontend(audio_t, crop_mode="start")
                        diff_emb = self.diff_model.encode_audio(audio_t, crop_mode="start")

                hf_inputs = self.hf_extractor(
                    hf_wav,
                    sampling_rate=CLAP_SAMPLE_RATE,
                    return_tensors="pt",
                )
                hf_mel = hf_inputs["input_features"].to(self.device)
                with torch.no_grad():
                    hf_out = self.hf_model.get_audio_features(input_features=hf_mel)
                    hf_emb = hf_out.pooler_output if hasattr(hf_out, "pooler_output") else hf_out

                mel_diff = float((diff_mel - hf_mel).abs().max().item())
                cos_sim = float(torch.nn.functional.cosine_similarity(diff_emb, hf_emb, dim=-1).item())
                self.assertEqual(tuple(diff_emb.shape), (1, CLAP_EMBED_DIM))
                self.assertLess(mel_diff, 1e-4, f"{name} mel_diff={mel_diff:.3e}")
                self.assertGreater(cos_sim, 0.9999, f"{name} cos_sim={cos_sim:.8f}")

    def test_end_to_end_embedding_gradient_finite_difference(self) -> None:
        torch.manual_seed(123)
        audio = (0.2 * torch.randn(1, 2, 2 * CLAP_SAMPLE_RATE, device=self.device)).requires_grad_(True)
        text_emb = self.diff_model.encode_text(["warm analog guitar with soft reverb"]).detach()

        audio_emb = self.diff_model.encode_audio(audio, crop_mode="start")
        loss = 1.0 - torch.nn.functional.cosine_similarity(audio_emb, text_emb, dim=-1).mean()
        loss.backward()

        grad = audio.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all().item())
        grad_max = float(grad.abs().max().item())
        self.assertGreater(grad_max, 1e-7)

        flat_idx = int(grad.abs().argmax().item())
        coords = np.unravel_index(flat_idx, tuple(audio.shape))
        eps = 1e-3
        with torch.no_grad():
            x_plus = audio.detach().clone()
            x_minus = audio.detach().clone()
            x_plus[coords] += eps
            x_minus[coords] -= eps
            emb_plus = self.diff_model.encode_audio(x_plus, crop_mode="start")
            emb_minus = self.diff_model.encode_audio(x_minus, crop_mode="start")
            l_plus = float((1.0 - torch.nn.functional.cosine_similarity(emb_plus, text_emb, dim=-1).mean()).item())
            l_minus = float((1.0 - torch.nn.functional.cosine_similarity(emb_minus, text_emb, dim=-1).mean()).item())

        fd = (l_plus - l_minus) / (2.0 * eps)
        analytic = float(grad[coords].item())
        rel_err = abs(analytic - fd) / max(abs(analytic), abs(fd), 1e-6)
        self.assertLess(rel_err, 5e-2, f"analytic={analytic:.6e} fd={fd:.6e} rel_err={rel_err:.3e}")


if __name__ == "__main__":
    unittest.main()
