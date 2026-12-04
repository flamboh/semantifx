# SemantiFX v2 — ML Training, Fine-Tuning & Dual-Mode Inference Benchmark

Date: 2026-12-04
Hardware: `vectr` (2× NVIDIA GeForce RTX 4090, 48 GB total VRAM) + Apple Silicon Mac (MPS local verification)

## 1. Dataset Generation Summary (`ml/dataset_gen.py`, `ml/taxonomy.py`)

We rendered **28,800 paired audio-FX examples** (57,600 GPU DSP renders including matched-loudness hard negatives) in **1m 28s** across 2× RTX 4090s using the exact 7-effect `dsp/` engine at 48 kHz stereo:

| Split | Total Examples | Real SocialFX (`eq`/`reverb`/`comp`) | Single Studio Concepts (71 concepts) | Multi-Effect Compositions (2–3 effects) | Zero-Shot Held-Out OOD Compounds (6 concepts) | Dry Clips Used (Strict Source Split) |
|---|---:|---:|---:|---:|---:|---:|
| Train | 24,000 | 8,000 | 8,000 | 8,000 | 0 | 508 |
| Val | 2,400 | 800 | 800 | 800 | 0 | 65 |
| Test | 2,400 | 800 | 700 | 600 | 300 | 77 (incl. benchmark assets) |

Strict generalization discipline:
- Zero recording/source overlap across splits (`corpus_manifest.json`).
- Zero SocialFX descriptor-family overlap across splits (`socialfx_cache.json`).
- Zero prompt-template overlap between `train`, `val`, and `test`.
- Six compound concepts (`shortwave_concrete_hallway`, `dreamy_cathedral_fuzz`, `vintage_vinyl_slapback`, `underwater_ping_pong`, `megaphone_dub_delay`, `cassette_jazz_club`) strictly held out for zero-shot OOD testing.
- Acoustic hard negatives are RMS-matched to positive renders (plus ~20% pure `±5/7 dB` loudness-shifted dry audio negatives) so models cannot exploit loudness shortcuts.

---

## 2. FX-CLAP Fine-Tuning & 3-Bucket Generalization Eval (`ml/fx_clap.py`, `ml/train_fx_clap.py`, `ml/eval_fx_clap.py`)

Architecture:
- Base: `laion/larger_clap_music_and_speech` (`enable_fusion=False`, `DifferentiableClapFrontend`).
- **`RoBERTa` text encoder 100% frozen** (zero open-vocabulary forgetting).
- LoRA (`r=16, alpha=32, dropout=0.1`) injected into 108 `HTSAT` audio attention/MLP layers + 2 `audio_projection` layers, plus zero-initialized `ResidualDeltaFXHead` (`z_fx = norm(E_a(wet) + alpha * DeltaProj([E_a(wet), E_a(wet) - sg(E_a(dry))]))`).
- Trainable parameters: **3.41M / 197.32M** (compact saved adapter checkpoint: **13 MB**).
- Training: 12 epochs on 2× RTX 4090s (`bf16`, `0.7 * Delta InfoNCE + 0.3 * Wet InfoNCE + 0.25 * Loudness Invariance`, random `±9 dB` gain augmentation). Best validation checkpoint selected at epoch 5 (`val_hard_acc = 91.0%`, `val_loud_delta = 0.0076`).

### 3-Bucket Generalization & Ablation Results (Held-Out `test` Split)

| Evaluation Bucket | Metric | Vanilla LAION-CLAP | FX-CLAP (Wet-Only) | FX-CLAP (Delta) | Delta vs Vanilla |
|---|---|---:|---:|---:|---:|
| **Bucket 1: Unseen Dry Recordings** (`n=1,237`) | Recall@1 (1,237-way) | 0.08% | 1.86% | **2.18%** | **27.0×** |
| | Recall@5 (1,237-way) | 1.05% | 6.95% | **9.14%** | **8.7×** |
| | Hard-Neg Discrimination Acc | 66.3% | 88.9% | **92.0%** | **+25.7 pts** |
| | Mean Margin (`pos - neg`) | +0.057 | +0.206 | **+0.271** | **4.8×** |
| **Bucket 2: Held-Out SocialFX** (`n=800`, 0 family overlap) | Recall@5 (800-way) | 0.75% | 1.62% | **2.25%** | **3.0×** |
| | Hard-Neg Audio Acc | 65.2% | 82.9% | **86.4%** | **+21.1 pts** |
| | Mean Margin (`pos - neg`) | +0.056 | +0.139 | **+0.185** | **3.3×** |
| | Crowd `didnotagree` Text Acc (`n=560`) | **54.3%** | 46.1% | 47.0% | -7.3 pts (note below) |
| **Bucket 3: Zero-Shot OOD Compounds** (`n=300`, 6 unseen) | Recall@5 (300-way) | 6.00% | **8.67%** | 7.67% | +1.7 pts |
| | Hard-Neg Discrimination Acc | 81.7% | **99.3%** | **99.3%** | **+17.7 pts** |
| | Mean Margin (`pos - neg`) | +0.142 | +0.345 | **+0.383** | **2.7×** |

### Raw-Waveform Loudness Invariance (`±6 dB`, `n=48`) & Clean Transparency (`n=24`)

| Gate | Target | Vanilla LAION-CLAP | FX-CLAP (Wet-Only) | FX-CLAP (Delta) | Status |
|---|---|---:|---:|---:|---|
| `±6 dB` Mean Cosine Delta | `< 0.020` | 0.0216 (FAIL) | 0.0068 | **0.0040** | **PASS (5.4× better)** |
| `±6 dB` Max Cosine Delta | `< 0.020` | 0.0644 (FAIL) | **0.0169** | **0.0186** | **PASS** |
| `"clean / unchanged"` Transparency Acc | `> 90%` | 66.7% | — | **100.0%** (24/24) | **PASS** |

Note on SocialFX `didnotagree` text accuracy: SocialFX crowd `didnotagree` labels on reverb often contain perceptually adjacent words (e.g. `"echo"`, `"louder"`, `"full"`) on long reverb tails; while `FX-CLAP` delivers a massive `+21.1 pt` jump on matched-loudness acoustic discrimination on held-out SocialFX descriptor families, keeping frozen Vanilla LAION-CLAP inside our Independent Acceptance Gate (`0.55 * FX-CLAP + 0.45 * Vanilla-CLAP`) preserves broad crowd text calibration while reaping FX-CLAP's acoustic precision.

---

## 3. Unified `FXPriorNet` Training (`ml/fx_prior.py`, `ml/train_fx_prior.py`)

- Parameters: **4.11M** (`4,112,156`), compact checkpoint **`prior.pt` = 16 MB**.
- Architecture: `(RoBERTa text 512d + dry CLAP 512d + audio_stats 10d)` -> 3-block ResMLP (`d=384`) -> 2-layer GRU autoregressive slot decoder (strictly masking any effect after 2 occurrences, matching the 14-slot pool with zero cycles) + 4-mode Mixture-of-Gaussians (`M=4`) parameter head over all 54 normalized parameters (trained with exact masked Mixture NLL + unity-gain EQ freq/Q masking).
- Held-out `test` split metrics (2,400 unseen clips + unseen templates + unseen SocialFX + OOD compounds):
  - **Effect-Set F1**: **87.8%** (`val`: **90.0%**)
  - **Exact Set + Chain Length Match**: **61.8%**
  - **Mode-0 Normalized Parameter MAE**: **0.1085**
  - **Best-of-4 Mode Normalized Parameter MAE**: **0.1006** (confirming active multi-modal specialization across `M=4`)
  - **Inference Latency**: **~6–12 ms** on Apple Silicon MPS / CUDA (`P50 = 12.2 ms`, `P95 = 41.9 ms` including A/B preview).

---

## 4. Head-to-Head Dual-Mode Benchmark (`ml/benchmark_v2.py`)

Evaluated across 12 diverse prompts (6 classic + 6 complex multi-clause prompts) on strictly held-out `test` Guitar, Drums, Keys, and Speech recordings.

### Aggregate Quality, Latency & VRAM

| Mode | Mean FX-CLAP Cos | Mean Vanilla CLAP Cos | Mean Independent Ensemble Score | Preview P50 / P95 | Full Latency P50 / P95 |
|---|---:|---:|---:|---:|---:|
| **Vanilla CLAP Baseline** (fixed 4-fx) | 0.066 | 0.360 | 0.190 | — | 1,991 ms / 2,164 ms |
| **Local Prior-Only** (`FXPriorNet`) | 0.288 | 0.151 | 0.226 | **12.2 ms / 41.9 ms** | **12.2 ms / 41.9 ms** |
| **Local Prior + Refined** (64 steps + gate) | 0.445 | 0.166 | 0.320 | **12.2 ms / 41.9 ms** | 3,524 ms / 3,827 ms |
| **Server Mode** (`Qwen2-Audio` + K=8 GPU) | **0.470** | 0.204 | **0.350** | **19.3 ms / 34.6 ms** | 9,268 ms / 11,625 ms |

Hardware footprint on `vectr` (2× RTX 4090):
- Cold load time (`Qwen2-Audio-7B-Instruct` `bf16` + `FX-CLAP` + `FXPriorNet`): **4.50 s**
- **`cuda:0`** (`Qwen2-Audio-7B-Instruct` `bf16`): **16,019 MB loaded / 16,327 MB peak** (`P50 = 1,293 ms`, `P95 = 1,753 ms`, valid JSON on 10/12 prompts, automatic fallback to `FXPriorNet` on 2/12).
- **`cuda:1`** (`FX-CLAP` + `FXPriorNet` + K=8 Batched GPU DSP): **1,542 MB loaded / 6,272 MB peak**.

### Per-Prompt Ensemble Score Comparison (Higher = Better)

| Prompt Slug | Instrument | Vanilla Baseline | Local Prior-Only | Local Refined | Server (`Qwen` + K=8) | Server Chain |
|---|---|---:|---:|---:|---:|---|
| `classic_telephone` | speech | -0.080 | 0.101 | 0.150 | **0.223** | `saturation -> filter -> eq -> compressor` |
| `classic_cathedral` | keys | 0.302 | 0.200 | 0.290 | **0.308** | `eq -> reverb` |
| `classic_overdrive` | guitar | 0.230 | 0.396 | 0.458 | **0.478** | `filter -> eq -> saturation -> compressor` |
| `classic_punchy_drums` | drums | 0.367 | 0.167 | 0.424 | **0.435** | `eq -> saturation -> compressor -> reverb` |
| `classic_worn_cassette` | guitar | 0.133 | 0.241 | 0.303 | **0.317** | `filter -> saturation -> compressor -> modulation -> reverb` |
| `classic_bright_airy` | speech | **0.239** | 0.157 | 0.197 | 0.238 | `filter -> eq -> compressor -> delay -> reverb` |
| `complex_shortwave_hallway` | speech | 0.003 | 0.281 | 0.388 | **0.433** | `filter -> eq -> saturation -> compressor -> modulation -> delay` |
| `complex_shoegaze_cathedral` | guitar | **0.376** | 0.234 | 0.276 | 0.273 | `saturation -> reverb` |
| `complex_vinyl_slapback` | guitar | 0.255 | 0.281 | 0.310 | **0.341** | `filter -> eq -> saturation -> modulation -> delay` |
| `complex_underwater_pingpong` | keys | 0.111 | 0.230 | 0.338 | **0.380** | `filter -> eq -> modulation -> delay -> reverb` |
| `complex_megaphone_dub` | drums | 0.246 | 0.318 | 0.414 | **0.434** | `filter -> eq -> saturation -> compressor -> delay -> reverb` |
| `complex_cassette_jazz` | keys | 0.101 | 0.107 | 0.287 | **0.339** | `filter -> eq -> saturation -> compressor -> modulation -> reverb` |

### Refine Mode Check
- Prompt: `"warmer, less reverb, slightly cleaner"` on Guitar shoegaze chain.
- Output: `eq -> reverb` with concrete truthful Engineer Note (`"Warm, less reverberant, slightly cleaner sound. Refined chain (added eq): ... (A/B gain match -2.9 dB)"`).

---

## 5. Rendered Listening Audition WAVs

All 53 loudness-matched 48 kHz stereo WAV files (dry clips + `vanilla` / `prior` / `local` / `server` outputs for all 12 prompts + Refine check) are synced locally to `/tmp/ml_audition/` for direct auditory inspection.

Local compact checkpoints synced to `inference/checkpoints/`:
- `inference/checkpoints/fx_clap/fx_clap_adapter.pt` (13 MB)
- `inference/checkpoints/fx_prior/prior.pt` (16 MB)
