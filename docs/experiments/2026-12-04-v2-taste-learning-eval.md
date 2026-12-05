# SemantiFX v2 — Settled-Edits Personal Taste Learning Evaluation

Date: 2026-12-04
Hardware: Apple Silicon MacBook Pro (M4 Pro, MPS + CPU)
Checkpoints: Real trained `FX-CLAP` (`fx_clap_adapter.pt`), `FXPriorNet` (`prior.pt`), and `FXTurboNet` (`turbo.pt`)
Dry Audio: Real studio stereo loops (`plugin/assets/loops/dry_{guitar,drums,piano}.wav`, resampled to 48 kHz)

---

## 1. Executive Summary

We evaluated SemantiFX v2's end-to-end **Settled-Edits Personal Taste Learning** pipeline — combining the local privacy-first `TasteStore`, opaque `feedback_token` feature resolution, the 35,788-parameter zero-initialized `PersonalTasteAdapter` (**149.6 KB** on disk), and DPO + weighted Smooth-L1 + exact Gaussian KL + multi-level 1.0 s differentiable DSP sanity fine-tuning (`train_taste_dpo.py`) — against a realistic synthetic creative persona (**"Warm Analog / Tight Space"**) over **60 simulated sessions** (48 `settled_edit` + 12 `accepted_as_is`) and **18 held-out prompts** evaluated end-to-end through `LocalEngine.analyze()`.

| Metric | Target | Measured Result | Status |
|---|---|---|---|
| **Training Wall-Clock Time (60 sessions, Apple Silicon CPU)** | `< 30 s` | **2.46 s** | PASS |
| **Adapter Artifact Size (`weights_only=True`)** | `< 1 MB` | **149.6 KB** (`35,788` params) | PASS |
| **Taste Log Footprint (60 sessions, zero raw audio)** | Compact JSONL | **1.04 MB** (~17 KB / session) | PASS |
| **Warm `Turbo-1` P50 Latency Overhead** | `~1–2 ms` | **+1.38 ms** (`21.24 → 22.62 ms`) | PASS |
| **Warm `Turbo-K4` P50 Latency Overhead** | `~1–2 ms` | **-2.92 ms** (`143.90 → 140.98 ms`) | PASS |
| **Held-Out Persona Win Rate (`Turbo-1`, n=12)** | Measurable shift | **100.0% (12 / 12)** | PASS |
| **Held-Out Persona L2 Distance (`Turbo-1`)** | Decrease | **0.1714 → 0.0455 (-73.4%)** | PASS |
| **Held-Out Acoustic Sanity Pass (`peak <= 0.99`, `Turbo-1`)** | No collapse | **50.0% → 100.0%** | PASS |
| **Held-Out Unrelated CLAP Ensemble (`Turbo-1` / `Turbo-K4`)** | Preserve base | **-0.0020 / -0.0022** | PASS |

---

## 2. Experimental Setup

- **Reproducible Script**: `inference/src/semantifx_inference/ml/benchmark_taste_v2.py`
- **Simulated Creative Persona ("Warm Analog / Tight Space")**:
  - `saturation`: `+6.5 dB` stronger `drive_db` (clamped `<= 28 dB`), `0.52×` warmer/darker `tone_hz` (clamped `>= 1,600 Hz`)
  - `reverb`: `0.55×` drier `mix`, `0.60×` tighter `decay_s`
  - `eq`: `-2.2 dB` gentler `high_shelf_gain_db`, `+1.4 dB` fuller `low_shelf_gain_db`
  - Unrelated effects (`filter`, `compressor`, `modulation`, `delay`): untouched
- **Training Split (60 sessions)**:
  - 48 diverse `settled_edit` sessions across guitar (16), drums (16), and piano (16)
  - 12 `accepted_as_is` neutral sessions (chorus, delay, bandpass, clean compression) anchoring unrelated behavior
  - Logged through `FeedbackContextCache` + `TasteStore` (zero raw audio persisted)
  - Trained 90 epochs with AdamW (`lr=4e-3`, `rank=32`, `beta=1.0`, `sigma=1.0`, `dpo_weight=0.35`, `edit_weight=2.0`, `kl_weight=0.015`, `sanity_weight=0.5`, multi-level `-18/-8 dBFS` 1.0 s differentiable DSP sanity probes at `peak_limit=0.99`)
- **Held-Out Evaluation Split (18 unseen prompts)**:
  - 12 persona-relevant prompts (4 guitar, 4 drums, 4 piano)
  - 6 unrelated neutral prompts (2 guitar, 2 drums, 2 piano)
  - Evaluated end-to-end through `LocalEngine.analyze()` in both `Turbo-1` (`optimize=False`) and `Turbo-K4` (`optimize=True`) modes, scored with exact (`fast_dsp=False`) independent `0.55 * FX-CLAP + 0.45 * Vanilla-CLAP` ensemble and `acoustic_sanity_penalty(..., peak_limit=0.99)`.

---

## 3. Held-Out Results

### 3.1 Parameter Shift Toward User Persona Signature (Held-Out Persona Prompts, n=12)

| Parameter | User Persona Target Direction | `Turbo-1` Mean Delta (Adapted − Base) | `Turbo-K4` Mean Delta (Adapted − Base) | Active Prompt Count |
|---|---|---:|---:|---:|
| `saturation.drive_db` | Stronger (`+6.5 dB`) | **+6.95 dB** | **+4.64 dB** | 8 / 12 |
| `saturation.tone_hz` | Warmer / Darker (`0.52×`) | **-1,636 Hz** | **-1,435 Hz** | 8 / 12 |
| `reverb.mix` | Drier (`0.55×`) | **-0.248** | **-0.111** | 9 / 12 |
| `reverb.decay_s` | Tighter (`0.60×`) | **-0.774 s** | **-0.705 s** | 9 / 12 |
| `eq.high_shelf_gain_db` | Gentler highs (`-2.2 dB`) | **-1.86 dB** | **-0.52 dB** | 8 / 12 |

On `Turbo-1`, the adapted model moved closer to the user's preferred parameter signature on **12 out of 12 (100.0%)** held-out persona prompts, cutting mean normalized persona L2 distance from **0.1714 → 0.0455 (-73.4%)**. On `Turbo-K4`, all five persona parameters shifted consistently in the user's preferred direction (`+4.64 dB` drive, `-1,435 Hz` tone, `-0.111` reverb mix, `-0.705 s` decay, `-0.52 dB` high shelf) while balancing base CLAP reranking across 4 candidates.

### 3.2 CLAP Alignment, Unrelated-Prompt Stability & Acoustic Sanity

| Evaluation Slice & Mode | Base CLAP Ensemble | Adapted CLAP Ensemble | Delta | Base Sanity Pass (`peak <= 0.99`) | Adapted Sanity Pass (`peak <= 0.99`) | Shared Param Drift (Unrelated) |
|---|---:|---:|---:|---:|---:|---:|
| **Held-Out Persona — `Turbo-1`** | 0.1909 | 0.1789 | -0.0120 | 50.0% | **100.0%** | — |
| **Held-Out Persona — `Turbo-K4`** | 0.2106 | 0.2059 | -0.0048 | 83.3% | **91.7%** | — |
| **Held-Out Unrelated — `Turbo-1`** | 0.1884 | 0.1864 | **-0.0020** | 100.0% | **100.0%** | **0.036** |
| **Held-Out Unrelated — `Turbo-K4`** | 0.2179 | 0.2157 | **-0.0022** | 100.0% | **100.0%** | **0.068** |

Key observations:
- **Zero acoustic collapse or clipping regression**: The multi-level 1.0 s differentiable DSP sanity loss + `Turbo-1` sanity gate raised held-out `peak <= 0.99` acoustic sanity compliance from **50.0% → 100.0%** on `Turbo-1` and **83.3% → 91.7%** on `Turbo-K4`, with **100.0%** pass rate on unrelated prompts.
- **No catastrophic forgetting**: On held-out unrelated prompts, independent CLAP ensemble alignment stayed within **0.002** of base `FXTurboNet`, with very low shared parameter drift (`0.036` on `Turbo-1`).

### 3.3 Warm Inference Latency Overhead (End-to-End `LocalEngine.analyze()` + Token Issuance)

| Mode | Base P50 / P95 | Adapted P50 / P95 | P50 Delta |
|---|---:|---:|---:|
| **Local `Turbo-1`** | 21.24 ms / 23.46 ms | 22.62 ms / 26.19 ms | **+1.38 ms** |
| **Local `Turbo-K4`** | 143.90 ms / 156.51 ms | 140.98 ms / 164.61 ms | **-2.92 ms** |

---

## 4. Reproduction Command

```bash
PYTHONPATH="inference/src" inference/.venv/bin/python -m semantifx_inference.ml.benchmark_taste_v2 \
  --loops-dir plugin/assets/loops \
  --fx-clap-dir inference/checkpoints/fx_clap \
  --fx-prior-path inference/checkpoints/fx_prior/prior.pt \
  --fx-turbo-path inference/checkpoints/fx_turbo/turbo.pt \
  --work-dir /tmp/semantifx-taste-bench \
  --output-json /tmp/semantifx-taste-bench/results.json \
  --epochs 90
```
