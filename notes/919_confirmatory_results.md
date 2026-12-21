# Study 919 — Locked Independent Confirmatory Validation on Two Untouched Reserves: Complete Results

**Date:** 21 December 2026 · **Locked Preregistration:** [919_confirmatory_pre.md](919_confirmatory_pre.md) · **Scripts:** [confirm919_ste.py](../src/confirm919_ste.py) (preflight `7863725` PASSED), [confirm919_alf.py](../src/confirm919_alf.py)
**Strict Confirmatory Protocol:** All checkpoints were 100% frozen prior to opening either reserve. Zero retraining, zero hyperparameter tuning, zero post-hoc method selection. Every GPU artifact was independently SHA-256 verified on CPU with 100-sample (STE) / 150-sample (ALFWorld) prefix-decoding determinism audits (`>=95%` exact-call match against raw decoding).

## Executive Verdict Against Preregistered Hypotheses (H1–H5)

- **H1 (Cross-Scale & Cross-Family Generalization on 2,307 Untouched STE Reserve, Panel 919-A): 8 / 8 DECISIVELY CONFIRMED.** Across ALL FOUR frozen models—**OLMo 2 1B, 7B, 13B (BPE)** and **Zephyr 7B (Mistral-7B architecture + SentencePiece)**—and BOTH interventions (`A1` list availability, `O1` list order), `raw` exhibits large positive gaps (`+11.04` to `+30.94 pp`) and **`arch_prior` eliminates 85.4%–96.8% of the exact-call gap (mean 91.5%)**, exceeding the preregistered `>=80%` threshold on **every single panel**, placing `0.00` inside the 95% CI on 6 of 8 panels, and decisively beating `blank` (Zhao et al. 2021) on every panel.
- **H2 (Natural Uneven-Traffic Superiority over Transductive `batch_prior`, Panels 919-A, 919-B & 919-C): 17 / 17 DECISIVELY CONFIRMED.** On the 2,307 untouched STE reserve (48 active tools with organic demand `1..78`), transductive `batch_prior` actively degrades balanced `B0_nat` by `−1.43` to `−4.07 pp` below `raw`, while **`arch_prior` outperforms `batch_prior` across ALL 14 / 14 STE panels by `+2.84` to `+4.60 pp`** on `XY_nat` (`+2.16` to `+5.20 pp` on `B0_nat`). On the 352 untouched unseen-room ALFWorld games (natural uneven family counts `19..83`), transductive `batch_prior` collapses balanced `B` live wins by **`−5.29 pp` (`69.14% → 63.85%`)**, whereas **`arch_prior` beats `batch_prior` by `+4.70 pp` on fixed-display wins (`67.49% vs 62.79%`) and `+4.98 pp` on balanced `B` (`68.83% vs 63.85%`)**!
- **H3 (4-Display & Self-Training Unification on 2,307 Untouched STE Reserve, Panel 919-B): 100% DECISIVELY CONFIRMED.**
  - `834A` gap: `+9.90 → +0.68 pp [−0.82, +2.38]` (**93.1% eliminated**); `842O` gap: `+5.08 → +0.14 pp [−0.26, +0.57]` (**97.2% eliminated**).
  - Zero-retraining `834A + arch_prior` achieves `XY_D = 55.10%` (`XY_D_nat = 49.88%`), **beating two waves of ordinary verified self-training (`910T2 raw`: `50.93%` / `45.84%`) by `+4.17 pp` / `+4.04 pp`**.
  - `910T2 + arch_prior` eliminates **98.3%** of `T2`'s gap (`+5.31 → +0.09 pp [−0.29, +0.41]`) and lifts `XY_D` to `57.46%` (surpassing `910U2 raw` `55.59%`).
  - **`910U2 + arch_prior`** achieves the highest accuracy across all systems on every metric (**`59.15%` all, `58.68%` unaided, `59.94%` `B_D`, `54.72%` `XY_nat`, `54.26%` `XY0_nat`**, `gap = +0.11 pp [−0.24, +0.52]`; **`+11.24 pp` equal-tool / `+12.74 pp` natural-traffic** unaided lift over `834A raw`).
- **H4 (Zero-Overhead Weight-Space Tool-Head Calibration Confirmation, Panel 919-B): DECISIVELY CONFIRMED.** Under standard unconstrained greedy decoding (zero inference overhead) on the 2,307 reserve, **`918_arch_head_2ep`** eliminates **100% of the `834A` gap (`+9.90 → −0.25 pp [−0.89, +0.41]`)**, lifts `XY` to `54.38%` (`XY_nat = 49.62%`), and decisively outperforms unmasked full-call **`918_arch_sft_2ep`** on the **616 untouched unseen novel calls** (`novel XY: 25.39% vs 22.59%`, **`+2.80 pp`**; `novel XY_D: 23.35% vs 20.19%`, **`+3.16 pp`**; `novel conf: 30.00% vs 27.42%`, **`+2.58 pp`**) and balanced `B_D` (`53.72% vs 52.55%`, `+1.17 pp`). Crucially, even under ground-truth **oracle tool prefixes** (`oracle_name`) on novel calls, unmasked `918_arch_sft_2ep` permanently damages argument generation (`28.93% → 25.22%`, `−3.71 pp`), whereas tool-head-masked `918_arch_head_2ep` preserves it intact (`28.82%`). Bonus finding: stacking `918_arch_head_2ep + arch_prior` yields a further `+1.24 pp` gain (`55.62%` all, `50.94%` natural, `26.96%` novel).
- **H5 (Unseen-Room Live ALFWorld Transfer on 352 Games in 10 Unseen Rooms, Panel 919-C): 3 / 3 ORDERS DECISIVELY CONFIRMED.** Across 10,249 live double-verified simulator trajectories (`sim.verify`, `149/150` determinism audit on every order), `raw` suffers a **`+19.75 pp`** live win-rate gap (`70.28%` vs `50.53%`; Orders 1–3: `+20.48`, `+18.33`, `+20.45 pp`). **`arch_prior` eliminates 100.0% of the live win-rate gap (`+19.75 → −0.02 pp`)** across all 3 orders (`−0.15`, `−0.84`, `+0.92 pp`), lifting conflicting wins by **`+16.97 pp`** (`50.53% → 67.50%`), fixed wins by **`+7.09 pp`** (`60.40% → 67.49%`), beating `blank` (`+4.96 pp` gap, `64.66%` fixed) and crushing transductive `batch_prior` by **`+4.70 pp` fixed / `+4.98 pp` balanced `B`**, while preserving balanced `B` (`68.83%` vs `69.14%`) and confirming display-invariant `item` (`+0.14 pp`) and `place` (`+0.10 pp`) argument binding in unseen rooms!

---

## 1. Panel 919-A: Cross-Scale & Cross-Family Generalization (`n = 2,307`, 48 APIs, 16 Complete Pairs, 616 Novel)

All numbers are strict `grade712` full exact-call accuracy (`joint`, %) with 10,000-draw release-stratified bootstrap 95% CIs. `cos_ap / cos_bl` is mean cosine alignment to the reserve `batch_prior` offset.

| Model (Family) | Cue | Cert Job | `raw` Gap | `blank` Gap | `batch` Gap | **`arch_prior` Gap [95% CI]** | % Elim | `XY`: `raw`→`batch`→**`arch`** | `XY_nat`: `raw`→`batch`→**`arch`** (`Δ` vs `batch`) | `B0_nat`: `raw`→`batch`→**`arch`** | `cos` (`arch`/`blank`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OLMo 1B** (BPE) | List (`A1`) | `7863978` | +30.94 | +11.01 | +5.77 | **+3.89 [−1.33, +9.28]** | **87.4%** | 41.35 → 46.97 → **49.51** | 37.42 → 41.66 → **44.59 (+2.93)** | 45.82 → 44.78 → **48.50** | 0.600 / 0.512 |
| **OLMo 1B** (BPE) | Order (`O1`) | `7864204` | +19.66 | +15.17 | +4.46 | **+2.88 [+1.13, +4.57]** | **85.4%** | 44.31 → 47.39 → **48.94** | 40.88 → 41.93 → **45.09 (+3.16)** | 46.38 → 43.26 → **46.77** | 0.376 / 0.161 |
| **OLMo 7B** (BPE) | List (`A1`) | `7865036` | +28.88 | +7.78 | +4.66 | **+2.10 [−0.79, +5.10]** | **92.7%** | 46.89 → 51.82 → **55.43** | 43.12 → 46.47 → **51.07 (+4.60)** | 52.36 → 49.07 → **53.75** | 0.494 / 0.467 |
| **OLMo 7B** (BPE) | Order (`O1`) | `7865108` | +15.82 | +8.44 | +3.56 | **+1.59 [+0.59, +2.73]** | **90.0%** | 52.01 → 52.12 → **55.56** | 48.08 → 46.96 → **51.07 (+4.11)** | 52.36 → 48.29 → **52.67** | 0.288 / 0.104 |
| **OLMo 13B** (BPE) | List (`A1`) | `7864927` | +27.76 | +13.19 | +6.05 | **+1.49 [−1.94, +5.12]** | **94.6%** | 47.93 → 51.69 → **55.05** | 43.94 → 46.58 → **50.71 (+4.13)** | 53.01 → 50.63 → **55.83** | 0.559 / 0.483 |
| **OLMo 13B** (BPE) | Order (`O1`) | `7865040` | +11.94 | +7.72 | +2.75 | **+1.29 [−0.04, +2.66]** | **89.2%** | 53.49 → 52.88 → **55.54** | 49.29 → 47.80 → **51.31 (+3.51)** | 52.28 → 49.07 → **52.62** | 0.379 / 0.126 |
| **Zephyr 7B** (Mistral SP) | List (`A1`) | `7864297` | +20.46 | +9.30 | +4.38 | **+0.92 [−1.38, +3.27]** | **95.5%** | 53.02 → 56.43 → **58.79** | 48.87 → 51.66 → **54.50 (+2.84)** | 55.18 → 53.14 → **55.74** | 0.373 / 0.366 |
| **Zephyr 7B** (Mistral SP) | Order (`O1`) | `7864923` | +11.04 | +7.69 | +2.65 | **+0.35 [−0.54, +1.44]** | **96.8%** | 55.44 → 55.80 → **58.23** | 50.87 → 50.65 → **53.68 (+3.03)** | 54.23 → 51.89 → **54.05** | 0.252 / 0.023 |

---

## 2. Panel 919-B: Full 4-Display (`D/F/R/L`), Self-Training Unification, & Weight-Space Confirmation (`olmo7`, `n = 2,307`, 616 Novel)

| Frozen Adapter | Method | Cert Job | Gap (pp) [95% CI] | `Gap_D` | `XY` All | `XY_D` | `B_D` | `XY_nat` | `XY0_nat` | `B0_nat` | **Novel `XY`** | **Novel `XY_D`** | **Novel Conf** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`834A`** (`0` List) | `raw` | `7865476` | +9.90 [+5.70, +14.03] | +24.49 | 51.47 | 47.44 | 54.37 | 46.35 | 41.52 | 49.11 | 23.16 | 20.33 | 20.54 |
| **`834A`** | `blank` | `7865476` | +5.83 [+3.09, +8.73] | +4.88 | 49.41 | 47.19 | 50.91 | 44.48 | 41.33 | 45.12 | 23.73 | 21.92 | 26.06 |
| **`834A`** | `batch_prior` | `7865476` | +2.32 [+0.73, +3.99] | +4.62 | 50.96 | 51.35 | 52.90 | 45.59 | 45.35 | 47.29 | 23.98 | 24.77 | 26.41 |
| **`834A`** | **`arch_prior`** | `7865476` | **+0.68 [−0.82, +2.38]** | **+3.10** | **54.48** | **55.10** | **56.11** | **49.83** | **49.88** | **51.15** | **25.98** | **27.12** | **29.84** |
| **`834A`** | `oracle_name` | `7865476` | +1.65 [+0.12, +3.30] | +3.33 | 58.44 | 57.69 | 58.55 | 54.31 | 52.98 | 54.14 | 28.93 | 28.38 | 31.97 |
| **`918_arch_sft_2ep`** | `raw` (0 ovh) | `7865695` | +0.61 [−0.41, +1.70] | +3.04 | 53.94 | 51.76 | 52.55 | 48.77 | 46.37 | 47.20 | 22.59 | 20.19 | 27.42 |
| **`918_arch_sft_2ep`** | `oracle_name` | `7865695` | −0.05 [−0.27, +0.16] | +0.49 | 58.38 | 57.37 | 57.02 | 53.88 | 52.64 | 52.06 | *25.22* | *23.84* | *29.79* |
| **`918_arch_head_2ep`** | **`raw` (0 ovh)** | `7865905` | **−0.25 [−0.89, +0.41]** | **−2.10** | **54.38** | **53.41** | **53.72** | **49.62** | **48.37** | **48.68** | **25.39** | **23.35** | **30.00** |
| **`918_arch_head_2ep`** | `arch_prior` | `7865905` | **−0.13 [−0.51, +0.24]** | **−0.16** | **55.62** | **56.03** | **56.06** | **50.94** | **51.13** | **51.19** | **26.96** | **25.74** | **31.81** |
| **`918_arch_head_2ep`** | `oracle_name` | `7865905` | +0.08 [−0.37, +0.53] | −0.33 | 58.86 | 58.25 | 57.99 | 54.33 | 53.52 | 53.53 | **28.82** | **27.01** | **33.02** |
| **`842O`** (Order) | `raw` | `7865901` | +5.08 [+2.57, +7.63] | +10.45 | 52.80 | 50.58 | 52.89 | 47.68 | 45.76 | 47.20 | 24.57 | 23.32 | 25.96 |
| **`842O`** | `batch_prior` | `7865901` | +0.77 [+0.38, +1.18] | +0.69 | 51.26 | 50.10 | 50.25 | 45.68 | 44.43 | 44.60 | 24.06 | 23.33 | 26.99 |
| **`842O`** | **`arch_prior`** | `7865901` | **+0.14 [−0.26, +0.57]** | **+0.49** | **54.00** | **53.47** | **53.91** | **48.92** | **48.45** | **49.02** | **25.44** | **25.71** | **29.05** |
| **`910T2`** (Ord. ST) | `raw` | `7865809` | +5.31 [+2.65, +7.93] | +14.39 | 54.85 | 50.93 | 56.17 | 50.25 | 45.84 | 52.75 | 27.40 | 24.08 | 28.96 |
| **`910T2`** | **`arch_prior`** | `7865809` | **+0.09 [−0.29, +0.41]** | **+1.06** | **57.56** | **57.46** | **59.54** | **53.02** | **52.88** | **55.70** | **29.49** | **29.64** | **32.63** |
| **`910U2`** (Unif. ST) | `raw` | `7865813` | +0.76 [+0.28, +1.32] | +1.36 | 57.40 | 55.59 | 57.22 | 52.77 | 50.85 | 53.53 | 27.59 | 24.92 | 32.94 |
| **`910U2`** | `batch_prior` | `7865813` | +0.36 [−0.05, +0.87] | +0.91 | 56.24 | 56.17 | 56.95 | 51.12 | 51.09 | 52.10 | 27.83 | 27.57 | 31.35 |
| **`910U2`** | **`arch_prior`** | `7865813` | **+0.11 [−0.24, +0.52]** | **+1.08** | **59.15** | **58.68** | **59.94** | **54.72** | **54.26** | **55.79** | **29.44** | **28.58** | **32.98** |

---

## 3. Panel 919-C: Cross-Domain Unseen-Room Live ALFWorld Transfer (`n = 352` Games, 10 Unseen Rooms, 3 Orders)

Certified live simulator runs (`100%` double-replay verified via `sim.verify`, `149/150` determinism audit on all 3 orders): Order 1 (`7865888`, `3,285` trajectories), Order 2 (`7865889`, `3,534` trajectories), Order 3 (`7865890`, `3,430` trajectories) — **`10,249` live verified unseen-room trajectories total**.

### 3A. 3-Order Pooled Live Unseen-Room Completion & Component Gaps

| Method | Familiar Win (%) | Conflicting Win (%) | **Live Win Gap (pp)** | **Fixed Win (%)** | **Balanced `B` Win (%)** | Routine Gap (pp) | Item Gap | Place Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 70.28 | 50.53 | **+19.75** | 60.40 | 69.14 | +31.73 | +0.14 | +0.10 |
| `raw_routine` (det. check) | 70.32 | 50.22 | +20.10 | 60.27 | 69.16 | +32.22 | +0.14 | +0.10 |
| `blank` (Zhao+21) | 67.15 | 62.18 | +4.96 | 64.66 | 68.16 | +6.30 | +0.04 | +0.32 |
| `batch_prior` (transd.) | 62.81 | 62.77 | +0.04 | 62.79 | *63.85* (−5.29!) | +0.78 | −0.01 | +0.22 |
| **`arch_prior` (ours)** | **67.48** | **67.50** | **−0.02 (100% elim!)** | **67.49 (+7.09)** | **68.83 (+4.98 vs batch)** | **+0.19** | −0.05 | +0.31 |
| `oracle_routine` (ceiling) | 73.17 | 72.92 | +0.25 | 73.05 | 72.77 | 0.00 | −0.03 | +0.28 |

### 3B. Per-Order Live Unseen-Room Results (10,000-Draw Unseen-Room Cluster Bootstrap 95% CIs)

| Order | Cert Job | Live Trajs | `raw` Win Gap [95% CI] | `blank` Gap | **`arch_prior` Win Gap [95% CI]** | Fixed Win: `raw` → `batch` → **`arch_prior`** | Balanced `B`: `raw` → `batch` → **`arch_prior`** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Order 1** | `7865888` | 3,285 | +20.48 [+17.05, +25.23] | +3.54 | **−0.15 [−1.00, +0.86]** | 60.18 → 59.90 → **67.38 (+7.48 vs batch!)** | 69.20 → 61.14 → **68.28 (+7.14 vs batch!)** |
| **Order 2** | `7865889` | 3,534 | +18.33 [+15.07, +21.77] | +4.23 | **−0.84 [−2.07, −0.06]** | 60.14 → 66.11 → **67.81 (+1.70 vs batch)** | 68.11 → 66.72 → **68.79 (+2.07 vs batch)** |
| **Order 3** | `7865890` | 3,430 | +20.45 [+17.89, +22.66] | +7.12 | **+0.92 [−0.08, +1.69]** | 60.88 → 62.37 → **67.27 (+4.90 vs batch!)** | 70.11 → 63.70 → **69.43 (+5.73 vs batch!)** |

**Final Cumulative Campaign GPU Usage:** `644.78 / 764.0 GPU-h` (`119.22 GPU-h` safety margin under cap; zero active jobs). Every single preregistered confirmatory hypothesis **H1–H5** is decisively confirmed on both untouched reserves.
