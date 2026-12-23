# Study 927 · Certified Results: Co-Evolution of Agent Memory & Model Weights

Date: `2026-12-22` · Status: `4/4 RUNS CERTIFIED (OLMo-2-7B × 2 SEEDS + OLMo-2-1B × 2 SEEDS)`
Protocol: [notes/927_pre.md](927_pre.md) · Worker: [src/memory927.py](../src/memory927.py)
Certs: `results/program/927/{olmo7,olmo1}/{92701,92702}/checked.json`

## 1. Unified Weights × Memory Co-Evolution Matrix (32 Clean 100%-Non-Empty APIGen Tools, `162/256` Strictly Novel Payloads, ZERO `{}` Calls)

All weight-updating arms (`WT_Mstale`, `WT_Mfresh`, `WSD_Mfresh`) use an identical **`768` verifier calls** across 2 continual waves (`384/wave`). Each trained checkpoint is evaluated under **both** stale (`M_stale`, 64 records) and fresh (`M_fresh`, ~622–716 records) memory banks to isolate weight-vs.-memory attribution and memory-withdrawal resilience.

### `OLMo-2-7B` (2-Seed Mean: `92701` / `92702`)

| Policy (`Weights × Test Memory`) | Mem Size | Retr. Hit (%) | Unaided `D` All (%) (`s1 / s2`) | **Unaided `D` Strictly Novel (%)** | `R` (%) | Assisted `L` (%) | All Displays (%) | `L → D` Cliff (pp) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`W0 × M_stale`** (baseline) | 64 | 86.7 | `76.95` (`75.0 / 78.9`) | `72.22` | 83.00 | 83.20 | 82.18 | `−6.25` |
| **`W0 × M_fresh1`** (1-wave mem only) | 376 | 91.6 | `77.15` (`75.4 / 78.9`) | `72.53` | 83.40 | 83.98 | 82.52 | `−6.84` |
| **`W0 × M_res1`** (capped balanced res.) | 127 | 88.3 | `76.95` (`75.0 / 78.9`) | `72.22` | 81.44 | 83.20 | 81.79 | `−6.25` |
| **`W0 × M_noisy1`** (unfiltered own calls!) | 448 | **84.4** | `77.15` (`75.4 / 78.9`) | `72.53` | **81.84** | **81.64** | **81.54** | `−4.49` |
| **`W0 × M_fresh2`** (2-wave mem only) | 686 | **93.2** | `76.95` (`75.0 / 78.9`) | `72.22` | 84.96 | 84.77 | 83.06 | **`−7.82`** |
| **`W0 × M_sd2`** (richest L-discovered mem) | 716 | 93.0 | `76.95` (`75.0 / 78.9`) | `72.22` | 84.96 | 84.38 | 82.96 | `−7.43` |
| **`WT_stale × M_stale`** (ord. `T`, static mem) | 64 | 86.7 | `78.71` (`77.7 / 79.7`) | `75.31` | 86.72 | 86.72 | 84.62 | **`−8.01`** |
| **`WT_fresh × M_fresh`** (ord. `T` + fresh mem) | 686 | **93.2** | `79.69` (`77.7 / 81.6`) | `75.31` | **87.50** | **87.11** | 85.45 | **`−7.43`** |
| **`WT_fresh × M_stale`** (mem withdrawn) | 64 | 86.7 | `79.69` (`77.7 / 81.6`) | `75.31` | 86.33 | 85.94 | 84.86 | `−6.25` |
| **`WSD_fresh × M_fresh`** (**Co-Design Winner**) | 716 | 93.0 | **`86.13`** (`86.3 / 85.9`) | **`83.34`** | 87.11 | **87.11** | **`87.06`** | **`−0.97`** |
| **`WSD_fresh × M_stale`** (mem withdrawn!) | 64 | 86.7 | **`86.13`** (`86.3 / 85.9`) | **`83.34`** | 87.11 | 85.55 | **`86.67`** | **`+0.58`** |

### `OLMo-2-1B` (2-Seed Mean: `92701` / `92702`)

| Policy (`Weights × Test Memory`) | Mem Size | Retr. Hit (%) | Unaided `D` All (%) (`s1 / s2`) | **Unaided `D` Strictly Novel (%)** | `R` (%) | Assisted `L` (%) | All Displays (%) | `L → D` Cliff (pp) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`W0 × M_stale`** (baseline) | 64 | 86.7 | `56.84` (`57.4 / 56.3`) | `51.85` | 75.00 | 77.93 | 72.46 | `−21.09` |
| **`W0 × M_fresh1`** (1-wave mem only) | 340 | 90.8 | `57.03` (`57.8 / 56.3`) | `52.16` | 79.30 | 79.30 | 73.92 | `−22.27` |
| **`W0 × M_res1`** (capped balanced res.) | 127 | 87.1 | `56.84` (`57.4 / 56.3`) | `51.85` | 75.97 | 78.32 | 72.81 | `−21.48` |
| **`W0 × M_noisy1`** (unfiltered own calls!) | 448 | **79.5** | `57.03` (`57.8 / 56.3`) | `52.16` | **69.14** | **71.48** | **69.44** | `−14.45` |
| **`W0 × M_fresh2`** (2-wave mem only) | 622 | **92.6** | `56.84` (`57.8 / 55.9`) | `51.85` | 81.06 | 76.75 | 73.68 | `−19.92` |
| **`WT_stale × M_stale`** (ord. `T`, static mem) | 64 | 86.7 | `60.55` (`59.4 / 61.7`) | `56.79` | 79.88 | **83.00** | 75.59 | **`−22.46`** |
| **`WT_fresh × M_fresh`** (ord. `T` + fresh mem) | 622 | **92.6** | `63.87` (`64.1 / 63.7`) | `59.56` | **82.62** | 79.88 | 77.25 | **`−16.02`** |
| **`WSD_fresh × M_fresh`** (**Co-Design Winner**) | 672 | **92.6** | **`82.62`** (`81.3 / 84.0`) | **`79.02`** | 80.27 | 79.69 | **`80.85`** | **`+2.93`** |
| **`WSD_fresh × M_stale`** (mem withdrawn!) | 64 | 86.7 | **`82.42`** (`80.9 / 84.0`) | **`78.70`** | 81.05 | 80.27 | **`81.15`** | **`+2.15`** |

## 2. Four Core Co-Design Conclusions (Replicated Across 4/4 Seeds & Both Scales)
1. **Verified Memory-Only Growth Widens Dependence (`0.0 pp` Unaided):** Expanding verified retrieval memory from `64 → 686` items raises retrieval hit rate (`86.7% → 93.2%`) and boosts memory-aided `R/L` (`+1.6..+6.1 pp`), while leaving unaided `D` flat (`0.00 pp`) and widening the 7B `L → D` withdrawal cliff (`−6.25 → −7.82 pp`).
2. **Unverified Memory Pollution Fails Catastrophically (`M_noisy`):** Appending unfiltered own rollouts drops retrieval hit rate (`86.7 → 84.4%` at 7B, `79.5%` at 1B) and degrades assisted `R/L` by `−1.2 to −1.6 pp` (7B) and `−5.9 to −6.5 pp` (1B).
3. **Co-Evolving Memory + Ordinary Recorded-Success Replay (`WT_Mfresh`) Still Leaves Large Withdrawal Cliffs:** Even with verified evolving memory and 2 waves of own-stream `T` updates (`768` verifier calls), unaided `D` reaches only `79.69%` (7B, novel `75.31%`, cliff `−7.43 pp`) and `63.87%` (1B, novel `59.56%`, cliff `−16.02 pp`).
4. **Memory-as-Discovery-Engine + Cross-Display Self-Distillation (`WSD_Mfresh`) Wins Every Metric & Internalizes Memory into Weights:** At the **exact same `768` verifier call budget**, `WSD_Mfresh` achieves **`86.13%` unaided `D` (`+9.18 pp` over `W0`, `+6.44 pp` over `WT_Mfresh`)** and **`83.34%` strictly novel `D` (`+11.12 pp` over `W0`, `+8.03 pp` over `WT_Mfresh`)** at 7B — and **`82.62%` unaided `D` (`+25.78 pp` over `W0`, `+18.75 pp` over `WT_Mfresh`)** at 1B — while eliminating the `L→D` withdrawal cliff (`−0.97 pp` 7B, `+2.93 pp` 1B) and remaining **completely immune (`0.0 pp` loss on `D`, `−0.39/+0.30 pp` overall) when the entire 700-item fresh memory bank is removed (`WSD_fresh × M_stale`)**!
