# Study 921 (STE) · Certified Results: 12 Independent Parents, 5-Run One-Attempt Own-Stream Policy Reversal, & Complete 8-Run Factorial Matrix

Date: `2026-12-22` · Status: `100% CERTIFIED (12/12 PARENTS + 5/5 ONE-ATTEMPT OWN-STREAMS + 8/8 FACTORIALS)`
Protocols: [notes/921_parents_pre.md](921_parents_pre.md), [notes/921_stream_pre.md](921_stream_pre.md)
Workers: [src/parent921.py](../src/parent921.py), [src/stream921.py](../src/stream921.py)
Certs: `results/program/921/{parents,one_attempt,factorial}/*/*/*/checked.json`

## 1. Independent Parent Initializations (`12/12` Certified)
- **`OLMo-2-1B` (`B` × `92101–92103`)** and **`OLMo-2-7B` (`B, X1, Y1` × `92101–92103`)**: all 12 fits trained under the exact 833 schedule (`264` steps, H100 `serve834` routine) and independently verified on CPU with 12 distinct final adapter SHA-256 digests and call hashes.

## 2. Realistic 1-Attempt Own-Stream Self-Training (`5/5` Certified — Replicated 3/3 Deployment Policy Reversal from Unbiased Balanced Starts!)
Each policy collects 1 random display per request on Wave 1 (`368` STE requests), updates weights on verified successes, and collects its **own** Wave-2 stream (`368` requests) and updates again — evaluated on the `800`-question STE development panel (`3,200` evaluations across `D, F, R, L`):

| Parent (`olmo7`) | Policy | Unaided `D` (%) | `F` (%) | `R` (%) | Assisted `L` (%) | All Displays (%) | `L → D` Cliff (pp) | `U − T` on `D` (pp) | `U − fresh` on `D` (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`92101 B`** (bal) | `frozen` (`0`) | 54.00 | 51.62 | 54.87 | 53.25 | 53.44 | `+0.75` | — | — |
| | `stream_T` | **45.50** | 53.50 | 54.62 | **55.38** | 52.25 | **`−9.87`** | — | — |
| | `stream_fresh` | 52.62 | 50.50 | 56.50 | 56.12 | 53.94 | `−3.50` | — | — |
| | **`stream_U`** | **53.87** | 52.25 | 56.12 | **55.75** | **54.50** | **`−1.88`** | **`+8.37`** | **`+1.25`** |
| **`92102 B`** (bal) | `frozen` (`0`) | 52.75 | 51.38 | 55.00 | 53.37 | 53.12 | `−0.62` | — | — |
| | `stream_T` | **49.75** | 50.12 | 54.50 | **55.25** | 52.41 | **`−5.50`** | — | — |
| | `stream_fresh` | 47.00 | 48.88 | 54.25 | 53.00 | 50.78 | `−6.00` | — | — |
| | **`stream_U`** | **52.00** | 48.75 | 53.12 | 52.75 | 51.66 | **`−0.75`** | **`+2.25`** | **`+5.00`** |
| **`92103 B`** (bal) | `frozen` (`0`) | 53.37 | 51.25 | 54.50 | 53.25 | 53.09 | `+0.12` | — | — |
| | `stream_T` | **51.25** | 50.62 | 56.25 | **55.25** | 53.34 | **`−4.00`** | — | — |
| | `stream_fresh` | 53.00 | 54.62 | 54.37 | 54.25 | 54.06 | `−1.25` | — | — |
| | **`stream_U`** | **56.00** | 54.62 | 58.13 | **57.38** | **56.53** | **`−1.37`** | **`+4.75`** | **`+3.00`** |
| **`92101 X1`** (bias) | `frozen` (`0`) | 44.25 | 46.50 | 51.88 | 53.25 | 48.97 | `−9.00` | — | — |
| | `stream_T` | 47.38 | 48.25 | 54.62 | 54.62 | 51.22 | `−7.25` | — | — |
| | `stream_fresh` | 46.00 | 49.88 | 54.50 | 55.38 | 51.44 | `−9.37` | — | — |
| | **`stream_U`** | **54.50** | 53.50 | 56.88 | **56.88** | **55.44** | **`−2.37`** | **`+7.12`** | **`+8.50`** |
| **`92101 Y1`** (bias) | `frozen` (`0`) | 46.25 | 48.75 | 52.38 | 52.00 | 49.84 | `−5.75` | — | — |
| | `stream_T` | 44.62 | 52.88 | 54.00 | 55.12 | 51.66 | **`−10.50`** | — | — |
| | `stream_fresh` | 48.50 | 50.38 | 51.88 | 54.25 | 51.25 | `−5.75` | — | — |
| | **`stream_U`** | **52.25** | 52.12 | 55.00 | **55.12** | **53.62** | **`−2.88`** | **`+7.63`** | **`+3.75`** |
| **3-Seed Bal Mean** | `frozen` → `stream_T` → **`stream_U`** | `53.37` → **`48.83`** → **`53.96`** | `51.42` → `51.41` → `51.87` | `54.79` → `55.12` → `55.79` | `53.29` → **`55.29`** → **`55.29`** | `53.22` → `52.67` → **`54.23`** | `+0.08` → **`−6.46`** → **`−1.33`** | **`+5.12`** (`3/3`) | **`+3.08`** (`3/3`) |
| **All 5-Run Mean** | `stream_T` vs **`stream_U`** | `47.70` vs **`53.72`** | `51.07` vs `52.25` | `54.80` vs `55.85` | `55.12` vs **`55.58`** | `52.18` vs **`54.35`** | **`−7.42`** vs **`−1.85`** | **`+6.02`** (`5/5`) | **`+4.30`** (`5/5`) |

**Headline Deployment Policy Reversal (`3/3` Unbiased Balanced Seeds):**
- Starting from an unbiased balanced parent with ZERO withdrawal cliff (`L = 53.29%`, `D = 53.37%`, `L→D = +0.08 pp`), ordinary 1-attempt recorded-success self-training (`stream_T`) **improves assisted `L` on 3/3 seeds (`+2.00 pp` mean: `53.29 → 55.29%`)**, so a team selecting by assisted `L` ranking prefers `stream_T` over frozen `0`.
- Yet under withdrawal (`D`), `stream_T` **crashes below the frozen starting parent on 3/3 seeds (`−4.54 pp` mean: `53.37 → 48.83%`)**, manufacturing a **`−6.46 pp`** withdrawal cliff out of thin air!
- Uniform cross-display replay (`stream_U`) matches `stream_T` under assisted `L` (`55.29%`), beats `stream_T` unaided on **5/5 runs (`+5.12 pp` balanced, `+6.02 pp` overall)**, beats single-draw `stream_fresh` on **5/5 runs (`+3.08 pp` balanced, `+4.30 pp` overall)**, and cuts the `L→D` cliff by **75–79%** (`−7.42 → −1.85 pp`).

## 3. Complete 8-Run Four-Display STE Factorial (`8/8` Certified: `7B B×3, X1, Y1` + `1B B×3`)

| Run | Movable W1 (`tools`) | `aligned T−I` (pp) | `aligned T−C` (pp) | `I−T` all (pp) | `U−T` all (pp) | `T−T_rep` noise (pp) | `0 → T2 → U2` `all` (%) | `0 → T2 → U2` `D` (%) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`olmo7 92101 B`** (bal) | 24 (`19/46`) | `−0.66` | `−0.66` | `−0.38` | `−0.19` | `+0.88` | `53.44 → 56.06 → 57.03` | `54.00 → 57.00 → 56.38` |
| **`olmo7 92102 B`** (bal) | 21 (`18/46`) | `+1.39` | `+0.87` | `+0.81` | `+0.97` | `+0.09` | `53.12 → 56.03 → 56.91` | `52.75 → 55.50 → 56.50` |
| **`olmo7 92103 B`** (bal) | 22 (`17/46`) | `+0.37` | `+0.37` | `−0.19` | `+0.16` | `+0.12` | `53.09 → 57.53 → 56.91` | `53.37 → 57.00 → 57.25` |
| **7B Bal Mean (`n=3`)** | **22.3 (`6.1%`)** | **`+0.37`** | **`+0.19`** | **`+0.08`** | **`+0.31`** | **`+0.36`** | **`53.22 → 56.54 → 56.95`** | **`53.37 → 56.50 → 56.71`** |
| **`olmo1 92101 B`** (bal) | 45 (`21/46`) | **`+2.53`** | `+2.53` | `+1.03` | `+1.97` | `+1.72` | `46.41 → 51.12 → 52.34` | `44.00 → 49.12 → 50.75` |
| **`olmo1 92102 B`** (bal) | 41 (`20/46`) | **`+6.56`** | `+5.47` | `+1.69` | `+2.00` | `+0.41` | `46.22 → 49.03 → 51.75` | `44.38 → 46.12 → 50.12` |
| **`olmo1 92103 B`** (bal) | 44 (`21/46`) | **`+3.27`** | `+1.64` | `+0.12` | `+1.78` | `+2.06` | `46.44 → 51.62 → 53.66` | `44.25 → 50.75 → 53.62` |
| **1B Bal Mean (`n=3`)** | **43.3 (`11.8%`)** | **`+4.12`** (`3/3`) | **`+3.21`** | **`+0.95`** | **`+1.92`** | **`+1.40`** | **`46.36 → 50.59 → 52.58`** | **`44.21 → 48.66 → 51.50`** |
| **`olmo7 92101 X1`** (bias) | 76 (`25/46`) | **`+7.00`** | `+4.38` | `+1.78` | `+1.59` | `0.00` | `48.97 → 54.94 → 55.38` | `44.25 → 51.50 → 53.75` |
| **`olmo7 92101 Y1`** (bias) | 61 (`18/46`) | **`+11.11`** | `+8.85` | `+2.00` | `+3.00` | `+0.41` | `49.84 → 52.78 → 58.44` | `46.25 → 46.88 → 59.75` |
| **7B Biased Mean (`n=2`)** | **68.5 (`18.6%`)** | **`+9.06`** (`2/2`) | **`+6.62`** | **`+1.89`** | **`+2.30`** | **`+0.21`** | **`49.41 → 53.86 → 56.91`** | **`45.25 → 49.19 → 56.75`** |

## 4. Unified Law Across All `921` Factorial & Own-Stream Regimes
1. **Movable Pairing Mass Governs Within-Record Interaction (`aligned T−I`):** Across 8 STE factorials + 9 APIGen factorials, `aligned T−I` scales smoothly with movable pairing mass (`DL ≠ FR`): `6.1%` movable (`7B STE B`) $\to$ `+0.37 pp` (null, within repeat noise `0.36 pp`); `11.8%` movable (`1B STE B`) $\to$ **`+4.12 pp`** (`3/3` positive); `18.6%` movable (`7B STE X1/Y1`) $\to$ **`+9.06 pp`** (`2/2` positive); `13–28%` movable (`APIGen 1B/7B`) $\to$ **`+1.95` to `+9.03 pp`** (`9/9` positive).
2. **Marginal Display Starvation Drives Reversal Even When Within-Record Interaction Is Null:** Even on `7B STE B` where the 4-display interaction is `+0.37 pp`, realistic 1-attempt own-stream collection (`Section 2`) produces a **3/3 replicated deployment policy reversal** (`stream_T` gains `+2.00 pp` aided while crashing `−4.54 pp` unaided), and `stream_U` resolves both mechanisms simultaneously (`+5.12 to +6.02 pp` over `stream_T` unaided, `5/5` wins).
