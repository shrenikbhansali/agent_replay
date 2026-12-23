# Studies 921-APIGen & 922-APIGen · Certified Results: 100%-Non-Empty Multi-Parameter Self-Training & Direct GPU Crossed Selector/Executor Decomposition

Date: `2026-12-22` · Status: `10/10 RUNS CERTIFIED (100% — 5/5 7B + 5/5 1B)`
Protocol: [notes/921_apigen_pre.md](921_apigen_pre.md) · Workers: [src/apigen921.py](../src/apigen921.py), [src/recross_apigen.py](../src/recross_apigen.py)
Certs: `results/program/921_apigen/{olmo1,olmo7}/*/*/checked.json` · Cross Cert (early 7B): `results/program/921_apigen_cross/olmo7_7876991_checked.json`

## 1. Motivation & Experimental Purity
Study `920` showed that 83% of the exploratory STE 7B `U2` unaided execution gain (`+4.69 pp`) came from 0-argument `empty {}` calls (`+10.41 pp`), while non-empty STE calls were flat (`+1.01 / +2.19 pp`). Study `921-APIGen` runs the exact continual-learning and self-training pipeline on **32 clean 100%-non-empty multi-parameter APIGen/xLAM tools (`1,280` unique requests, ZERO `{}` calls, ZERO overlap with held-out `single265`, and `162/256` = 63.3% strictly novel held-out payloads absent from all teaching and practice waves)**.

## 2. Free-Generation Self-Training Results (`10/10` Certified — Both 7B & 1B, Exact Multi-Parameter Match)

| Model & Run | Movable W1 (`tools`) | `aligned T−I` (pp) | `I−T` / `U−T` all (pp) | `0` (`D` / `all`) | `T2` (`D` / `all`) | **`U2` (`D` / `all`)** | `U2 − T2` Unaided `D` |
|---|---:|---:|---:|---|---|---|---:|
| **`olmo7 92101 B`** (bal) | 59 (`20/32`) | `+4.69` | `+0.98 / +1.47` | `77.7 / 81.6` | `82.4 / 85.6` | **`87.5 / 87.0`** | **`+5.08 pp`** |
| **`olmo7 92102 B`** (bal) | 48 (`16/32`) | `+1.95` | `+0.88 / +1.17` | `72.3 / 79.0` | `80.5 / 85.4` | **`87.1 / 87.1`** | **`+6.64 pp`** |
| **`olmo7 92103 B`** (bal) | 58 (`20/32`) | `+3.13` | `+0.59 / +1.66` | `76.2 / 80.6` | `82.0 / 84.7` | **`84.8 / 85.7`** | **`+2.74 pp`** |
| **`olmo7 92101 X1`** (bias) | 78 (`21/32`) | `+5.06` | `+0.98 / +1.95` | `68.0 / 80.1` | `80.5 / 85.4` | **`84.8 / 87.2`** | **`+4.30 pp`** |
| **`olmo7 92101 Y1`** (bias) | 91 (`21/32`) | `+5.95` | `+2.05 / +3.03` | `68.0 / 79.4` | `76.6 / 84.5` | **`84.8 / 86.2`** | **`+8.20 pp`** |
| **7B 5-Run Mean (`3B + 2XY`)** | **66.8** | **`+4.16` (`B: +3.26`)** | **`+1.10 / +1.86`** | **`72.4 / 80.1`** | **`80.4 / 85.1`** | **`85.8 / 86.6`** | **`+5.39 pp` (`5/5`)** |
| **`olmo1 92101 B`** (bal) | 104 (`25/32`) | **`+6.50`** | `+3.42 / +5.47` | `54.7 / 73.2` | `70.7 / 79.7` | **`82.4 / 83.2`** | **`+11.72 pp`** |
| **`olmo1 92102 B`** (bal) | 96 (`25/32`) | **`+4.50`** | `+2.15 / +4.59` | `58.2 / 73.8` | `69.1 / 80.1` | **`82.0 / 84.1`** | **`+12.89 pp`** |
| **`olmo1 92103 B`** (bal) | 80 (`24/32`) | **`+3.91`** | `+2.05 / +4.39` | `55.5 / 72.1` | `66.4 / 78.9` | **`82.4 / 82.9`** | **`+16.01 pp`** |
| **`olmo1 92101 X1`** (bias) | 106 (`28/32`) | **`+7.14`** | `+1.76 / +4.59` | `58.6 / 73.2` | `75.0 / 81.2` | **`84.8 / 85.2`** | **`+9.77 pp`** |
| **`olmo1 92101 Y1`** (bias) | 107 (`27/32`) | **`+9.03`** | `+4.39 / +6.74` | `54.7 / 71.9` | `63.7 / 77.1` | **`81.6 / 83.4`** | **`+17.97 pp`** |
| **1B 5-Run Mean (`3B + 2XY`)** | **98.6** | **`+6.22` (`B: +4.97`)** | **`+2.75 / +5.16`** | **`56.3 / 72.8`** | **`69.0 / 79.4`** | **`82.6 / 83.8`** | **`+13.67 pp` (`5/5`)** |

*Note:* **10/10 certified runs** show strictly positive `aligned T−I` (`+1.95` to `+9.03 pp`) AND strictly positive `U2 − T2` unaided `D` gains (`+2.74` to `+8.20 pp` at 7B; **`+9.77` to `+17.97 pp`** at 1B).

## 3. Crown-Jewel Direct GPU Crossed Selector × Executor Decomposition `V(00), V(10), V(01), V(11)` (`Arch-PMD` Selector, Unaided `D`, Strictly Novel Non-Empty Payloads `n = 162`, BPE-Safe Prefix Continuation)

| Model & Run | `V(00)` | `U2` `V(01)` (new exec!) | `U2` `V(11)` | **`U2` Novel Exec (pp)** | `U2` Sel (pp) | **`T2` Novel Exec (pp)** | **`U2 − T2` Novel Exec** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`olmo7 92101 B`** | 74.69 | **83.33** | 84.57 | **`+8.64`** | `+1.23` | `+3.70` | **`+4.94 pp`** |
| **`olmo7 92102 B`** | 72.22 | **83.95** | 84.57 | **`+11.73`** | `+0.62` | `+7.41` | **`+4.32 pp`** |
| **`olmo7 92103 B`** | 74.69 | **82.10** | 81.48 | **`+7.41`** | `−0.62` | `+5.56` | **`+1.85 pp`** |
| **`olmo7 92101 X1`** | 72.84 | **82.10** | 82.10 | **`+9.26`** | `0.00` | `+4.94` | **`+4.32 pp`** |
| **`olmo7 92101 Y1`** | 67.90 | **80.25** | 79.01 | **`+12.35`** | `−1.23` | `+6.17` | **`+6.18 pp`** |
| **7B 5-Run Mean** | **72.47** | **82.35** | **82.35** | **`+9.88` (`100%`)** | **`0.00`** | **`+5.56`** | **`+4.32 pp` (`5/5`)** |
| **`olmo1 92101 B`** | 60.49 | **79.01** | 77.78 | **`+18.52`** | `−1.23` | `+11.42` | **`+7.10 pp`** |
| **`olmo1 92102 B`** | 56.79 | **77.78** | 77.78 | **`+20.99`** | `0.00` | `+11.42` | **`+9.57 pp`** |
| **`olmo1 92103 B`** | 60.49 | **75.93** | 75.93 | **`+15.74`** | `0.00` | `+4.94` | **`+10.80 pp`** |
| **`olmo1 92101 X1`** | 63.58 | **79.01** | 78.40 | **`+15.74`** | `−0.62` | `+5.56` | **`+10.18 pp`** |
| **`olmo1 92101 Y1`** | 59.26 | **76.54** | 75.93 | **`+17.90`** | `−0.62` | `+7.72` | **`+10.18 pp`** |
| **1B 5-Run Mean** | **60.12** | **77.65** | **77.16** | **`+17.78`** | **`−0.49`** | **`+8.21`** | **`+9.57 pp` (`5/5`)** |

## 4. Scientific Takeaway
1. **Decisive Answer to Study `920` (10/10 Replicated):** Across **all 10 independent runs (`5` at 7B + `5` at 1B)** with ZERO `{}` calls, verified self-training produces massive, pure conditional execution gains on strictly novel multi-parameter payloads: **`+9.88 pp` mean at 7B** (`sel = 0.00 pp`, **100.0% execution!**) and **`+17.78 pp` mean at 1B** (`sel = −0.49 pp`).
2. **Uniform Cross-Display Replay (`U2`) Specifically Unlocks Novel Execution (10/10):** `U2` beats recorded imitation (`T2`) in strictly-novel conditional execution on **10/10 runs** (`+4.32 pp` mean at 7B [`1.78×` `T2`], **`+9.57 pp` mean at 1B [`2.17×` `T2`]!**).
3. **Movable Pairing Mass Law:** On APIGen, `48–107/384` records (`13–28%`) carry movable pairing credit (`DL ≠ FR`), vs. only `21–24/368` (`6%`) on balanced 7B STE — explaining why APIGen shows consistent positive `aligned T−I` (`+3.26 pp` 7B `B`, `+4.97 pp` 1B `B`, `10/10` positive) while balanced 7B STE factorial is null (`+0.37 pp`).
4. **Methodology note:** An initial BPE-boundary bug in `apigen921.py` oracle-prefix concatenation (`tool_name + " {"` split OLMo's `' {"'` token) was diagnosed via `outputs.json`, cleanly fixed in [src/recross_apigen.py](../src/recross_apigen.py) for the first 3 7B runs (`7876991`), and patched directly into [src/apigen921.py](../src/apigen921.py) before running `olmo7 B1b`, `olmo7 Y1`, and all 5 `olmo1` runs.
