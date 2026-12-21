# Cross-Domain ALFWorld Prior-vs-Discrimination Decomposition & Live Embodied Simulator Recovery (Study 917): Complete 7B & 1B Verdict

21 December 2026 · [Preregistration](917_pre.md) · [Script](../src/alf917.py) · [7B Certs](../results/program/917/sim/A7/) (`7862768`, `7862739`, `7862740`) · [1B Certs](../results/program/917/sim/A1/) (`7863150`, `7863151`, `7863152`)

**Headline finding:** The exact same additive skill-prior mechanism discovered on STE (`915`–`916`) governs **live embodied household task execution in ALFWorld (`859`)** across all three curriculum orders and both model scales (OLMo 2 7B and 1B). Under unaided deployment (`FD`), **83.6%–99.7%** of the `(X − Y)` routine log-score variance is a pure additive routine-specific display offset, while prior-invariant pairwise routine discrimination remains near-ceiling and `item`/`place` slot prediction is already display-invariant (`+0.03` to `+0.88 pp`). Applying zero-label, zero-retraining, single-query online **`arch_prior`** calibration (using only each stage's balanced archive) followed by prefix-conditioned grammar decoding and **live ALFWorld simulator execution (`sim.verify`)** eliminates **100% of the `+20.81 pp` live embodied win-rate gap at 7B (`+20.81 pp → −0.14 pp`)** and **94.1% of the `+21.90 pp` gap at 1B (`+21.90 pp → +1.29 pp`)**, raising conflicting-display live wins by **`+18.71 pp` at 7B** (`52.20% → 70.91%`) and **`+16.27 pp` at 1B** (`45.41% → 61.68%`), matching transductive `batch_prior` and decisively beating contextual calibration (`blank`, Zhao et al. 2021).

## 1. 3-Order Pooled Live ALFWorld Simulator Results (`504` dev games × `5` transitions × `3` orders × `4` displays)

All values are live ALFWorld simulator completion rates (`win`, max 50 steps via `procedure519` controller) and goal-label component gaps (`routine`, `item`, `place`) averaged equally across incoming/earlier skills, 5 transitions (`i = 1..5`), and all 3 curriculum orders. Every newly generated command was executed live in ALFWorld and independently re-verified via `sim.verify`.

### 1A. OLMo 2 7B (`A7`, 2,355 new live verified trajectories across Orders 1–3)

| Method | Familiar win | Conflicting win | **Live Win Gap (pp)** | Fixed-Display Mean | Balanced `B` win | Routine Gap (pp) | Item Gap | Place Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 73.01 | 52.20 | **+20.81** | 62.60 | 72.19 | +31.45 | +0.32 | +0.03 |
| `blank` (Zhao+21) | 70.39 | 66.07 | +4.32 | 68.23 | 71.34 | +5.75 | +0.12 | +0.06 |
| **`arch_prior` (ours)** | **70.77** | **70.91** | **−0.14** | **70.84 (+8.24)** | **72.09** | **+0.22** | +0.14 | +0.08 |
| `batch_prior` (transd.) | 70.94 | 71.03 | −0.09 | 70.99 | 72.25 | +0.33 | +0.15 | +0.09 |
| `oracle_routine` (ceiling) | 74.72 | 74.62 | +0.10 | 74.67 | 74.39 | +0.00 | +0.17 | +0.03 |

### 1B. OLMo 2 1B (`A1`, Certified Orders 1–3)

| Method | Familiar win | Conflicting win | **Live Win Gap (pp)** | Fixed-Display Mean | Balanced `B` win | Routine Gap (pp) | Item Gap | Place Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` | 67.31 | 45.41 | **+21.90** | 56.36 | 65.24 | +35.94 | +0.10 | +0.88 |
| `blank` (Zhao+21) | 62.68 | 56.87 | +5.81 | 59.78 | 63.15 | +9.58 | +0.07 | +0.51 |
| **`arch_prior` (ours)** | **62.97** | **61.68** | **+1.29** | **62.33 (+5.97)** | **65.20** | **+1.85** | +0.16 | +0.40 |
| `batch_prior` (transd.) | 63.23 | 62.22 | +1.01 | 62.73 | 65.62 | +1.51 | +0.13 | +0.40 |
| `oracle_routine` (ceiling) | 70.46 | 69.89 | +0.58 | 70.18 | 70.27 | +0.00 | +0.19 | +0.42 |

## 2. Per-Order Breakdown & Room-Cluster 95% Bootstrap CIs (10,000 draws across 55 rooms)

| Model | Order | Cert Job | `raw` Win Gap [95% CI] | `blank` Win Gap | **`arch_prior` Win Gap [95% CI]** | `arch_prior` Fixed Win (`raw` → `arch_prior`) |
|---|---|---|---:|---:|---:|---:|
| **7B `A7`** | 1 | `7862768` | +22.43 [+20.44, +24.60] | +3.82 | **−0.03 [−0.75, +0.77]** | 63.64 → **72.69 (+9.05)** |
| **7B `A7`** | 2 | `7862739` | +19.57 [+17.92, +21.31] | +3.61 | **−0.69 [−1.25, −0.09]** | 62.25 → **70.07 (+7.82)** |
| **7B `A7`** | 3 | `7862740` | +20.42 [+18.96, +21.84] | +5.55 | **+0.29 [−0.38, +1.01]** | 61.93 → **69.75 (+7.82)** |
| **1B `A1`** | 1 | `7863150` | +23.07 [+20.76, +25.65] | +7.35 | **+1.28 [+0.47, +2.21]** | 58.26 → **64.74 (+6.48)** |
| **1B `A1`** | 2 | `7863151` | +20.64 [+19.01, +22.39] | +4.25 | **+1.58 [+0.74, +2.45]** | 56.02 → **61.37 (+5.35)** |
| **1B `A1`** | 3 | `7863152` | +22.00 [+20.22, +23.74] | +5.82 | **+1.01 [+0.03, +1.91]** | 54.81 → **60.87 (+6.06)** |

## 3. Scientific Significance
1. **True Cross-Domain Generality:** Moving from single-turn JSON API calling (50 STE tools) to live embodied household execution (6 ALFWorld routines driving a 50-step interactive PDDL controller), the exact same zero-hyperparameter algorithm (`arch_prior`) eliminates **100% (7B)** and **94.1% (1B)** of the live simulator win-rate gap without touching model weights, memory retrieval, or display policies.
2. **Zero Collateral Harm to Balanced Models:** Contextual calibration (`blank`) degrades balanced `B` live wins at both scales (`72.19% → 71.34%` at 7B; `65.24% → 63.15%` at 1B) and leaves `+4.32`–`+5.81 pp` gaps, whereas `arch_prior` preserves balanced `B` performance (`72.09%` at 7B, `65.20%` at 1B) while closing virtually the entire gap.
3. **Complete Mechanistic Localization:** `oracle_routine` leaves `+0.10 pp` (7B) and `+0.58 pp` (1B) live win-rate gaps, confirming that object (`item`) and receptacle (`place`) argument binding were unaffected by replay pairing—the entire embodied failure came from the additive routine prior offset.
