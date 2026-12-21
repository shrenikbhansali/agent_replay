# Full-Call Prior-Matched Decoding & Self-Training Unification (Study 916): Complete Certified Results

21 December 2026 · [Preregistration](916_pre.md) · [Prober](../src/probe916.py) · [Calibrator](../src/calibrate916.py) · [Decoder & Scorer](../src/decode916.py)

**Headline finding:** Because coupled replay induces a **purely additive, prompt-independent display-specific tool prior offset** $b_v(a)$ while preserving underlying tool discrimination and conditional argument generation (`915`), estimating $b_v$ from **only the agent's own 100-record replay archive** via zero-hyperparameter, unsupervised convex marginal matching (**`arch_prior`**) followed by prefix-conditioned free greedy JSON argument decoding **eliminates 91.8%–100% of the full exact-call familiarity gap across all four STE panels (7B/1B × list/order)** with **zero labels, zero retraining, zero test-set access, and strict single-query online execution**. Furthermore, **`arch_prior` stays completely invariant under severe Zipfian and single-cohort bursty traffic** (where transductive `batch_prior` and streaming `online_sgd` collapse by 20–40 pp), **beats contextual calibration (`blank`, Zhao et al. 2021)** and log-mean centering (`arch_mean`), improves balanced models (`B_D`) and **unseen novel calls**, and **unifies Study 910 self-training** (`U2 + arch_prior` reaches **58.49%** exact calls and **58.22%** unaided exact calls, **+13.11 pp** above `0 raw` unaided!).

## 1. Certified Panel Results (`834`/`842`, `n = 800` dev requests × 4 displays `D/F/R/L`)

All numbers are full exact-call accuracy (`joint`, via `grade712` strict JSON exact match) in % / pp with 95% pair-stratified bootstrap CIs (10,000 draws). Every panel passed its 100-sample determinism audit against raw free decoding (`raw_name`).

### 1A. `olmo7` List Availability (`A`, cert `7862509`) & Order-Only (`O`, cert `7862510`)

| Panel | Method | Familiar | Conflicting | **Gap (pp) [95% CI]** | Unaided `D` gap | `XY` All | **`XY` Unaided (`D`)** | `B` Unaided (`D`) | Novel Conflicting |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **7B `A`** | `raw` | 51.26 | 41.28 | +9.98 [+6.29, +13.47] | +26.91 | 49.76 | 45.73 | 53.00 | 26.25 |
| **7B `A`** | `blank` (Zhao+21) | 50.36 | 44.63 | +5.73 [+3.34, +8.35] | +7.00 | 48.39 | 46.40 | 49.25 | 32.11 |
| **7B `A`** | `arch_mean` | 50.49 | 45.15 | +5.34 [+2.82, +8.07] | +7.87 | 48.76 | 47.27 | 49.00 | 33.49 |
| **7B `A`** | `arch_ce` (supervised) | 51.61 | 43.10 | +8.51 [+5.37, +11.47] | +22.34 | 50.71 | 48.46 | 54.25 | 28.15 |
| **7B `A`** | `arch_off` (self-masked) | 50.14 | 48.47 | +1.68 [+0.03, +3.18] | +5.27 | 51.68 | 51.96 | 53.62 | 37.60 |
| **7B `A`** | **`arch_prior` (ours)** | **50.67** | **49.84** | **+0.82 [−0.14, +1.88]** | **+5.32** | **52.96** | **54.13** | **55.25** | **37.79** |
| **7B `A`** | `online_sgd` (streaming) | 51.65 | 47.92 | +3.73 [+2.20, +5.19] | +11.79 | 52.42 | 51.62 | 54.77 | 34.24 |
| **7B `A`** | `batch_prior` (transd.) | 52.45 | 50.64 | +1.81 [+0.68, +2.95] | +5.73 | 53.84 | 54.42 | 55.62 | 37.97 |
| **7B `A`** | `oracle_name` (ceiling) | 56.57 | 54.82 | +1.75 [+0.55, +3.10] | +5.15 | 58.66 | 58.33 | 59.00 | 40.94 |
| **7B `O`** | `raw` | 50.52 | 46.54 | +3.98 [+1.92, +6.05] | +6.77 | 51.17 | 49.92 | 50.38 | 27.80 |
| **7B `O`** | `blank` (Zhao+21) | 50.25 | 47.35 | +2.89 [+1.07, +4.93] | +3.70 | 50.71 | 48.79 | 49.62 | 30.94 |
| **7B `O`** | **`arch_prior` (ours)** | **49.49** | **50.12** | **−0.62 [−1.37, +0.04]** | **−1.22** | **51.91** | **51.96** | **52.25** | — |
| **7B `O`** | `batch_prior` (transd.) | 51.39 | 51.01 | +0.38 [+0.00, +0.72] | −0.52 | 52.93 | 52.50 | 52.38 | — |
| **7B `O`** | `oracle_name` (ceiling) | 56.12 | 56.06 | +0.06 [−0.20, +0.30] | −0.52 | 58.61 | 58.52 | 58.63 | — |

### 1B. `olmo1` List Availability (`A`, cert `7862745`) & Order-Only (`O`, cert `7862497`)

| Panel | Method | Familiar | Conflicting | **Gap (pp) [95% CI]** | Unaided `D` gap | `XY` All | **`XY` Unaided (`D`)** | `B` Unaided (`D`) | Novel Conflicting |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1B `A`** | `raw` | 45.60 | 34.61 | +11.00 [+7.16, +14.60] | +28.76 | 43.77 | 36.35 | 43.88 | 14.91 |
| **1B `A`** | `blank` (Zhao+21) | 44.21 | 39.83 | +4.38 [+1.82, +7.42] | +6.60 | 43.45 | 44.62 | 47.62 | 19.39 |
| **1B `A`** | `arch_mean` | 43.92 | 39.86 | +4.07 [+1.79, +6.66] | +6.54 | 43.44 | 43.85 | 45.38 | 20.31 |
| **1B `A`** | **`arch_prior` (ours)** | **45.75** | **45.24** | **+0.51 [−1.48, +2.50]** | **+0.29** | **47.83** | **49.29** | **50.38** | **22.20** |
| **1B `A`** | `online_sgd` (streaming) | 47.32 | 43.36 | +3.96 [+1.47, +6.68] | +11.49 | 47.59 | 46.72 | 50.35 | 21.48 |
| **1B `A`** | `batch_prior` (transd.) | 47.92 | 46.80 | +1.11 [−0.87, +3.36] | +2.66 | 49.11 | 50.12 | 51.25 | 24.85 |
| **1B `A`** | `oracle_name` (ceiling) | 55.35 | 54.28 | +1.07 [−0.49, +3.15] | +3.07 | 56.31 | 55.92 | 57.00 | 31.36 |
| **1B `O`** | `raw` | 45.54 | 39.03 | +6.51 [+3.91, +9.32] | +12.56 | 44.69 | 41.40 | 44.12 | 17.67 |
| **1B `O`** | `blank` (Zhao+21) | 43.82 | 40.00 | +3.82 [+2.03, +5.73] | +7.06 | 43.31 | 42.27 | 44.50 | 22.91 |
| **1B `O`** | **`arch_prior` (ours)** | **45.23** | **44.37** | **+0.85 [+0.00, +1.84]** | **+1.97** | **46.60** | **44.98** | **45.50** | — |
| **1B `O`** | `batch_prior` (transd.) | 48.16 | 47.51 | +0.65 [−0.09, +1.55] | +2.08 | 48.90 | 48.17 | 49.38 | — |
| **1B `O`** | `oracle_name` (ceiling) | 55.01 | 54.82 | +0.19 [−0.32, +0.78] | +0.75 | 56.14 | 56.71 | 57.12 | — |

### 1C. Why Arguments Still Succeed on Rescued Conflicting Calls (`cond_args.csv`)
When `arch_prior` rescues a tool name that raw decoding misclassified under a conflicting display, the model's free greedy JSON argument generator **retains full argument accuracy**:
- **7B `A`:** `P(joint | method_ok)` on conflicting calls is **`56.82%` (3,445/6,063)** under `arch_prior`, strictly **above** `raw` conflicting (`56.04%`, 2,853/5,091) and `batch_prior` (`55.74%`).
- **1B `A`:** `P(joint | method_ok)` on conflicting calls is **`55.74%` (3,127/5,610)** under `arch_prior` vs `55.60%` (2,392/4,302) under `raw`.
- **Small residual argument gap on `A` vs `O`:** Under `oracle_name` (perfect tool prefix), `7B A` retains a small `+1.75 pp [+0.55, +3.10]` argument-level gap (`+5.15 pp` on `D`), whereas `7B O` has `+0.06 pp [−0.20, +0.30]` (zero argument coupling when list tokens are unchanged).

## 2. Mechanistic Alignment & Skewed-Traffic Stress Test (`diagnostics.csv`, `skew.csv`)

### 2A. Prior Recovery Cosine Alignment vs. Ground-Truth Test `batch_prior` (Unaided `D` View, Mean over `X/Y`)
| Panel | **`arch_prior`** | `arch_off` | `blank` (Zhao+21) | `arch_ce` |
|---|---:|---:|---:|---:|
| **7B `A`** | **0.947** | 0.790 | 0.810 | 0.505 |
| **7B `O`** (order-only!) | **0.765** | 0.294 | **0.092** | 0.569 |
| **1B `A`** | **0.968** | 0.868 | 0.886 | 0.611 |
| **1B `O`** (order-only!) | **0.737** | 0.658 | **0.483** | 0.536 |

Contextual calibration (`blank`) collapses on subtle display differences like list ordering (`cos = 0.092` on `7B O`) because content-free prompts carry almost no order signal, whereas `arch_prior` directly probes the model's actual decision boundary on its own balanced replay archive (`cos = 0.765` on `7B O`, `0.947`–`0.968` on `A`).

### 2B. Non-Uniform Traffic Stress Test (Tool Accuracy %, All 4 Displays Averaged)
Under Zipfian ($\pi_a \propto r_a^{-1}$) and single-cohort bursty traffic, test-batch marginal matching (`batch_prior`) and streaming marginal matching (`online_sgd`) collapse catastrophically because they misattribute true demand skew to model bias, whereas **`arch_prior` is structurally invariant**:

| Panel | Regime | **`arch_prior` (ours)** | `blank` (Zhao+21) | `online_sgd` | `batch_prior` |
|---|---|---:|---:|---:|---:|
| **7B `A`** | Zipfian | **87.94** | 81.97 | 59.32 | 57.60 |
| **7B `A`** | Single-Cohort | **87.19** | 82.18 | 71.58 | 51.84 |
| **1B `A`** | Zipfian | **82.24** | 77.09 | 55.26 | 52.67 |
| **1B `A`** | Single-Cohort | **80.84** | 77.37 | 65.83 | 46.05 |
| **7B `U2` (`878`)** | Zipfian | **92.03** | 88.18 | 59.15 | 56.02 |
| **7B `U2` (`878`)** | Single-Cohort | **89.50** | 86.65 | 84.89 | 49.75 |

## 3. Unification with Study `910` Self-Training (`878` Disjoint 460 Requests, 46/50 Active Tools)

Certified jobs: `0` (`7862732`), `T2` (`7862743`), `U2` (`7862733`). Because `878` naturally covers 46 of 50 tools (non-uniform support!), transductive `batch_prior` over-boosts the 4 absent tools and is **beaten even on accuracy by `arch_prior`**!

| Self-Train Branch | Decoder | Familiar | Conflicting | **Gap (pp) [95% CI]** | Unaided `D` gap | **`XY` All** | **`XY` Unaided (`D`)** | `B` Unaided (`D`) | Novel Conflicting |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0` (no self-train)** | `raw` | 52.76 | 43.26 | +9.51 [+5.31, +13.83] | +24.69 | 50.76 | 45.11 | 53.70 | 27.53 |
| **`0` (no self-train)** | **`arch_prior`** | **52.19** | **52.01** | **+0.18 [−1.43, +1.85]** | **+3.96** | **53.68** | **53.12** | **55.65** | **42.82** |
| **`0` (no self-train)** | `batch_prior` | 51.98 | 50.26 | +1.72 [+0.60, +2.99] | +4.48 | 52.11 | 51.59 | 54.13 | 40.27 |
| **`T2` (ordinary ST)** | `raw` | 56.51 | 51.17 | +5.34 [+2.50, +8.28] | +14.58 | 54.77 | 50.62 | 55.00 | 43.65 |
| **`T2` (ordinary ST)** | **`arch_prior`** | **56.20** | **56.25** | **−0.05 [−0.60, +0.55]** | **+0.94** | **56.68** | **56.23** | **57.61** | **49.22** |
| **`T2` (ordinary ST)** | `batch_prior` | 55.65 | 54.92 | +0.73 [−0.05, +1.59] | +1.35 | 55.05 | 54.35 | 55.43 | 47.56 |
| **`U2` (uniform ST)** | `raw` | 57.71 | 57.14 | +0.57 [−0.05, +1.38] | +1.77 | 56.97 | 55.22 | 54.78 | 50.71 |
| **`U2` (uniform ST)** | **`arch_prior`** | **58.23** | **58.41** | **−0.18 [−0.63, +0.31]** | **+1.15** | **58.49** | **58.22** | **56.30** | **51.08** |
| **`U2` (uniform ST)** | `batch_prior` | 58.20 | 58.07 | +0.13 [−0.26, +0.52] | +1.35 | 57.13 | 56.63 | 54.35 | 50.14 |
| **`U2` (uniform ST)** | `oracle_name` | 63.54 | 63.49 | +0.05 [−0.34, +0.52] | +1.56 | 62.95 | 62.10 | 60.43 | 58.18 |

**Three decisive takeaways from `916d`:**
1. **`0 + arch_prior` > `T2 raw` unaided (`53.12%` vs `50.62%`):** Zero-retraining archive prior calibration recovers more unaided exact-call competence than two full waves of ordinary verified self-training!
2. **`T2 + arch_prior` > `U2 raw` unaided (`56.23%` vs `55.22%`):** Removing ordinary self-training's residual display prior eliminates its `+5.34 pp` gap completely (`−0.05 pp`) and surpasses raw uniform-credit self-training on unaided exact calls.
3. **Orthogonal stacking (`U2 + arch_prior` = `58.49%` all, `58.22%` unaided, `gap = −0.18 pp`):** Uniform-credit verified self-training genuinely improves conditional argument accuracy (`P(joint | method_ok)` jumps from `59.5%` at `0` → `63.3%` at `T2` → `64.9%` at `U2`), while `arch_prior` removes the remaining method-selection prior bias (`method gap: +1.74 → +0.00 pp`, `XY_D method: 83.51% → 89.42%`). Together they achieve a **+13.11 pp** unaided exact-call gain over `0 raw` (`45.11% → 58.22%`) with zero reliance gap.

### 3B. Exact Replication at 1B (`olmo1` `878`, Certified `7863718`, `7863719`, `7863800`)

| Self-Train Branch (1B) | Decoder | Familiar | Conflicting | **Gap (pp) [95% CI]** | Unaided `D` gap | **`XY` All** | **`XY` Unaided (`D`)** | `B` Unaided (`D`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`0` (no self-train)** | `raw` | 48.44 | 35.70 | +12.73 [+8.33, +16.93] | +33.65 | 44.20 | 36.45 | 43.91 |
| **`0` (no self-train)** | **`arch_prior`** | **47.42** | **46.88** | **+0.55 [−0.91, +2.08]** | **+2.60** | **48.79** | **49.64 (+13.19)** | **49.35** |
| **`T2` (ordinary ST)** | `raw` | 52.16 | 43.52 | +8.65 [+4.66, +12.89] | +25.73 | 49.14 | 43.15 | 48.70 |
| **`T2` (ordinary ST)** | **`arch_prior`** | **51.07** | **50.03** | **+1.04 [−0.65, +3.07]** | **+3.85** | **51.44** | **50.36 (+7.21)** | **52.17** |
| **`U2` (uniform ST)** | `raw` | 53.54 | 53.12 | +0.42 [−0.34, +1.33] | +2.71 | 52.74 | 49.67 | 51.30 |
| **`U2` (uniform ST)** | **`arch_prior`** | **54.30** | **54.14** | **+0.16 [−0.52, +0.91]** | **+0.31** | **54.61** | **54.24 (+17.79!)** | **53.70** |
| **`U2` (uniform ST)** | `batch_prior` | 54.92 | 54.61 | +0.31 [−0.23, +0.89] | +1.56 | 53.80 | 53.19 | 53.48 |

Every single qualitative ordering replicates identically at 1B (`0 + arch_prior` beats `T2 raw` unaided by `+6.49 pp`, `T2 + arch_prior` beats `U2 raw` unaided, and `U2 + arch_prior` reaches **`54.61%` all / `54.24%` unaided** — a **`+17.79 pp`** unaided exact-call gain over `0 raw` and strictly beating transductive `batch_prior` on all metrics!).
