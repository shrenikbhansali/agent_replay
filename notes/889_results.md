# Live Multi-Turn Interactive Agent Study (886–889): Complete 3-Order 7B & 1B Verdict

21 December 2026 · [Preregistration](886_pre.md) · [Checks](886_checks.md) · [Scorer](../src/effects889.py) · [7B HGS Certificate](../results/program/889/olmo7/HGS/checked.json) (`7862225`) · [1B HGS Certificate](../results/program/889/olmo1/HGS/checked.json) (`7863256`)

**Headline finding:** In closed-loop multi-turn live execution across three real environments (ALFWorld `home`, BabyAI `grid`, WebShop `shop`; 840 tasks across 228 clusters × 3 balanced curriculum orders `HGS`, `GSH`, `SHG` × 3 arms `R, X, Y` × 4 displays `D, F, R, L`), **replay pairing produces a remarkably consistent, statistically positive, domain-specific live win-rate gap at BOTH 7B AND 1B**:
- **7B (`olmo7/HGS`, `7862225`):** **+1.16 pp [+0.49, +1.79]** (`47.82%` familiar vs `46.67%` conflicting; reward **+1.01 [+0.39, +1.62]**, steps **−0.41 [−0.61, −0.21]**).
- **1B (`olmo1/HGS`, `7863256`):** **+1.29 pp [+0.60, +1.93]** (`33.68%` familiar vs `32.39%` conflicting; reward **+1.67 [+0.98, +2.32]**, steps **−0.58 [−0.83, −0.32]**; novel tasks **+2.37 pp [+0.57, +3.80]**).

At **both** model scales, the effect is driven predominantly by **ALFWorld `home`** (`+2.85 pp` at 7B; `+3.13 pp` at 1B) and secondarily **WebShop `shop`** (`+0.67 pp` at 7B; `+0.61 pp` at 1B), while **BabyAI `grid`** is a clean null (`−0.05 pp` at 7B; `+0.12 pp` at 1B)—and is roughly **an order of magnitude smaller** than single-plan ALFWorld (`859`: `+20.81`/`+21.90 pp`) and single-turn STE tool calling (`835`: `+9.98`/`+11.00 pp`).

## 3-Order Pooled 7B Results (`olmo7/HGS`, `n = 840`, `228` clusters)

All win/reward values are percentages (differences in percentage points); steps are raw turn counts; 95% intervals use 10,000 cluster-stratified bootstrap resamples.

| Panel | Familiar win | Conflict win | Gap (pp) | Reward gap (pp) | Steps gap | Random − Fixed (pp) | Familiar − Best Fixed (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All (equal-domain)** | 47.82 | 46.67 | **+1.16 [+0.49, +1.79]** | **+1.01 [+0.39, +1.62]** | **−0.41 [−0.61, −0.21]** | +0.02 [−0.85, +0.94] | −2.31 [−3.36, −1.77] |
| **ALFWorld (`home`, 120 / 46 cl)** | 54.65 | 51.81 | **+2.85 [+1.07, +4.55]** | **+2.85 [+1.07, +4.55]** | **−1.34 [−1.94, −0.76]** | −0.73 [−3.07, +1.81] | −4.37 [−7.38, −3.45] |
| **WebShop (`shop`, 384 / 154 cl)** | 27.60 | 26.93 | **+0.67 [+0.02, +1.36]** | +0.29 [−0.13, +0.73] | +0.09 [+0.04, +0.14] | **+1.16 [+0.45, +1.91]** | −2.95 [−4.16, −2.10] |
| **BabyAI (`grid`, 336 / 28 cl)** | 61.21 | 61.26 | −0.05 [−0.67, +0.47] | −0.09 [−0.68, +0.39] | +0.03 [+0.01, +0.05] | −0.37 [−1.23, +0.47] | −0.94 [−2.01, −0.62] |
| Novel tasks (`all`, 136 / 58 cl) | 48.57 | 47.03 | +1.54 [−1.24, +4.42] | +1.35 [−1.42, +4.22] | −0.64 [−1.65, +0.37] | — | — |

## Order-by-Order & Curriculum-Position Breakdown (`olmo7`)

| Order | Cert Job | All win gap (pp) | `home` gap (pos) | `grid` gap (pos) | `shop` gap (pos) |
|---|---|---:|---:|---:|---:|
| **`HGS`** | `7861434` | **+1.40 [+0.46, +2.34]** | **+3.33 [+0.71, +5.96]** (pos 1) | +0.07 [−0.60, +0.74] (pos 2) | +0.78 [−0.20, +1.75] (pos 3) |
| **`GSH`** | `7861887` | **+1.33 [+0.13, +2.64]** | **+3.96 [+0.55, +7.71]** (pos 3) | −0.15 [−1.12, +0.74] (pos 1) | +0.20 [−0.78, +1.17] (pos 2) |
| **`SHG`** | `7862224` | +0.74 [−0.37, +1.79] | +1.25 [−1.70, +4.05] (pos 2) | −0.07 [−1.04, +0.89] (pos 3) | **+1.04 [+0.06, +2.15]** (pos 1) |

By curriculum position pooled across all three orders:
- **Position 1:** `+1.41 pp [+0.42, +2.39]` (steps `−0.40 [−0.72, −0.09]`)
- **Position 2:** `+0.51 pp [−0.55, +1.51]` (steps `−0.15 [−0.48, +0.16]`)
- **Position 3:** `+1.56 pp [+0.35, +2.88]` (steps `−0.67 [−1.14, −0.24]`)

## 3-Order Pooled 1B Results (`olmo1/HGS`, cert `7863256`, `n = 840`, `228` clusters)

| Panel | Familiar win | Conflict win | Gap (pp) | Reward gap (pp) | Steps gap |
|---|---:|---:|---:|---:|---:|
| **All (equal-domain)** | 33.68 | 32.39 | **+1.29 [+0.60, +1.93]** | **+1.67 [+0.98, +2.32]** | **−0.58 [−0.83, −0.32]** |
| **ALFWorld (`home`, 120 / 46 cl)** | 25.42 | 22.29 | **+3.13 [+1.21, +4.91]** | **+3.13 [+1.21, +4.91]** | **−1.50 [−2.24, −0.73]** |
| **WebShop (`shop`, 384 / 154 cl)** | 18.62 | 18.01 | **+0.61 [+0.08, +1.12]** | **+1.80 [+1.25, +2.37]** | **−0.23 [−0.32, −0.14]** |
| **BabyAI (`grid`, 336 / 28 cl)** | 56.99 | 56.87 | +0.12 [−0.37, +0.67] | +0.10 [−0.38, +0.63] | −0.01 [−0.03, +0.02] |
| Novel tasks (`all`, 136 / 58 cl) | — | — | **+2.37 [+0.57, +3.80]** | **+2.37 [+0.58, +3.80]** | **−0.84 [−1.31, −0.35]** |

Per-order 1B breakdown: `HGS` (`7861309`): `+0.31 pp [−0.66, +1.27]`; `GSH` (`7862843`): **`+3.43 pp [+1.89, +4.92]`** (`home` in pos 3: **`+10.42 pp [+5.99, +14.74]`**, steps `−4.71`); `SHG` (`7863255`): `+0.11 pp [−0.85, +1.04]`. At 1B the effect concentrates strongly in the final curriculum position (`pos 3: +4.10 pp [+2.48, +5.67]`; `pos 1: +0.03 pp`; `pos 2: −0.28 pp`), whereas at 7B it appears across all positions (`+1.41`, `+0.51`, `+1.56 pp`).

## Scientific Interpretation & Comparison to Single-Turn Studies

1. **Multi-turn coupling replicates across both 7B and 1B with identical domain ordering:** Pooled across all three balanced orders, both scales exhibit a modest but clear live win-rate gap (`+1.16 pp` at 7B, `+1.29 pp` at 1B), driven predominantly by ALFWorld (`home`: `+2.85` / `+3.13 pp`, steps `−1.34` / `−1.50`) and secondarily WebShop (`shop`: `+0.67` / `+0.61 pp`), with BabyAI (`grid`) a clean null at both scales (`−0.05` / `+0.12 pp`) because rule hints fire sparsely (`~7%` of steps) and navigation is tightly constrained by local grid geometry.
2. **Order-of-magnitude attenuation vs. single-turn execution (honest boundary condition):** Even on ALFWorld, `+2.85`–`+3.13 pp` in multi-turn closed-loop play is ~7× smaller than single-plan ALFWorld (`859`: `+20.81` / `+21.90 pp`) and single-turn STE (`835`: `+9.98` / `+11.00 pp`). At 7B, `familiar` also lags `fixed_best` (`−2.31 pp` overall, `−4.37 pp` on `home`, `−2.95 pp` on `shop`).
3. **Mechanistic consistency with Studies `915`–`917`:** Multi-turn interactive trajectories supply corrective state observations after suboptimal initial turns, allowing recovery from an initial display-prior error, whereas single-turn tool/plan execution (`834`/`859`) has no retry step—making display-conditioned additive prior bias immediately fatal to episode completion.
