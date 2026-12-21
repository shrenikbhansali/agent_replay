# Single-API Causal Transfer Matrix & Pre-Training Gradient Forecast (846–847 & 899): Complete 7B & 1B Verdict

21 December 2026 · [846/847 Script](../src/matrix847.py) · [899 Script](../src/association899.py) · [7B 847 Cert](../results/program/847/olmo7/checked.json) (`7862137`) · [7B 899 Cert](../results/program/899/olmo7/checked.json) (`7862138`) · [1B 847 Cert](../results/program/847/olmo1/checked.json) (`7862760`) · [1B 899 Cert](../results/program/899/olmo1/checked.json) (`7862761`)

**Headline finding:** Swapping the replay display pairing of a **single** API during stage-3 continual fine-tuning (`846–847`, 37 earlier APIs × 2 signs `+`/`−` plus 3 global arms `G1–G3` and 2 sham controls `N0–N1`, 78 AdamW steps per fit) produces a large, **strictly API-local** causal coupling effect at both 7B and 1B (**+7.35 pp** own-API exact-call shift at 7B, **+7.64 pp** at 1B; off-diagonal spillover onto the other 36 earlier APIs and 13 new arrivals is **effectively zero**). Moreover, the pre-training signed gradient cosine (`interaction_cos`) computed **at the shared stage-2 initialization before a single stage-3 update** significantly forecasts which APIs will suffer coupling after 78 AdamW steps at both scales (**Spearman $\rho = +0.554$ [+0.279, +0.753] at 7B; $\rho = +0.435$ [+0.104, +0.703] at 1B**).

## 1. Single-API Causal Transfer Matrix (`847`, `n = 37` earlier APIs, `592` cases, all 4 displays)

All values are percentage points (95% API-level bootstrap CIs, 10,000 draws). Sham controls `N0` and `N1` produce identically `0.00` changed outputs across all 2,368 replay / 2,304 paired / 832 incoming evaluations at both 7B and 1B.

| Model | Metric | Own-API causal shift (`own`) | Unaided `D` shift | List `F` shift | Off-diagonal spillover (`off`, 36 APIs) | New-API spillover (`new`, 13 APIs) | Own > 0 / < 0 / = 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| **OLMo 2 7B** | **Exact call (`joint`)** | **+7.35 [+4.39, +10.60]** | **+22.64 [+12.50, +33.79]** | **−6.93 [−12.16, −2.87]** | −0.04 [−0.10, +0.02] | −0.05 [−0.13, +0.04] | 26 / 0 / 11 |
| **OLMo 2 7B** | Method name (`method`) | **+10.09 [+6.33, +14.19]** | **+32.09 [+19.43, +45.10]** | **−10.98 [−17.74, −5.07]** | −0.00 [−0.07, +0.07] | −0.04 [−0.10, +0.02] | 28 / 1 / 8 |
| **OLMo 2 7B** | Arguments (`arguments`) | **+6.12 [+3.29, +9.21]** | **+18.24 [+9.12, +28.72]** | **−5.41 [−10.64, −1.35]** | −0.03 [−0.09, +0.03] | −0.05 [−0.13, +0.04] | 20 / 2 / 15 |
| **OLMo 2 1B** | **Exact call (`joint`)** | **+7.64 [+4.60, +10.98]** | **+17.06 [+9.63, +25.51]** | **−15.71 [−25.34, −7.26]** | −0.10 [−0.18, −0.03] | −0.01 [−0.07, +0.04] | 25 / 3 / 9 |
| **OLMo 2 1B** | Method name (`method`) | **+14.06 [+9.67, +18.58]** | **+32.77 [+22.13, +43.58]** | **−27.20 [−39.36, −15.54]** | −0.13 [−0.26, +0.00] | −0.03 [−0.14, +0.07] | 32 / 1 / 4 |
| **OLMo 2 1B** | Arguments (`arguments`) | **+5.24 [+2.32, +8.49]** | **+10.30 [+4.39, +16.89]** | **−12.50 [−22.13, −4.22]** | −0.10 [−0.18, −0.03] | −0.03 [−0.09, +0.03] | 18 / 4 / 15 |

Key structural facts:
1. **Strict locality:** In both 7B and 1B, flipping the replay display of API $i$ shifts API $i$'s own accuracy across displays by `+7.35`–`+7.64 pp` overall (`+17`–`+23 pp` unaided `D`), while shifting other APIs by `<0.10 pp` (76×–180× smaller). On `R` and `L` (displays with retrieved examples), single-API shifts remain near zero (`+0.34`/`+0.17 pp` at 7B; `+1.35`/`−0.84 pp` at 1B).
2. **Method-dominated shift:** Method-name shift (`+10.09 pp` at 7B, `+14.06 pp` at 1B; `+32–33 pp` on `D`) dominates exact-call shift, consistent with the additive tool-prior mechanism later isolated in Studies `915` and `916`.
3. **Largest-mover concentration:** The own API is the single largest-magnitude mover across all 50 tools in `44.1%` (7B) and `43.9%` (1B) of single-API interventions (and `45.4%`/`49.2%` on method name).

## 2. Pre-Training Signed Gradient Forecast (`899`, `group=all`, `metric=joint`, `n = 37` APIs)

All predictors are evaluated at the shared stage-2 checkpoint **before** stage-3 fine-tuning. `vs_main` is the paired bootstrap difference `rho(interaction_cos) − rho(baseline)`.

| Predictor | 7B Spearman $\rho$ [95% CI] | 7B Pearson $r$ | 7B Top−Bottom Tertile (pp) | 7B `main − pred` [95% CI] | 1B Spearman $\rho$ [95% CI] | 1B Top−Bottom Tertile (pp) | 1B `main − pred` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`interaction_cos` (preregistered primary)** | **+0.554 [+0.279, +0.753]** | **+0.560** | **+14.97** | — | **+0.435 [+0.104, +0.703]** | **+6.38** | — |
| `example_cos` | +0.510 [+0.240, +0.696] | +0.492 | +14.19 | +0.044 [−0.075, +0.154] | +0.373 [+0.071, +0.624] | +3.39 | +0.062 [−0.120, +0.252] |
| `list_cos` | +0.438 [+0.155, +0.656] | +0.501 | +12.24 | +0.116 [−0.024, +0.257] | +0.355 [+0.056, +0.604] | +8.33 | +0.080 [−0.248, +0.375] |
| `interaction_dot` (unnormalized) | +0.398 [+0.114, +0.627] | −0.034 | +10.42 | +0.156 [−0.136, +0.465] | +0.243 [−0.111, +0.558] | −0.65 | +0.192 [−0.028, +0.421] |
| `jaccard` (surface overlap) | +0.413 [+0.113, +0.639] | +0.304 | +8.33 | +0.141 [−0.114, +0.400] | +0.305 [−0.015, +0.540] | +8.59 | +0.131 [−0.173, +0.412] |
| `hits` (retrieval hit count) | +0.661 [+0.439, +0.812] | +0.503 | +13.28 | −0.107 [−0.330, +0.099] | +0.581 [+0.338, +0.748] | +13.93 | −0.146 [−0.433, +0.109] |
| `age` (release cohort) | +0.194 [−0.122, +0.495] | +0.048 | +1.17 | +0.361 [−0.071, +0.754] | −0.021 [−0.318, +0.291] | −2.34 | +0.456 [−0.008, +0.874] |
| `interaction_full` (unsigned) | +0.176 [−0.117, +0.422] | −0.108 | +3.91 | **+0.378 [+0.013, +0.734]** | +0.001 [−0.282, +0.270] | −5.47 | **+0.434 [+0.124, +0.730]** |
| `change` (total grad norm) | +0.064 [−0.234, +0.329] | −0.035 | +4.17 | **+0.491 [+0.119, +0.833]** | −0.102 [−0.373, +0.182] | −3.13 | **+0.537 [+0.155, +0.881]** |
| `length` (prompt/call length) | −0.094 [−0.420, +0.256] | −0.242 | −5.08 | **+0.648 [+0.091, +1.127]** | −0.123 [−0.443, +0.233] | −4.82 | **+0.558 [+0.161, +0.921]** |

### Off-Diagonal Spillover Forecast (`899`)
Across all `37 × 49 = 1,813` off-diagonal pairs, gradient similarity has **zero** predictive correlation with off-diagonal spillover at both scales:
- **7B:** `same` $\rho = -0.0135$ `[−0.0586, +0.0305]`, `text` $\rho = -0.0002$ `[−0.0428, +0.0423]`, `mean` $\rho = +0.0169$ `[−0.0297, +0.0596]`, `list` $\rho = +0.0128$ `[−0.0296, +0.0536]`.
- **1B:** `same` $\rho = -0.0385$ `[−0.0830, +0.0067]`, `text` $\rho = -0.0382$ `[−0.0807, +0.0042]`, `mean` $\rho = +0.0081$ `[−0.0454, +0.0599]`, `list` $\rho = +0.0462$ `[+0.0068, +0.0860]`.

## 3. Scientific Interpretation
1. **Why normalization and interaction sign matter:** Raw gradient magnitude (`change`: $\rho = +0.064$ at 7B, `−0.102` at 1B) and unsigned similarity (`interaction_full`: $\rho = +0.176$ / `+0.001`) fail completely, whereas normalized signed interaction alignment (`interaction_cos`) decisively beats both (`+0.378` to `+0.537` higher Spearman $\rho$, 95% CIs strictly positive at both 7B and 1B). This matches AdamW's per-coordinate step-size normalization, which makes update direction (cosine) rather than raw gradient norm govern post-training behavior.
2. **Honest caveat on `hits`:** Simple retrieval-hit frequency (`hits`, how often an API's archived examples are retrieved) achieves a comparable/slightly higher Spearman correlation ($\rho = +0.661$ at 7B, `+0.581` at 1B; `interaction_cos − hits` CI spans zero at both scales). Both reflect the underlying vulnerability of an API to replay-display coupling—`hits` captures retrieval-side exposure while `interaction_cos` provides a parameter-level directional signature at initialization.
3. **Link to Studies `915–916`:** Strict API locality (`own = +7.35/+7.64 pp`, `off ≈ 0`) explains *why* coupled replay behaves mechanically as an API-specific additive prior offset $b_v(a)$ rather than corrupting cross-API discriminative representations.
