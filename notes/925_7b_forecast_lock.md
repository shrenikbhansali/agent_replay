# Study 925b · LOCKED Prospective 1B -> 7B Dose-Curve Forecast

Date: `2026-12-22` · Status: `LOCKED BEFORE ANY 7B DOSE RUN`
Source: `results/program/925b/olmo1_dose_summary.json` (`n=28` certified 1B fits, 2 seeds × 2 arms × 7 doses).

## 1B Certified Dose Curve & Fitted Single-Parameter Slopes

| Dose | n | Realized $r$ | $\operatorname{atanh}(r)$ | Prior Offset (nats) | Trie Raw Gap (pp) | Trie Arch-PMD Gap (pp) | Greedy Joint Gap (pp) | Unaided D Gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | 4 | -0.026 | -0.026 | -0.0256 | -0.48 | +0.15 | +0.07 | -1.56 |
| `0.25` | 4 | +0.249 | +0.255 | +0.1111 | +3.12 | -0.24 | +2.00 | +3.56 |
| `0.50` | 4 | +0.479 | +0.521 | +0.2929 | +8.40 | +0.72 | +4.58 | +10.41 |
| `0.75` | 4 | +0.741 | +0.952 | +0.5319 | +11.80 | +0.97 | +7.38 | +18.84 |
| `0.90` | 4 | +0.867 | +1.320 | +0.8351 | +15.38 | +1.17 | +9.70 | +24.56 |
| `1.00` | 4 | +1.000 | $\infty$ | +1.2805 | +18.97 | +1.15 | +12.46 | +31.16 |
| `rev0.75` | 4 | -0.075 | -0.075 | -0.3441 | -8.81 | -0.13 | -5.51 | -12.50 |

### Single-Parameter Fits on Interior Doses ($r \in \{0, 0.25, 0.50, 0.75, 0.90\}$)
- **Prior Offset (nats):** $\operatorname{atanh}(r)$ slope = `0.5995` ($R^2=0.9880$, MAE `0.0308`) vs. linear $r$ slope = `0.8079` ($R^2=0.9156$, MAE `0.0780`).
- **Trie Raw Gap (pp):** $\operatorname{atanh}(r)$ slope = `12.30` ($R^2=0.9713$, MAE `0.62`) vs. linear $r$ slope = `16.88` ($R^2=0.9857$, MAE `0.58`).
- **Greedy Joint Gap (pp):** $\operatorname{atanh}(r)$ slope = `7.61` ($R^2=0.9903$, MAE `0.28`) vs. linear $r$ slope = `10.40` ($R^2=0.9802$, MAE `0.47`).

### Mid-Dose Reversal (`rev0.75` vs `+0.75`)
Mid-dose reversal (`rev0.75`, stages 1-2 at +0.75, stage 3 reversed to -0.75; net r_obs=-0.075) vs sustained `+0.75` (r_obs=+0.741):
  - `signed_prior_offset`: `+0.5319` -> `-0.3441` nats
  - `trie_raw_gap`: `+11.80 pp` -> `-8.81 pp`
  - `joint_gap`: `+7.38 pp` -> `-5.51 pp`

## Prospective Predictions Locked for Unseen `OLMo-2-7B` (`dose925.py`, seed `92501`, `X1/Y1`)
Using ONLY the 1B linear and $\operatorname{atanh}(r)$ slopes above (zero 7B dose data observed):

| Unseen 7B Dose | Predicted Prior Offset (linear / atanh) | Predicted Trie Raw Gap (linear / atanh) | Predicted Greedy Joint Gap (linear / atanh) |
|---|---|---|---|
| `0.00` | `-0.021` / `-0.016` nats | `-0.44` / `-0.32` pp | `-0.27` / `-0.20` pp |
| `0.25` | `+0.201` / `+0.153` nats | `+4.21` / `+3.13` pp | `+2.59` / `+1.94` pp |
| `0.50` | `+0.387` / `+0.313` nats | `+8.08` / `+6.41` pp | `+4.98` / `+3.97` pp |
| `0.75` | `+0.599` / `+0.571` nats | `+12.51` / `+11.71` pp | `+7.71` / `+7.25` pp |
| `0.90` | `+0.700` / `+0.791` nats | `+14.64` / `+16.23` pp | `+9.02` / `+10.04` pp |
| `1.00` | `+0.808` / saturating | `+16.88` / saturating | `+10.40` / saturating |
| `rev0.75` | `-0.061` / `-0.045` nats | `-1.27` / `-0.93` pp | `-0.78` / `-0.57` pp |

### Pre-Declared Prospective Falsification Criteria on 7B
1. **Monotonicity:** 7B `signed_prior_offset`, `trie_raw_gap`, and `joint_gap` increase monotonically across $r \in \{0.00, 0.25, 0.50, 0.75, 0.90, 1.00\}$ (Spearman $\rho \ge 0.95$).
2. **Zero-Dose Null:** At $r=0.00$, 7B `signed_prior_offset` and `trie_raw_gap` stay near zero ($|\text{gap}| < 1.5$ pp).
3. **Reversal Dynamics:** `rev0.75` strongly reverses or reduces the gap relative to sustained `+0.75` (recency-weighted reversal test: tests whether final-stage exposure dominates cumulative count!).
4. **Cross-Scale Transfer:** Direct 1B slope predicts 7B interior dose points with $R^2 \ge 0.85$ (before rescaling) and rank correlation $1.00$.
5. **Complete `Arch-PMD` Recovery Across All Doses:** Across EVERY dose $r \in [0, 1]$ and `rev0.75`, zero-retraining `Arch-PMD` collapses `trie_arch_gap` to within $\pm 2$ pp.
