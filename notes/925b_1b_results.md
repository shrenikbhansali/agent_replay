# Study 925b (1B) · Certified Results: Continuous Exposure Dose Law ($\operatorname{atanh}(r)$, $R^2=0.9903$) & Recency-Dominated Mid-Dose Reversal

Date: `2026-12-22` · Status: `28/28 1B FITS CERTIFIED · PROSPECTIVE 7B FORECAST LOCKED & RUNNING (p213)`
Protocol: [notes/925_dose_pre.md](925_dose_pre.md) · Locked 7B Forecast: [notes/925_7b_forecast_lock.md](925_7b_forecast_lock.md) (`sha256=bbbf9de068bb37ad`)
Worker: [src/dose925.py](../src/dose925.py) · Summary: [results/program/925b/olmo1_dose_summary.json](../results/program/925b/olmo1_dose_summary.json)

## 1. Certified 28-Fit Continuous Exposure Curve (`OLMo-2-1B`, 2 seeds × 2 complementary arms `X1/Y1` × 7 doses)
Nested matched-batch 4/4/4/4 displays per step across all 4 continual releases, varying ONLY the replay pairing orientation probability $P(s=+s_k)=(1+r)/2$ on earlier tools (`r ∈ {0.00, 0.25, 0.50, 0.75, 0.90, 1.00}` plus mid-dose reversal `rev0.75`: stages 1–2 at `+0.75`, stage 3 reversed to `−0.75`):

| Dose $r$ | $n$ | Realized $r$ | $\operatorname{atanh}(r)$ | Learned Prior Offset (nats) | Trie Raw Gap (pp) | Trie `Arch-PMD` Gap (pp) | Greedy Joint Gap (pp) | Unaided `D` Gap (pp) | Greedy Mean Utility (`all`, %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.00`** | 4 | `−0.026` | `−0.026` | **`−0.0256`** | **`−0.48`** | `+0.15` | **`+0.07`** | `−1.56` | **46.31** |
| **`0.25`** | 4 | `+0.249` | `+0.255` | **`+0.1111`** | **`+3.12`** | `−0.24` | **`+2.00`** | `+3.56` | 46.20 |
| **`0.50`** | 4 | `+0.479` | `+0.521` | **`+0.2929`** | **`+8.40`** | `+0.72` | **`+4.58`** | `+10.41` | 45.84 |
| **`0.75`** | 4 | `+0.741` | `+0.952` | **`+0.5319`** | **`+11.80`** | `+0.97` | **`+7.38`** | `+18.84` | 45.03 |
| **`0.90`** | 4 | `+0.867` | `+1.320` | **`+0.8351`** | **`+15.38`** | `+1.17` | **`+9.70`** | `+24.56` | 44.37 |
| **`1.00`** | 4 | `+1.000` | $\infty$ | **`+1.2805`** | **`+18.97`** | `+1.15` | **`+12.46`** | `+31.16` | **43.67** |
| **`rev0.75`** | 4 | `−0.075` | `−0.075` | **`−0.3441`** | **`−8.81`** | `−0.13` | **`−5.51`** | **`−12.50`** | 45.54 |

## 2. Three Major Findings
1. **Conditional Log-Odds $\operatorname{atanh}(r)$ Law Beats Linear Exposure (`R² = 0.9903`):**
   - Fitting a single slope through zero on interior doses $r \in \{0.00, 0.25, 0.50, 0.75, 0.90\}$:
     - **Learned Prior Offset (nats):** $\operatorname{atanh}(r)$ slope `0.5995` achieves **`R² = 0.9880` (`MAE = 0.0308 nats`)** vs. linear $r$ `R² = 0.9156` (`MAE = 0.0780`, **2.5× worse error**).
     - **Greedy Exact-Call Gap (pp):** $\operatorname{atanh}(r)$ slope `7.61` achieves **`R² = 0.9903` (`MAE = 0.28 pp`)** vs. linear $r$ `R² = 0.9802` (`MAE = 0.47 pp`).
   - Fixed-policy average utility (`joint_all`) degrades monotonically with pairing strength from `46.31%` (`r=0.00`) to `43.67%` (`r=1.00`, **`−2.64 pp`**), while zero-retraining `Arch-PMD` collapses the selection gap to within **`±1.17 pp` across EVERY dose from `0.00` to `1.00` and `rev0.75`**.
2. **Strong Recency Dominance in Mid-Dose Reversal (`rev0.75`):**
   - Although `rev0.75` has near-zero cumulative net exposure across all three replay stages (`r_obs = −0.075`), reversing orientation in the final stage **flips the entire learned prior strongly negative**: `prior_offset: +0.5319 → −0.3441 nats`, `trie_raw_gap: +11.80 → −8.81 pp`, `joint_gap: +7.38 → −5.51 pp`, `joint_D_gap: +18.84 → −12.50 pp` (~65–75% of the full magnitude of sustained `−0.75`).
   - **Practical takeaway:** Display-conditioned priors are strongly governed by **recency-weighted exposure**, meaning a single recent balanced/fresh replay stage rapidly overwrites older historical biases without full retraining!
3. **Prospective 7B Lock:** Locked single-parameter `1B → 7B` predictions in [notes/925_7b_forecast_lock.md](925_7b_forecast_lock.md) BEFORE submitting `p213` (`olmo7` × `X1/Y1` × all 7 doses).
