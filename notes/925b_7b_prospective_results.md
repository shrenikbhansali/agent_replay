# Study 925b (7B Prospective Verification) · Certified Results: ALL 5/5 Pre-Declared Falsification Criteria Passed!

Date: `2026-12-22` · Status: `14/14 UNSEEN 7B FITS CERTIFIED · ALL 5/5 PROSPECTIVE LOCK GATES PASSED`
Locked Prediction (sealed BEFORE any 7B run): [notes/925_7b_forecast_lock.md](925_7b_forecast_lock.md) (`sha256=bbbf9de068bb37ad`)
Evaluation Script: [src/score_7b_forecast925.py](../src/score_7b_forecast925.py) · Output: [results/program/925b/olmo7_prospective_eval.json](../results/program/925b/olmo7_prospective_eval.json)

## 1. Unseen `OLMo-2-7B` Certified Dose Curve vs. Locked `1B` Forecast (`X1/Y1` Mean, Exact 4/4/4/4 Matched Batches)

| Dose $r$ | $n$ | Realized $r$ | 7B Prior Offset (nats) | 7B Trie Raw Gap (pp) | **7B `Arch-PMD` Residual (pp)** | **7B Greedy Joint Gap (pp)** | Locked 1B Pred (`atanh`, pp) | 7B Unaided `D` Gap (pp) | 7B Mean Utility (`all`, %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.00`** | 2 | `+0.055` | **`+0.029`** | **`+0.87`** | `−0.30` | **`+0.91`** | `+0.42` | `+2.43` | **53.17** |
| **`0.25`** | 2 | `+0.311` | **`+0.053`** | **`+1.65`** | **`0.00`** | **`+1.87`** | `+2.45` | `+5.04` | 52.80 |
| **`0.50`** | 2 | `+0.536` | **`+0.158`** | **`+5.60`** | `−0.26` | **`+4.78`** | `+4.55` | `+12.15` | 52.09 |
| **`0.75`** | 2 | `+0.795` | **`+0.293`** | **`+8.63`** | **`+0.09`** | **`+6.47`** | `+8.25` | `+17.18` | 51.34 |
| **`0.90`** | 2 | `+0.892` | **`+0.397`** | **`+11.37`** | `−0.65` | **`+8.98`** | `+10.90` | `+23.09` | 50.75 |
| **`1.00`** | 2 | `+1.000` | **`+0.789`** | **`+14.54`** | `−0.52` | **`+11.29`** | *(sat)* | **`+30.91`** | **49.27** |
| **`rev0.75`** | 2 | `−0.047` | **`−0.212`** | **`−3.95`** | `+1.13` | **`−2.60`** | *(−0.36)* | **`−6.94`** | **52.41** |

## 2. Scorecard Against the 5 Pre-Declared Prospective Lock Gates (`notes/925_7b_forecast_lock.md`)
1. **Strict Monotonicity ($0.00 \to 1.00$): PASS (`3/3`, Spearman $\rho = 1.000$)** on `prior_offset`, `trie_raw_gap`, and `joint_gap`. Fixed-policy average utility (`all`) declines monotonically by **`−3.90 pp`** (`53.17% → 49.27%`).
2. **Zero-Dose Null ($r=0.00$): PASS** — `prior_offset = +0.029 nats`, `trie_raw = +0.87 pp`, `joint = +0.91 pp` (all $< 1.5$ pp).
3. **Recency-Dominated Mid-Dose Reversal (`rev0.75` vs `+0.75`): PASS** — despite near-zero cumulative exposure (`r_obs = −0.047`), reversing Stage 3 flips the entire 7B prior negative: `prior_offset: +0.293 → −0.212 nats`, `trie_raw: +8.63 → −3.95 pp`, `joint: +6.47 → −2.60 pp`, `D: +17.18 → −6.94 pp`, lifting mean utility to `52.41%` (`+3.14 pp` over `r=1.00`)!
4. **Cross-Scale `1B → 7B` Transfer & Functional Form: PASS** —
   - **Zero-shot unrescaled 1B slope on unseen 7B greedy joint gap:** **`R² = 0.864` (`MAE = 0.92 pp` linear; `R² = 0.828, MAE = 1.00 pp` `atanh`)** with **ZERO 7B fitting**!
   - **Theoretical $\operatorname{atanh}(r)$ beats linear exposure at 7B on ALL THREE metrics:**
     - `prior_offset (nats)`: **$\operatorname{atanh}(r)$ `R² = 0.9852`** vs. linear `R² = 0.9005`!
     - `trie_raw_gap (pp)`: **$\operatorname{atanh}(r)$ `R² = 0.9787`** vs. linear `R² = 0.9311`!
     - `joint_gap (pp)`: **$\operatorname{atanh}(r)$ `R² = 0.9659`** vs. linear `R² = 0.9449`!
   - *Cross-scale slope mechanism (honest detail):* 7B's raw logit slope (`0.270`) is `2.2×` smaller than 1B's (`0.600`), explaining why unrescaled 1B `prior_offset` overpredicts 7B nats (`MAE = 0.233`), matching Study `929`'s capacity law (7B LoRA has `20.0M` vs `6.0M` params); yet because 7B logits are sharper, the unrescaled greedy accuracy gap transfers directly within `0.92 pp`!
5. **Complete `Arch-PMD` Recovery Across All 7 Doses: PASS** — max `|Arch-PMD gap|` across all 7 doses is **`1.13 pp` (`< 2.0 pp` criterion; `0.00–0.65 pp` across `0.00..1.00`)**.
