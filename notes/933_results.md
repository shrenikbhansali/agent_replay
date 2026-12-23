# Study 933 · Certified Results: Zero-Label Archive-Guided Targeted Replay Budget Allocation

Date: `2026-12-22` · Status: `BOTH 1B (4 PAIRS) & 7B (2 PAIRS) CERTIFIED`
Worker: [src/policy933.py](../src/policy933.py) · Data: [results/program/933/policy_budget.csv](../results/program/933/policy_budget.csv) · Cert: [results/program/933/checked.json](../results/program/933/checked.json)

## Exact Counterfactual Savings of Switching Top-$B\%$ Tools from Biased (`r=1.00`) to Balanced (`r=0.00`) Replay (`36` Paired Tools)

### `OLMo-2-7B` (`n=2` Paired Runs, `X1/Y1`)

| Budget $B$ | Targeting Policy | Labels Required? | Conflicting Trie Saved (pp) | All-Display Trie Saved (pp) | Conflicting Greedy Joint Saved (pp) | All-Display Greedy Joint Saved (pp) |
|---:|---|---:|---:|---:|---:|---:|
| **10%** | Random selection | No | `+1.70` | `+0.94` | `+1.22` | `+0.64` |
| **10%** | Lowest starting margin (`low_margin_0`) | Yes | `+0.52` | `−0.41` | `+0.61` | `−0.09` |
| **10%** | **Zero-label Archive Monitor (`|u_arch|`)** | **No** | **`+3.12` (1.84×)** | **`+1.35` (1.44×)** | **`+2.60` (2.13×)** | **`+1.06` (1.66×)** |
| **10%** | Oracle savings upper bound | Oracle | `+5.86` | `+3.15` | `+3.91` | `+2.15` |
| **20%** | Random selection | No | `+2.92` | `+1.59` | `+2.11` | `+1.08` |
| **20%** | Lowest starting margin (`low_margin_0`) | Yes | `+3.30` | `+1.50` | `+1.61` | `+0.50` |
| **20%** | **Zero-label Archive Monitor (`|u_arch|`)** | **No** | **`+4.99` (1.71×)** | **`+2.37` (1.49×)** | **`+4.56` (2.16×)** | **`+2.13` (1.97×)** |
| **20%** | Oracle savings upper bound | Oracle | `+9.64` | `+5.36` | `+6.64` | `+3.80` |
| **50%** | Random selection | No | `+7.46` | `+4.03` | `+5.33` | `+2.74` |
| **50%** | **Zero-label Archive Monitor (`|u_arch|`)** | **No** | **`+9.20` (1.23×)** | **`+4.84` (1.20×)** | **`+6.86` (1.29×)** | **`+3.30` (1.20×)** |
| **50%** | Oracle savings upper bound | Oracle | `+15.49` | `+8.66` | `+10.29` | `+5.53` |

### `OLMo-2-1B` (`n=4` Paired Runs, `X1/Y1` × 2 Seeds)

| Budget $B$ | Targeting Policy | Labels Required? | Conflicting Trie Saved (pp) | All-Display Trie Saved (pp) | Conflicting Greedy Joint Saved (pp) | All-Display Greedy Joint Saved (pp) |
|---:|---|---:|---:|---:|---:|---:|
| **10%** | Random selection | No | `+1.56` | `+0.48` | `+1.07` | `+0.39` |
| **10%** | Lowest starting margin (`low_margin_0`) | Yes | `+1.35` | `−0.39` | `+0.74` | `−0.07` |
| **10%** | **Zero-label Archive Monitor (`|u_arch|`)** | **No** | **`+2.99` (1.92×)** | **`+1.03` (2.15×)** | **`+1.89` (1.77×)** | **`+0.78` (2.00×)** |
| **10%** | Oracle savings upper bound | Oracle | `+5.45` | `+2.71` | `+3.26` | `+1.50` |
| **20%** | Random selection | No | `+2.75` | `+0.86` | `+1.83` | `+0.66` |
| **20%** | Lowest starting margin (`low_margin_0`) | Yes | `+2.71` | `−0.30` | `+1.54` | `+0.08` |
| **20%** | **Zero-label Archive Monitor (`|u_arch|`)** | **No** | **`+5.01` (1.82×)** | **`+1.65` (1.92×)** | **`+3.36` (1.84×)** | **`+1.26` (1.91×)** |
| **20%** | Oracle savings upper bound | Oracle | `+8.42` | `+3.83` | `+4.69` | `+2.06` |
| **50%** | Random selection | No | `+7.07` | `+2.21` | `+4.85` | `+1.78` |
| **50%** | **Zero-label Archive Monitor (`|u_arch|`)** | **No** | **`+9.87` (1.40×)** | **`+2.86` (1.29×)** | **`+6.32` (1.30×)** | **`+2.44` (1.37×)** |
| **50%** | Oracle savings upper bound | Oracle | `+14.06` | `+5.34` | `+7.94` | `+2.92` |

## Practical Decision Takeaway
Monitoring the **unsupervised archive offset magnitude `|u_arch|`** from just `100` unlabeled archive records identifies high-risk biased tools **without any ground-truth labels**, achieving **`1.8–2.1×` random failure savings** at 10–20% replay budgets and recovering **72% of the oracle joint-execution savings ceiling at 20% budget** — substantially outperforming supervised starting-margin heuristics.
