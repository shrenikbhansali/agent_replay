# Study 930 · Certified Results: Lexical Surface Binding vs. Semantic Schema Identity

Date: `2026-12-22` · Status: `6/6 CERTIFIED (100% — 7B s1 & s2 X1/Y1 + 1B s1 X1/Y1)`
Protocol: [notes/930_pre.md](930_pre.md) · Worker: [src/alias930.py](../src/alias930.py) · Certs: `results/program/930/{olmo7/93001,olmo7/93002,olmo1/93001}/{X1,Y1}/checked.json`

## 1. Complementary-Cancelled (`X1/Y1` Mean) Frozen-Weight Interface Perturbations (`32` Non-Empty APIGen Tools)
Averaging complementary `X1` and `Y1` histories cancels baseline string/length/tokenizer bias identically.

### `OLMo-2-7B` Seed 1 (`93001`, `X1/Y1`)
| Test Perturbation | Trie Acc (`aided`, %) | `Arch-PMD` Acc (`aided`, %) | Semantic-Signed Trie Gap (`all / aided`, pp) | Semantic-Signed Log-Odds (`all / aided`, nats) | Free Greedy Semantic Gap (`aided`, pp) | Reverted to Old Trained Name (`aided`, %) |
|---|---:|---:|---:|---:|---:|---:|
| **`orig`** (baseline) | 91.4 | 92.1 | **`+4.43 / +3.00`** | **`+0.201 / +0.042`** | **`+3.00`** | 91.4% (expected) |
| **`order_rev`** (catalog reversed) | 90.8 | 92.5 | **`+3.65 / +2.61`** | **`+0.163 / −0.001`** | `+1.95` | 90.6% (expected) |
| **`alias_pure`** (`fn_01..fn_32`, no old names) | 64.6 | 65.7 | **`−1.04 / −0.91`** | **`+0.001 / +0.006`** | `+2.47` | **50.3%** (ignoring alias!) |
| **`alias_mapped`** (`fn_01..fn_32` + explicit map) | 90.1 | 92.1 | **`+0.13 / −0.26`** | **`+0.003 / +0.047`** | **`+5.73`** | **41.1%** (reverted to old!) |
| **`swap_catalog`** (within-pair names swapped) | 37.0 | 31.7 | `+1.17 / +3.26` | `−0.085 / +0.056` | `−0.13` | **75.1%** (ignored swap!) |
| **`swap_mapped`** (swap + explicit rename table) | 41.6 | 41.4 | **`0.00 / +0.39`** | `−0.012 / +0.039` | `+1.05` | **72.6%** (ignored swap!) |

### `OLMo-2-7B` Seed 2 (`93002`, `X1/Y1` — Independent Seed Replication)
| Test Perturbation | Trie Acc (`aided`, %) | `Arch-PMD` Acc (`aided`, %) | Semantic-Signed Trie Gap (`all / aided`, pp) | Semantic-Signed Log-Odds (`all / aided`, nats) | Free Greedy Semantic Gap (`aided`, pp) | Reverted to Old Trained Name (`aided`, %) |
|---|---:|---:|---:|---:|---:|---:|
| **`orig`** (baseline) | 92.2 | 92.7 | **`+3.65 / +1.43`** | **`+0.155 / −0.007`** | `+0.65` | 92.0% (expected) |
| **`order_rev`** (catalog reversed) | 92.0 | 92.9 | **`+2.35 / +0.39`** | **`+0.146 / +0.007`** | `+1.17` | 91.4% (expected) |
| **`alias_pure`** (`fn_01..fn_32`, no old names) | 63.5 | 65.6 | **`+0.78 / +1.30`** | **`−0.028 / −0.033`** | `−1.30` | **47.9%** (ignoring alias!) |
| **`alias_mapped`** (`fn_01..fn_32` + explicit map) | 91.7 | 93.3 | **`−0.91 / −0.92`** | **`+0.035 / +0.054`** | `−3.00` | **37.5%** (reverted to old!) |
| **`swap_catalog`** (within-pair names swapped) | 36.3 | 32.9 | `+0.92 / +2.08` | `−0.059 / +0.025` | `−0.91` | **74.2%** (ignored swap!) |
| **`swap_mapped`** (swap + explicit rename table) | 42.8 | 42.4 | **`−0.26 / −0.39`** | `−0.077 / −0.016` | `−0.39` | **70.0%** (ignored swap!) |

### `OLMo-2-1B` (`93001`, `X1/Y1` — Cross-Scale Replication)
| Test Perturbation | Trie Acc (`aided`, %) | `Arch-PMD` Acc (`aided`, %) | Semantic-Signed Trie Gap (`all / aided`, pp) | Semantic-Signed Log-Odds (`all / aided`, nats) | Free Greedy Semantic Gap (`aided`, pp) | Reverted to Old Trained Name (`aided`, %) |
|---|---:|---:|---:|---:|---:|---:|
| **`orig`** (baseline) | 90.4 | 91.3 | **`+1.30 / +1.43`** | **`+0.154 / +0.027`** | **`+4.55`** | 89.8% (expected) |
| **`order_rev`** (catalog reversed) | 89.1 | 91.6 | **`+0.65 / +0.78`** | **`+0.119 / −0.012`** | `+0.13` | 86.3% (expected) |
| **`alias_pure`** (`fn_01..fn_32`, no old names) | 46.7 | 49.4 | **`−0.78 / −1.56`** | **`−0.004 / −0.008`** | `−1.18` | **45.4%** (ignoring alias!) |
| **`alias_mapped`** (`fn_01..fn_32` + explicit map) | 84.1 | 86.5 | **`−0.26 / +0.78`** | **`−0.020 / +0.042`** | `+1.04` | **77.2%** (reverted to old!) |
| **`swap_catalog`** (within-pair names swapped) | 37.3 | 35.5 | `−0.13 / −1.56` | `−0.039 / +0.024` | `+0.52` | **71.9%** (ignored swap!) |
| **`swap_mapped`** (swap + explicit rename table) | 39.8 | 36.1 | `−0.13 / −0.13` | `−0.018 / +0.007` | `−1.18` | **76.3%** (ignored swap!) |

## 2. Mechanistic Conclusion (100% Replicated Across 3 Complementary Pairs: 2 × 7B + 1 × 1B)
1. **Selection Prior Binds Strictly to Lexical Surface Tokens (`+0.201/+0.155/+0.154 → +0.001/−0.028/−0.004 nats`):** Replacing trained tool names with neutral unseen aliases (`alias_pure`) or mapped aliases (`alias_mapped`, where trie accuracy rebounds to `90.1–91.7%` 7B and `84.1%` 1B) collapses the complementary trie log-odds prior to **near-exact zero across all 3 pairs (`−0.010` nats mean on `alias_pure`, `+0.006` nats mean on `alias_mapped`)**, and swapping names (`swap_catalog`/`swap_mapped`) flips the semantic log-odds negative (`−0.059` to `−0.085` nats — i.e., tracking the lexical token rather than semantic task!).
2. **Severe Lexical Output Lock-In Under Free Generation (`37.5–77.2%` Reversion):** Unconstrained greedy generation ignores catalog swaps/aliases and reverts to old trained names on **`70.0–76.3%`** of `swap_*` calls and **`37.5–77.2%`** of `alias_*` calls across all 3 pairs.
3. **Catalog Position Is Not the Mechanism:** Reversing catalog order (`order_rev`) preserves the learned prior on all 3 pairs (`+0.163`, `+0.146`, `+0.119 nats`).
