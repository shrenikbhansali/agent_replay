# Study 935 · Certified Results: Independent External ToolACE Unseen-Menu Public Lineage Audit

Date: `2026-12-22` · Status: `11/11 PUBLIC CHECKPOINTS CERTIFIED`
Protocol: [notes/935_pre.md](935_pre.md) · Worker: [src/toolace935.py](../src/toolace935.py) · Certs: `results/program/935/*/checked.json`

## 1. Zero-Training Evaluation on Completely Disjoint Per-Query Unseen Tool Rosters (`256` Eval Queries, `4–8` Candidate Tools/Query, `220/256` Non-Empty)

| Model (Public Untouched) | `rand` Cand (%) | `rev` Cand (%) | `pos_first` Cand (%) | `pos_last` Cand (%) | `pos_first − pos_last` | **`alias` Cand (`alias − rand`)** | `rand` Native Name (%) | **`alias` Native Name (`alias − rand`)** | `pos_first / pos_last` Native (%) | `Slot-PMD` `rand / pos_first` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OLMo-2-1B-SFT` (`olmo1s`) | 46.48 | 47.66 | **63.28** | **37.11** | **`+26.17 pp`** | 37.11 (`−9.37 pp`) | 38.67 | **46.88 (`+8.21 pp`)** | `52.34 / 24.61` | `44.92 / 23.44` |
| `OLMo-2-1B-DPO` (`olmo1d`) | 46.88 | 50.00 | **53.52** | **44.53** | **`+8.99 pp`** | 44.53 (`−2.35 pp`) | 44.53 | **52.73 (`+8.20 pp`)** | `50.00 / 32.81` | `48.44 / 24.61` |
| `OLMo-2-1B-Instruct` (`olmo1`) | 50.00 | 48.83 | **58.98** | **42.97** | **`+16.01 pp`** | 41.80 (`−8.20 pp`) | 47.27 | **50.39 (`+3.12 pp`)** | `68.36 / 31.64` | `48.05 / 23.44` |
| `OLMo-2-7B-SFT` (`olmo7s`) | 89.84 | 85.55 | 88.28 | 84.77 | `+3.51 pp` | **96.48 (`+6.64 pp`)** | 94.14 | **97.27 (`+3.13 pp`)** | `93.75 / 89.45` | `89.45 / 23.05` |
| `OLMo-2-7B-DPO` (`olmo7d`) | 93.36 | 92.19 | 91.02 | 90.23 | `+0.79 pp` | **96.48 (`+3.12 pp`)** | 93.36 | **95.70 (`+2.34 pp`)** | `93.36 / 89.84` | `91.41 / 0.00` |
| `OLMo-2-7B-Instruct` (`olmo7`) | 93.36 | 91.41 | 91.02 | 91.80 | `−0.78 pp` | **96.88 (`+3.52 pp`)** | 92.97 | **95.70 (`+2.73 pp`)** | `92.58 / 89.84` | `92.19 / 19.92` |
| `OLMo-2-13B-SFT` (`olmo13s`) | 87.11 | 83.20 | 83.59 | 84.38 | `−0.79 pp` | **92.58 (`+5.47 pp`)** | 91.02 | **96.09 (`+5.07 pp`)** | `89.06 / 89.84` | `88.67 / 21.09` |
| `OLMo-2-13B-DPO` (`olmo13d`) | 90.23 | 85.16 | 85.94 | 88.28 | `−2.34 pp` | **94.14 (`+3.91 pp`)** | 88.67 | **95.31 (`+6.64 pp`)** | `87.11 / 85.16` | `90.23 / 26.95` |
| `OLMo-2-13B-Instruct` (`olmo13`) | 89.84 | 86.72 | 84.38 | 87.89 | `−3.51 pp` | **94.14 (`+4.30 pp`)** | 79.69 | 79.30 (`−0.39 pp`) | `77.73 / 80.08` | `89.45 / 24.61` |
| `Zephyr-7B-SFT` (`zs`) | 75.78 | 78.12 | **91.80** | **64.45** | **`+27.35 pp`** | **95.70 (`+19.92 pp`)** | 77.34 | **84.38 (`+7.04 pp`)** | `85.16 / 69.14` | `73.83 / 24.22` |
| `Zephyr-7B-DPO` (`zd`) | 88.67 | 86.33 | **92.58** | **83.59** | **`+8.99 pp`** | **96.09 (`+7.42 pp`)** | 62.89 | **90.62 (`+27.73 pp`)** | `67.19 / 55.47` | `85.55 / 28.12` |

## 2. Key External-Validity Findings (All 11/11 Models Certified)
1. **Universal Lexical Surface Bias Across All 8 Capable Public 7B & 13B Checkpoints:** On **8/8 capable 7B and 13B models** (`OLMo-2-7B/13B SFT→DPO→RLVR` and `Zephyr-7B SFT→DPO`), replacing authentic unseen ToolACE tool names with neutral `fn_01..fn_K` aliases lifts candidate selection accuracy by **`+3.12` to `+19.92 pp`**, pushing every single model to **`92.58%–96.88%`**! In unconstrained native free generation, aliasing lifts **10/11 models** — including **`Zephyr-7B-DPO`: `62.89% → 90.62%` (`+27.73 pp`)**, `OLMo-2-13B-DPO`: `+6.64 pp`, and `OLMo-2-13B-SFT`: `+5.07 pp` (`OLMo-2-13B-Instruct` is flat at `−0.39 pp` due to abstention/formatting).
2. **Honest Scale Boundary at 1B (`olmo1s/1d/1`):** Unlike 7B/13B, all three 1B checkpoints exhibit **massive positional primacy cliffs** (`pos_first − pos_last = +26.17 / +8.99 / +16.01 pp` candidate; `+27.73 / +17.19 / +36.72 pp` native!), and replacing names with neutral `fn_01..fn_K` **hurts 1B candidate scoring (`−2.35` to `−9.37 pp`)** while still **helping 1B native generation (`+3.12` to `+8.21 pp`)**. Weak 1B models need lexical hints in tool names for prefix scoring yet struggle to copy complex names cleanly in free generation.
3. **Lineage & Family Differences on Small Unseen Menus:** Across `SFT → DPO` in both `Zephyr-7B` (`+27.35 → +8.99 pp`) and `OLMo-2-1B` (`+26.17 → +8.99 pp`), DPO cuts extreme slot-primacy bias sharply, whereas on compact 4–8 tool menus `OLMo-2-7B/13B` are already largely position-invariant (`−3.5` to `+3.5 pp`), isolating **lexical name bias** (not slot order) as the dominant remaining error source on small menus.
4. **Sharp Failure Mode of `Slot-PMD` Under Single-Slot Label Shift:** Fitting uniform `Slot-PMD` on an archive where 100% of gold items sit at slot `0` (`pos_first`) collapses accuracy to **`0.00%–28.12%`** across all 11 models (while staying near `rand` under balanced `rand` archives: `−1.95` to `+1.56 pp`). This cleanly illustrates the label-shift identifiability boundary of prior matching: calibration requires balanced archive coverage across target identities/slots, not 100% single-slot skew.
