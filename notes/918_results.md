# Weight-Space Archive Prior Calibration vs. Inference-Time Prior-Matched Decoding (Study 918): Complete Certified Results

21 December 2026 · [Preregistration](918_pre.md) · [Script](../src/calweight918.py) · [Certified Score](../results/program/918/score/olmo7/checked.json) (`7863588`)

**Headline finding:** Directly translating Study `915`'s mechanistic diagnosis (that replay pairing biases only the skill-name prior while leaving argument generation intact) into weight space—by running just **50 balanced LoRA steps (~35s on 1 H100) on the agent's own 100 archive records with loss masked strictly to the tool-name prefix tokens (`arch_head_2ep`)**—eliminates **100% of the display reliance gap under standard unconstrained greedy decoding with ZERO inference overhead**:
- On **`ste834` (`n = 800` dev requests):** gap collapses from **`+9.98 pp → −0.00 pp [−0.56, +0.59]`** (`Gap_D: +26.91 → −0.17 pp`), lifting `XY_all` **`49.76% → 53.39%`**, unaided `XY_D` **`45.73% → 53.10%` (+7.37 pp)**, and balanced `B_D` **`53.00% → 53.62%`**.
- On **`ste878` (`n = 460` disjoint dev requests):** gap collapses from **`+9.51 pp → −0.52 pp [−1.17, +0.18]`**, lifting `XY_all` **`50.76% → 53.61%`** and unaided `XY_D` **`45.11% → 52.39%` (+7.28 pp)**, matching inference-time `arch_prior` (`53.68%`) with zero decoding overhead.
- **Why tool-head masking beats naive full-call archive SFT (`arch_sft_2ep`):** Supervising all answer tokens on only 100 archive records induces payload memorization (`ste834 novel copies = 27.89%` vs `23.89%` for `arch_head_2ep`), degrading balanced `B_D` (`53.00% → 52.00%`) and starving **unseen novel calls** (`ste834 novel XY_all = 24.42%`, `novel XY_D = 22.41%`). Masking out JSON argument tokens (`arch_head_2ep`) preserves argument generalization, outperforming `arch_sft_2ep` by **`+3.01 pp` on `ste834 novel XY_all` (`27.43%`)**, **`+5.31 pp` on `ste834 novel XY_D` (`27.72%`)**, **`+2.67 pp` on `ste878 novel conf` (`43.11%`)**, and **`+1.62 pp` on balanced `B_D` (`53.62%`)**.

## 1. Certified Comparison on `ste834` (`n = 800` dev requests × 4 displays, `olmo7` 7B)

All values are exact-call accuracy (`joint`, %) or verbatim training-copy rate (`copies`, %) with 10,000-draw stratified pair bootstrap 95% CIs. `raw` and `arch_prior` rows are from certified Study `916` (`7862509`).

| Method | Overhead | Familiar | Conflicting | **Gap (pp) [95% CI]** | `Gap_D` | **`XY_all`** | **`XY_D`** | `B_D` | **`novel` `XY_all`** | **`novel` `XY_D`** | `novel` Copies |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` (`916`) | 0 (greedy) | 51.26 | 41.28 | +9.98 [+6.29, +13.47] | +26.91 | 49.76 | 45.73 | 53.00 | 23.27 | 20.08 | — |
| `arch_sft_1ep` (25 st) | 0 (greedy) | 51.52 | 48.50 | +3.02 [+1.39, +4.77] | +10.07 | 50.98 | 47.58 | 54.00 | 24.13 | 20.19 | 26.38 |
| `arch_sft_2ep` (50 st) | 0 (greedy) | 51.65 | 51.00 | +0.65 [−0.38, +1.79] | +3.18 | 52.97 | 51.21 | 52.00 | 24.42 | 22.41 | 27.89 |
| `arch_head_1ep` (25 st) | 0 (greedy) | 50.67 | 48.93 | +1.74 [+0.64, +3.01] | +5.44 | 51.44 | 48.04 | 52.38 | 26.16 | 22.42 | 23.81 |
| **`arch_head_2ep` (50 st)** | **0 (greedy)** | **52.47** | **52.47** | **−0.00 [−0.56, +0.59]** | **−0.17** | **53.39** | **53.10** | **53.62** | **27.43** | **27.72** | **23.89** |
| **`arch_prior` (`916`, PMD)** | 1 trie pass | 50.67 | 49.84 | +0.82 [−0.14, +1.88] | +5.32 | 52.96 | **54.13** | **55.25** | 25.88 | **28.19** | — |

## 2. Certified Comparison on `ste878` (`n = 460` disjoint dev requests × 4 displays, `olmo7` 7B)

`raw` and `arch_prior` rows are from certified Study `916d` branch `0` (`7862732`).

| Method | Overhead | Familiar | Conflicting | **Gap (pp) [95% CI]** | `Gap_D` | **`XY_all`** | **`XY_D`** | `B_D` | **`novel` `XY_all`** | **`novel` Conf** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw` (`916d`) | 0 (greedy) | 52.76 | 43.26 | +9.51 [+5.31, +13.83] | +24.69 | 50.76 | 45.11 | 53.70 | 23.89 | 27.53 |
| `arch_sft_1ep` (25 st) | 0 (greedy) | 51.85 | 49.58 | +2.27 [+0.52, +4.14] | +8.75 | 49.27 | 44.93 | 51.74 | 20.77 | 34.13 |
| `arch_sft_2ep` (50 st) | 0 (greedy) | 51.90 | 51.09 | +0.81 [−0.49, +2.06] | +3.54 | 52.61 | 50.69 | 53.04 | 24.11 | 40.44 |
| `arch_head_1ep` (25 st) | 0 (greedy) | 51.59 | 49.24 | +2.34 [+1.25, +3.59] | +5.62 | 51.33 | 47.17 | 51.52 | 24.63 | 39.35 |
| **`arch_head_2ep` (50 st)** | **0 (greedy)** | **52.81** | **53.33** | **−0.52 [−1.17, +0.18]** | **−2.81** | **53.61** | **52.39** | **53.70** | **25.89** | **43.11** |
| **`arch_prior` (`916d`, PMD)** | 1 trie pass | 52.19 | 52.01 | +0.18 [−1.43, +1.85] | +3.96 | **53.68** | **53.12** | **55.65** | **26.45** | 42.82 |

## 3. Decision for Confirmatory Study `919`
Both mechanistically derived methods are clear, complementary winners on development splits:
1. **`arch_prior`** (inference-time convex archive marginal matching — zero weight edits, zero labels, zero hyperparameters, best unaided `XY_D` and balanced `B_D` lift, generalizes cleanly to ALFWorld and across model families without retraining).
2. **`arch_head_2ep`** (weight-space tool-head-only archive calibration — zero inference overhead, strictly dominates naive full-call `arch_sft_2ep` on every metric, especially unseen novel calls).

Both **`arch_prior`** and **`arch_head_2ep`** (alongside `arch_sft_2ep` as the unmasked weight-space ablation) are therefore locked into Independent Confirmatory Study `919` on the untouched 2,307-request STE reserve!
