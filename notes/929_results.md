# Study 929 · Certified Results: Adaptation Capacity Law (LoRA r=8 vs. LoRA r=64 vs. Full-Parameter Fine-Tuning)

Date: `2026-12-22` · Status: `10/10 FITS CERTIFIED (8/8 1B + 2/2 7B lora64)`
Protocol: [notes/929_pre.md](929_pre.md) · Worker: [src/adapt929.py](../src/adapt929.py) · Certs: `results/program/929/{olmo1,olmo7}/*/*/checked.json`

## 1. Certified Comparison Across 2.5 Orders of Magnitude of Trainable Parameters (`OLMo-2-1B` & `OLMo-2-7B`, Exact Matched-Batch `couple833` Schedule, Mean of Complementary `X1/Y1`)

| Model & Mode | Trainable Params (% of model) | LR | Greedy `joint_gap` (pp) | Unaided `D` Gap (pp) | Trie `raw_gap` (pp) | Learned Prior Offset (nats) | `Arch-PMD` Residual Gap (pp) | `Arch-PMD` Ceiling (`all`, %) | Top-2 Hard-Neg (`fam / conf`, %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`olmo1 lora8`** (`r=8`) | `6.0M` (`0.41%`) | `1e-4` | **+12.55** | +32.81 | **+19.49** | **+1.237** | `+0.31` | 82.60 | 95.8 / 89.7 |
| **`olmo1 lora64`** (`r=64`, 8× rank) | `48.2M` (`3.16%`) | `1e-4` | **+8.42** | +21.53 | **+12.50** | **+0.689** | **`−0.30`** | 87.89 | 97.6 / 94.5 |
| **`olmo1 full_2e5`** (**100% Full-FT**) | **`1,484.9M` (`100%`)** | `2e-5` | **+5.73** | +13.54 | **+7.77** | **+0.491** | **`−0.39`** | **91.10** | **98.2 / 96.0** |
| **`olmo1 full_5e5`** (**100% Full-FT**, 2.5× LR) | **`1,484.9M` (`100%`)** | `5e-5` | **+4.00** | +5.90 | **+4.17** | **+0.278** | **`+0.44`** | 88.49 | **97.7 / 97.3** |
| **`olmo7 lora64`** (`r=64`, 8× rank) | `159.9M` (`2.14%`) | `1e-4` | **+9.81** | +20.14 | **+13.76** | **+0.740** | **`−1.78`** | **89.99** | **98.2 / 94.7** |

## 2. Two Core Mechanistic Conclusions
1. **Display-Conditioned Skill Priors Are NOT a LoRA Artifact:** Under 100% full-parameter fine-tuning (FP32 master weights, AdamW, `1.48B` trainable params), clean complementary pairing gaps STILL emerge at both `lr=2e-5` (`+5.73 pp` greedy, `+7.77 pp` trie, `+0.491 nats`) and `lr=5e-5` (`+4.00 pp` greedy, `+4.17 pp` trie, `+0.278 nats`), hard-negative discrimination stays `>96–97%`, and **zero-retraining `Arch-PMD` completely erases the gap (`−0.39 pp` / `+0.44 pp`)**.
2. **Low-Rank Adaptation Monotonically Amplifies Display Dependence (`2.5–4.5×`):** Moving from `100%` Full-FT $\to$ `3.16%` LoRA `r=64` $\to$ `0.41%` LoRA `r=8` increases the learned prior offset monotonically (`0.28–0.49 → 0.69 → 1.24 nats`) and greedy gap (`4.00–5.73 → 8.42 → 12.55 pp`) while depressing the calibrated ceiling (`91.1% → 87.9% → 82.6%`). The `full_5e5` LR control rules out small-LR confounding (raising LR 2.5× actually further *reduced* Full-FT display bias to `+0.278 nats`!).
