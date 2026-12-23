# Studies 928 & 932 · Certified Results: Learning Regimes (`SFT-T`, `SFT-U`, `Self-Distill L→D / DFRL`, `On-Policy GRPO Outcome-RL`) vs. Frozen Best-of-$k$ Search

Date: `2026-12-22` · Status: `5/5 RUNS CERTIFIED (OLMo-2-7B: 92801 B, 92802 B, 92801 X1 · OLMo-2-1B: 92801 B, 92801 X1)`
Protocol: [notes/928_pre.md](928_pre.md) · Worker: [src/regime928.py](../src/regime928.py)
Certs: `results/program/928/{olmo7,olmo1}/*/*/checked.json`

## 1. Complete 5-Run Comparison Across Scales & Starting Biases (32 Clean 100%-Non-Empty APIGen Tools, `162/256` Strictly Novel Payloads, ZERO `{}` Calls)

| Model & Start | Regime | Train Verifier Calls | Test Calls/Req | Unaided `D` All (%) | **Unaided `D` Strictly Novel (%)** | All Displays (`DFRL`, %) | Assisted `L` (%) | `L → D` Cliff (pp) | Assigned Gap (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`7B 92801 B`** | `0` (Frozen Greedy) | `0` | `1.00` | `73.05` | `69.14` | `78.52` | `79.30` | `−6.25` | `0.00` |
| | Frozen Best-of-4 / **Best-of-16** | `0` | `1.82` / `4.00` | `76.95` / **`84.77`** | `74.07` / **`81.48`** | — | `85.94` / `87.89` | `−8.99` / `−3.12` | — |
| | `SFT_T` (Recorded Imitation) | `1,536` | `1.00` | `78.12` | `75.31` | `83.50` | `85.16` | `−7.04` | `0.00` |
| | `RL_GRPO` (On-Policy Outcome-RL) | `3,072` | `1.00` | `79.30` | `75.31` | `82.32` | `83.20` | `−3.90` | `0.00` |
| | `SFT_U` (Uniform Cross-Display) | `1,536` | `1.00` | `82.03` | `77.16` | **`84.67`** | **`85.94`** | `−3.91` | `0.00` |
| | **`SD_LD` (Self-Distill `L → D`)** | **`384`** | `1.00` | **`82.81`** | `79.01` | `82.81` | `82.42` | **`+0.39`** | `0.00` |
| | **`SD_L4` (Self-Distill `L → DFRL`)** | **`384`** | `1.00` | `82.42` | **`79.63`** | `84.57` | `83.98` | `−1.56` | `0.00` |
| **`7B 92802 B`** | `0` (Frozen Greedy) | `0` | `1.00` | `72.66` | `70.99` | `79.79` | `82.42` | `−9.76` | `0.00` |
| | Frozen Best-of-4 / **Best-of-16** | `0` | `1.92` / `4.16` | `78.12` / **`82.81`** | `73.46` / **`80.25`** | — | — | — | — |
| | `SFT_T` | `1,536` | `1.00` | `78.91` | `74.69` | `84.08` | `85.94` | `−7.03` | `0.00` |
| | `RL_GRPO` | `3,072` | `1.00` | `75.39` | `70.99` | `80.76` | `82.42` | `−7.03` | `0.00` |
| | `SFT_U` | `1,536` | `1.00` | `82.03` | `77.16` | **`85.74`** | **`87.11`** | `−5.08` | `0.00` |
| | **`SD_LD`** | **`384`** | `1.00` | **`82.81`** *(ties Bo16!)* | **`77.78`** | `83.89` | `82.03` | **`+0.78`** | `0.00` |
| | **`SD_L4`** | **`384`** | `1.00` | `80.86` | `75.93` | `83.30` | `82.81` | `−1.95` | `0.00` |
| **`7B 92801 X1`** | `0` (Biased Frozen Greedy) | `0` | `1.00` | `64.06` | `61.73` | `77.93` | `82.03` | **`−17.97`** | **`+5.73`** |
| | Frozen Best-of-4 / Best-of-16 | `0` | `2.31` / `5.15` | `71.48` / `76.56` | `70.37` / `75.93` | — | — | — | — |
| | `SFT_T` | `1,536` | `1.00` | `74.61` | `71.60` | `81.84` | `83.59` | `−8.98` | `−0.26` |
| | `RL_GRPO` | `3,072` | `1.00` | `68.36` | `65.43` | `79.79` | `83.20` | `−14.84` | **`+4.17`** |
| | **`SFT_U`** | `1,536` | `1.00` | **`83.98`** (`+7.4` vs Bo16!) | `78.40` | **`85.94`** | **`86.33`** | **`−2.35`** | `+1.82` |
| | **`SD_LD`** | **`384`** | `1.00` | **`82.42`** (`+5.9` vs Bo16!) | **`79.63`** (`+3.7` vs Bo16!) | `84.47` | `84.77` | **`−2.35`** | `+1.04` |
| | **`SD_L4`** | **`384`** | `1.00` | `81.64` (`+5.1` vs Bo16!) | `77.16` | `84.57` | `85.16` | `−3.52` | **`+0.78`** |
| **`1B 92801 B`** | `0` (Frozen Greedy) | `0` | `1.00` | `52.73` | `52.47` | `71.78` | `80.47` | **`−27.74`** | `0.00` |
| | Frozen Best-of-4 / Best-of-16 | `0` | `2.31` / `5.93` | `64.45` / `73.44` | `60.49` / `67.28` | — | `85.55` / `87.11` | `−21.10` / `−13.67` | — |
| | `SFT_T` | `1,536` | `1.00` | `60.16` | `57.41` | `76.95` | `83.20` | `−23.04` | `0.00` |
| | `RL_GRPO` | `3,072` | `1.00` | `65.23` | `59.88` | `75.49` | `80.86` | `−15.63` | `0.00` |
| | **`SFT_U`** | `1,536` | `1.00` | `79.69` (`+6.3` vs Bo16!) | `74.07` | **`81.64`** | `82.42` | `−2.73` | `0.00` |
| | **`SD_LD`** | **`384`** | `1.00` | **`82.42`** (`+9.0` vs Bo16!) | **`76.54`** (`+9.3` vs Bo16!) | `77.64` | `76.56` | **`+5.86`** | `0.00` |
| | **`SD_L4`** | **`384`** | `1.00` | `78.91` (`+5.5` vs Bo16!) | `72.84` | `80.57` | `82.03` | `−3.12` | `0.00` |
| **`1B 92801 X1`** | `0` (Biased Frozen Greedy) | `0` | `1.00` | `51.56` | `48.77` | `70.70` | `78.12` | **`−26.56`** | **`+6.25`** |
| | Frozen Best-of-4 / Best-of-16 | `0` | `2.44` / `6.59` | `60.55` / `69.14` | `54.32` / `62.96` | — | `84.38` / `88.28` | `−23.83` / `−19.14` | — |
| | `SFT_T` | `1,536` | `1.00` | `64.84` | `59.26` | `78.22` | `83.59` | `−18.75` | `+3.91` |
| | `RL_GRPO` | `3,072` | `1.00` | `61.33` | `56.79` | `75.29` | `81.64` | `−20.31` | **`+5.21`** |
| | **`SFT_U`** | `1,536` | `1.00` | `78.91` (`+9.8` vs Bo16!) | `74.07` | **`81.84`** | `82.81` | `−3.90` | `+0.78` |
| | **`SD_LD`** | **`384`** | `1.00` | **`80.08`** (`+10.9` vs Bo16!) | **`74.69`** (`+11.7` vs Bo16!) | `77.25` | `77.73` | **`+2.35`** | `+3.12` |
| | **`SD_L4`** | **`384`** | `1.00` | `77.73` (`+8.6` vs Bo16!) | `74.07` | `80.76` | `83.20` | `−5.47` | **`−0.52`** |

## 2. Five-Run Synthesis (5/5 Consistent Winner!)
1. **Cross-Display Transfer (`SD_LD`, `SD_L4`, `SFT_U`) Beats Recorded Imitation (`SFT_T`) AND On-Policy `RL_GRPO` on 5/5 Runs Across Both Scales:**
   - Mean unaided `D` across all 5 runs: Frozen `62.81%` $\to$ `RL_GRPO` (`3,072` calls) `69.92%` $\to$ `SFT_T` (`1,536` calls) `71.33%` $\to$ **`SD_L4` (`384` calls!) `80.31%`** $\to$ **`SFT_U` (`1,536` calls) `81.33%`** $\to$ **`SD_LD` (`384` calls!) `82.11%`**!
   - At **4× lower verifier cost than `SFT_T`** and **8× lower verifier cost than `RL_GRPO`**, `SD_LD` beats `SFT_T` by **`+10.78 pp`** mean (`5/5`) and beats `RL_GRPO` by **`+12.19 pp`** mean (`5/5`).
2. **Surpassing Unaided Frozen Best-of-16 Search (Study `932`):** Single-shot (`k=1`, zero test-time verifier!) `SD_LD` (`384` train calls) **strictly beats Frozen Best-of-16 (`4.0–6.6` test-time verifier calls/req) on 3/5 runs (`+5.86 pp` on `7B X1`, `+8.98 pp` on `1B B`, `+10.94 pp` on `1B X1`, and `+3.7` to `+11.7 pp` strictly novel!)**, ties it on `7B B2` (`82.81 vs 82.81%`), and recovers 89% of it on `7B B1` (`82.81 vs 84.77%`). Because the aided scaffold (`L`) unlocks solutions unreachable even in 16 unaided draws, distilling `L → D` creates genuine one-shot unaided capability beyond unaided Best-of-16!
3. **Why On-Policy `RL_GRPO` Trails (`69.9%` vs `82.1%`) AND Preserves Bias (`+4.17 / +5.21 pp` on `X1`):** Display-local on-policy RL can only reinforce trajectories already sampled within each prompt display; it cannot transfer aided-`L` discoveries directly into unaided-`D` prompts, and on biased starts (`X1`) it retains **73–83%** of the imposed display bias (`+5.73 → +4.17 pp` 7B; `+6.25 → +5.21 pp` 1B), whereas `SD_L4` collapses it (`+0.78 / −0.52 pp`).
4. **Honest Pareto Trade-Off (`SD_LD` vs `SD_L4` vs `SFT_U`):** `SD_LD` maximizes pure unaided `D` (`82.11%`) and eliminates `L→D` withdrawal cliffs (`+1.41 pp` mean) at a slight cost to assisted `L` at 1B (`−3.9 pp`); `SD_L4` (`384` calls) preserves and lifts ALL four displays simultaneously (`82.75%` all, `80.31%` `D`); `SFT_U` (`1,536` calls) achieves the highest all-display mean (`83.97%`) when 4× higher verifier budgets are available.
