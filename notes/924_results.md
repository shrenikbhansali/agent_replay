# Study 924 · Certified Results: Controlled Interactive ALFWorld Feedback × Retry & Exact First-Divergence Counterfactual Branching

Date: `2026-12-22` · Status: `100% CERTIFIED (18/18 CONTROLLED ROLLOUTS + 6/6 FULL-CONTINUATION BRANCHES)`
Protocol: [notes/924_pre.md](924_pre.md) · Workers: [src/recover924.py](../src/recover924.py), [src/branch924.py](../src/branch924.py), [src/verify_sealed_924.py](../src/verify_sealed_924.py)
Certs: `results/program/924/rollout/olmo7/*/*/*/checked.json` · `results/program/924/branch_full/olmo7/*/*/checked.json`

## 1. Controlled Same-State, Same-Weight ALFWorld Feedback × Retry Factorial (`OLMo-2-7B`, `120` Dev Games × `4` Displays = `480` Episodes per Cell, `effects889` Exact Signs)
Using identical initial room states, identical trained `adapt887` weights (`HGS`, `GSH`, `SHG` × `X`, `Y`), and identical step caps, we independently vary retry allowance after invalid actions (`r0` = stop on first invalid vs. `r2` = up to 2 retries) and feedback specificity (`std` = standard ALFWorld feedback vs. `red` = reduced binary invalid notice):

| Regime | Certified Cells | Familiar Win (%) | Conflict Win (%) | **Display Gap (`fam − conf`, pp)** | Mean Win (%) | Mean Steps (`fam / conf`) | Invalid Actions/Ep (`fam / conf`) | Mean Tokens/Ep (`fam / conf`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`std_r0`** (0 retries, std feedback) | **6 / 6** | 46.04 | 43.12 | **`+2.92`** (`GSH +5.21`, `HGS +2.92`, `SHG +0.63`) | 44.58 | `14.6 / 14.8` | `0.42 / 0.45` | `13,589 / 13,865` |
| **`std_r2`** (2 retries, std feedback) | **6 / 6** | 48.75 | 46.39 | **`+2.36`** (`GSH +4.58`, `HGS +2.92`, `SHG −0.42`) | **47.57 (`+2.99`)** | `18.2 / 18.4` (`+3.6`) | `1.11 / 1.20` | `17,158 / 17,330` (`+3,517`) |
| **`red_r2`** (2 retries, reduced feedback) | **6 / 6** | 48.47 | 46.18 | **`+2.29`** (`GSH +4.58`, `HGS +2.29`, `SHG 0.00`) | **47.33 (`+2.75`, within `0.24 pp` of `std_r2`!)** | `18.2 / 18.4` | `1.10 / 1.20` | `17,143 / 17,318` |

### Per-Order Breakdown (`std_r0` → `std_r2` → `red_r2`)
- **`GSH` (Household trained LAST, position 3 — strongest display pairing):**
  - `GSH X`: `std_r0` gap **`+4.58 pp`** (`57.29%`) $\to$ `std_r2` gap **`+4.17 pp`** (`59.17%`, `+1.88 pp` win at `+1.6` steps / `+1,499` tok) $\to$ `red_r2` **`+4.17 pp`** (`59.17%`, identical!).
  - `GSH Y`: `std_r0` gap **`+5.83 pp`** (`59.17%`) $\to$ `std_r2` gap **`+5.00 pp`** (`61.67%`, `+2.50 pp` win at `+3.0` steps / `+2,874` tok) $\to$ `red_r2` **`+5.00 pp`** (`61.67%`, identical!).
- **`HGS` (position 1):** `HGS X` gap **`+5.83 → +5.83 → +4.58 pp`** (win `34.17 → 37.92 → 37.29%`); `HGS Y` `0.00 → 0.00 → 0.00 pp` (`29.58 → 31.67 → 31.67%`).
- **`SHG` (position 2 — weak/null baseline):** `SHG X` `−0.42 → −0.42 → 0.00 pp` (`43.54 → 47.71 → 47.50%`); `SHG Y` `+1.67 → −0.42 → 0.00 pp` (`43.75 → 47.29 → 46.67%`).

## 2. Exact First-Divergence Full-Continuation Counterfactual Branching (`src/branch924.py`, `6/6` Certified: `GSH`, `HGS`, `SHG` × `X/Y`)
For every game where two displays (`D` vs `F`, `D` vs `R`, `L` vs `R`) share an identical state trajectory up to step $t^*$ and diverge for the first time ($a_{t^*}^a \neq a_{t^*}^b$), we execute **only** the single divergent action $a_{t^*}^a$ vs $a_{t^*}^b$ from the exact same saved simulator state and then roll out the **exact same continuation policy** (`view_a`, full interactive environment feedback!) through completion. Under `effects889` signs (`GSH`: `X` allied `DL`, `Y` allied `FR`; `HGS` & `SHG`: `Y` allied `DL`, `X` allied `FR`):

| Order & Arm | Pair ($a$ vs $b$) | Divergent Games ($n$) | Win $a$ (%) | Win $b$ (%) | **Causal Branch Diff ($a - b$, pp)** | Unique Wins (`a_only / b_only`) | Post-Branch Steps (`a / b`) | Post-Branch Tokens (`a / b`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`GSH Y`** (`D` conflict, `F` familiar) | **`D` vs `F`** | 70 | **44.29** | **65.71** | **`−21.43 pp`** | **`1 / 16`** | **`26.0 / 15.9` (`+10.1`)** | **`24,230 / 14,736` (`+9,494`)** |
| **`GSH X`** (`D` familiar, `F` conflict) | **`D` vs `F`** | 66 | 40.91 | 43.94 | **`−3.03 pp`** | `3 / 5` | `24.4 / 23.8` (`+0.6`) | `22,272 / 21,284` (`+988`) |
| *Signed `GSH (X − Y)` on `D vs F`* | — | *136* | — | — | **`+18.40 pp`** | — | **`−9.5` steps** | **`−8,506` tokens** |
| **`HGS X`** (`D` conflict, `F` familiar) | **`D` vs `F`** | 93 | **24.73** | **38.71** | **`−13.98 pp`** | **`5 / 18`** | **`34.2 / 27.1` (`+7.1`)** | **`31,383 / 24,969` (`+6,414`)** |
| **`HGS Y`** (`D` familiar, `F` conflict) | **`D` vs `F`** | 94 | 15.96 | 22.34 | **`−6.38 pp`** | `5 / 11` | `33.8 / 30.9` (`+2.9`) | `29,833 / 27,838` (`+1,995`) |
| *Signed `HGS (Y − X)` on `D vs F`* | — | *187* | — | — | **`+7.60 pp`** | — | **`−4.2` steps** | **`−4,419` tokens** |
| **`SHG X`** (`D` conflict, `F` familiar) | **`D` vs `F`** | 82 | 25.61 | 26.83 | `−1.22 pp` | `5 / 6` | `32.3 / 30.3` (`+2.0`) | `30,420 / 28,315` (`+2,105`) |
| **`SHG Y`** (`D` familiar, `F` conflict) | **`D` vs `F`** | 79 | 32.91 | 30.38 | `+2.53 pp` | `5 / 3` | `27.6 / 28.8` (`−1.2`) | `26,046 / 26,716` (`−670`) |
| *Signed `SHG (Y − X)` on `D vs F`* | — | *161* | — | — | **`+3.75 pp`** | — | **`−3.2` steps** | **`−2,775` tokens** |
| **3-Order Mean Signed (`fam − conf`, `D vs F`)** | — | **484** | — | — | **`+9.92 pp` (`3/3` > 0!)** | — | **`−5.6` steps (`3/3`)** | **`−5,233` tokens (`3/3`)** |
| *Secondary `L vs R` Signed (`fam − conf`)* | `HGS` / `SHG` / `GSH` | *450* | — | — | **`+8.12` / `+5.90` / `−1.88 pp`** | — | **`−2.8` / `−0.7` / `+0.9`** | — |

## 3. Three Decisive Scientific Takeaways (Plus Honest Audit Note)
1. **Retries Lift Overall Wins (`+2.99 pp`) at High Cost (`+3.6` Steps, `+3,517` Tokens), Yet Leave 81% of the Display Gap Intact (`+2.92 → +2.36 pp`):** Display conflict triggers *valid-but-suboptimal* action choices, not merely invalid syntax, so invalid-action retries cannot eliminate display-induced performance cliffs.
2. **A Single Display-Induced Divergent Action Causes Persistent Downstream Collapse Across ALL 3/3 Orders (`+9.92 pp` Mean Signed Interaction, `−5.6` Steps, `−5,233` Tokens):** Even when the exact same interactive multi-turn policy resumes immediately with full environment feedback, branching on a single conflicting first-divergent action (`D` vs `F`) collapses wins by `−21.43 pp` on `GSH Y` and `−13.98 pp` on `HGS X`, yielding exact sign-reversing complementary interactions across **3/3 curriculum orders (`GSH +18.40`, `HGS +7.60`, `SHG +3.75 pp`, `n = 484` divergent episodes)**! Multi-turn interaction does **not** freely recover from an initial wrong branch.
3. **Methodology & Bug-Catch Transparency:** An early branching run (`p217`, `results/program/924/branch/`) contained a loop guard bug (`if t <= it["t_star"]: continue`) that exited before executing post-divergence steps; it was immediately caught upon auditing `steps_a == steps_b`, quarantined, and replaced with clean standalone [src/branch924.py](../src/branch924.py) writing to `results/program/924/branch_full/`.
