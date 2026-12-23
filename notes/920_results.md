# Study 920 · Certified Results: Measurement Validation, Payload-Novelty / Empty-Call Stratification & Data Census

Date: `2026-12-22` · Status: `CPU CERTIFIED (GPU Spot Check Staged in p212)`
Protocol: [notes/920_pre.md](920_pre.md) · Worker: [src/audit920.py](../src/audit920.py) · Job: `ci1-c920b` (`7876226`, 3.45s) · Certificate: [results/program/920/checked.json](../results/program/920/checked.json)

## 1. Independent Reproduction of Exploratory Check-in 1 Calculations
Independently reconstructed from the sealed `878` cohort (`460` requests), `884` exact-match grades, `881` Wave-1 acceptances, and `916` selector predictions & oracle-prefix continuations (`10,000`-draw paired bootstrap over `46` APIs stratified by release):
- **Balanced-start `T` vs `I` (`B` parent):**
  - `olmo7`: `24/368` movable records, `19/46` nonzero tools | `I - T` value (all displays) = **`+0.65 pp [+0.16, +1.20]`** | aligned `T - I` = **`+0.43 pp [-0.33, +1.30]`**.
  - `olmo1`: `45/368` movable records, `22/46` nonzero tools | `I - T` value (all displays) = **`+1.03 pp [+0.00, +2.28]`** | aligned `T - I` = **`+1.30 pp [-0.22, +3.15]`**.
- **Crossed Selector/Executor Decomposition `V(00), V(10), V(01), V(11)` (6 assigned histories, unaided `D`):**
  - `olmo7 U2 raw_name`: `00=46.59% → 10=51.99% / 01=49.38% → 11=56.12%` | `gain=+9.53 pp`, `sel=+6.07 pp`, `exec=+3.46 pp`.
  - `olmo7 U2 arch_prior`: `00=53.12% → 10=53.95% / 01=58.22% → 11=58.22%` | `gain=+5.11 pp`, `sel=+0.42 pp [-0.51, +1.45]`, `exec=+4.69 pp [+1.65, +7.92]`.
  - Calibration contracts the 7B `U2` selector contribution by **`5.65 pp [+1.67, +9.82]`** (`5.87 pp [+1.00, +11.03]` at 1B).

## 2. Critical Finding: Empty `{}` Calls Drive 83% of the Exploratory 7B `U2` Execution Gain
Stratifying the `460` development requests into **0-argument empty `{}` calls** (`n=173`, 21 APIs), **seen non-empty calls** (`n=230`, 33 APIs), and **strictly novel non-empty calls** absent from both original teaching and both practice waves (`n=57`, 22 APIs) reveals a decisive confounder in the exploratory STE self-training lead ([results/program/920/swaps.csv](../results/program/920/swaps.csv)):

| Model, Update, Selector (Unaided `D`) | Stratum | $n$ | `00` | `10` | `01` | `11` | Gain (pp) | Selection (pp) | Execution (pp) [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `olmo7 U2 arch_prior` | All 460 | 460 | 53.12 | 53.95 | 58.22 | 58.22 | +5.11 | +0.42 | **+4.69** [+1.65, +7.92] |
| `olmo7 U2 arch_prior` | **`empty {}`** | **173** | **84.10** | **86.99** | **94.70** | **96.05** | **+11.95** | **+1.54** | **+10.41 [+3.12, +19.03]** |
| `olmo7 U2 arch_prior` | `seen_nonempty` | 230 | 34.28 | 34.06 | 35.94 | 34.86 | +0.58 | −0.43 | **+1.01 [−2.67, +4.87]** |
| `olmo7 U2 arch_prior` | `strict_novel` | 57 | 35.09 | 35.09 | 37.43 | 37.72 | +2.63 | +0.44 | **+2.19 [−5.00, +8.77]** |
| `olmo1 U2 arch_prior` | `empty {}` | 173 | 75.53 | 81.12 | 79.38 | 86.61 | +11.08 | +6.41 | **+4.67 [+0.44, +9.12]** |
| `olmo1 U2 arch_prior` | `seen_nonempty` | 230 | 25.00 | 25.51 | 25.43 | 26.52 | +1.52 | +0.79 | **+0.73 [−1.58, +3.07]** |
| `olmo1 U2 arch_prior` | `strict_novel` | 57 | 22.81 | 25.73 | 25.15 | 28.95 | +6.14 | +3.36 | **+2.78 [+0.00, +6.48]** |

**Scientific Implication:** The large apparent 7B unaided execution gain (`+4.69 pp`) was overwhelmingly an **empty-argument formatting / hallucinated-argument suppression gain (`+10.41 pp`)** on 0-argument calls (where the base checkpoint already had `84.1%` accuracy and occasionally emitted spurious arguments), whereas non-empty argument execution was statistically flat (`+1.01 pp` seen, `+2.19 pp` novel). This directly motivated building our **100%-non-empty 32-tool APIGen/xLAM self-training benchmark (`src/apigen921.py`)** with **ZERO `{}` calls** and `162/256` strictly novel multi-parameter payloads!

## 3. Data Census & Overlap Audit
- **STE:** All `6,672` eligible groups accounted for by `878` + `919` locks; no fresh untouched STE remainder exists.
- **Local APIGen/xLAM (`results/skills/api/train265_tasks.json` + `train265_y.json`):** `2,764` single-call non-empty rows across `55` clean tools (`37` tools $\ge 40$, `28` $\ge 48$, `20` $\ge 56$), **`0` key/query overlap** with held-out `single265_tasks.json`. Supports the 32-tool × 40-query = `1,280`-request non-empty stream (`src/apigen921.py`).
- **Local ToolACE (`external/cl-data/toolace/data.json`):** `11,300` rows yielding `1,807` clean single-call multi-tool ($\ge 4$ candidates) prompts with unseen per-query tool rosters (`src/toolace935.py`), zero overlap with STE or APIGen.
- **EnterpriseOps-Gym (`external/cl-code/ServiceNow--EnterpriseOps-Gym`):** Infeasible for live local execution on ICE (`89k` average context length vs. `4k` OLMo-2 context; requires Dockerized MCP gym servers and `gym_dbs.zip` not present in local clone). Retained as documented feasibility boundary.
- **GPU Spot Check Plan:** 64 presampled agreement/disagreement dev indices per size saved in [results/program/920/spotcheck_plan.json](../results/program/920/spotcheck_plan.json), ready for GPU execution via `src/spotcheck920.py`.
