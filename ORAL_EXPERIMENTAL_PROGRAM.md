# Oral-Level Experimental Program: Tie-Breaking as a Hidden Training Signal

- **Workspace:** `/storage/ice1/7/0/sbhansali8/auto/research` (`shrenikbhansali/agent_replay`, branch `main`)
- **Starting Manuscript Baseline:** `paper/v2/selection.pdf` (commit `cbb68a4`, built on verified ledger `5d3946e` in `RESULTS_LEDGER.md`)
- **Review Inputs Synthesized:** `reviews/v2/SELECTION_RESEARCH_PLAN.md` (**Plan A**) and `reviews/v2/SPOTLIGHT_RESEARCH_PLAN_C.md` (**Plan C**)
- **Objective:** Move the work from a solid **3.5–4.0 / 5** ACL paper into an unmistakable **4.5–5.0 / 5 (Oral / Best Paper contender)** through a wide, hypothesis-driven, contingency-backed experimental program grounded in PACE ICE hardware, storage, and reproducibility invariants.
- **Core Scientific Attitude:** Assume *not* every first attempt will be positive. Build explicit diagnostic checks, iterative method-design loops, and negative-result interpretation rules into every wave before touching confirmatory holdouts.

---

## 1. Honest Diagnosis: Why `paper/v2` Sits at 3.5–4.0 / 5 — and Cross-Check of Plans A & C

### 1.1 What `paper/v2` Already Nails (Preserve & Reuse, Never Redo Blindly)
`paper/v2` (`cbb68a4`) already integrated almost all of our first-campaign 3-seed hardening:
- Exact paired-assignment causal identification on SQL (`1219/all.json`) and Math (`1220/all.json`), reversing sign in all 8/8 cells (`1,285/1` paired reversals in Math; `370/2` on BIRD OLMo).
- Four modern model families at 3 paired seeds (`o37`, `qwen3`, `gemma412`, `ms24`, `1223/triple.json`) and DB-perturbation verification (`1238/all.json`, `693/703` ties survive).
- Dual 3-seed prospective gap forecasts (`1234/all.json` MAE `1.29 pp`; `1252/all.json` KaggleDBQA + WikiSQL MAE `0.54 pp`, `504/6` reversals).
- Bidirectional cross-domain transfer to BFCL (`600`) & API-Bank (`399`) tool calling from both SQL and Math (`1248/{sql,math}_all.json`, `299/0` reversals).
- Single-presentation pre-check shuffling vs. zero-cost post-selection `REDRAW` on SQL & Math (`1237/{sql,math}_all.json`).
- Real-world preference tie-breaking across UltraFeedback H4 & PRM800K (`1232/all.json`, 24/24 cells & 72/72 seeds positive).
- Three-mode cue-switched single adapter + validity router on SQL (`1249/sql_all.json`, `99.1–99.6%` mode fidelity) and hidden-target recovery (`1241/sql_all.json`).

**Crucial cross-check gap in BOTH external reviews (assets already completed or GPU-done since `5d3946e` that were NOT in `paper/v2`):**
1. **Withdrawal mechanistic dissection + `1/16`-mix cure (`1246`, `1250`, `1251`, `1247` Math — all 3-seed verified; `1247` SQL Seed 1 — 6/6 GPUs done, 5/6 CPU-verified):** Plan A (`T4`) and Plan C (`P6`) flag Qwen's `73.2%` prompt echoing as an unresolved pathology. In reality, we already proved it is a one-way coupled token-0 echo basin (not erased capability; opposite-sign shifted-token double dissociation vs. OLMo), and shifting just **`1/16` (`6.25%`)** loss mass to unaided examples produces **`0/6,957` echoes** on Math (`+70 pp` above linear) AND rescues **`+5.0` to `+9.1 pp`** unaided accuracy on **SQL** (zero echoes, `+0.1` to `+0.5 pp` assisted gain!).
2. **External zero-overlap preference & LLM-as-a-Judge transfer (`Study 1244` — 12/12 Seed-1/2 GPUs done, awaiting post-outage CPU verification):** Evaluates verified `1232` H4/PRM models on **RewardBench (`768`), RewardBench 2 (`768`), and Chatbot Arena 55k (`768` decisive + `256` human ties)** across `same`, **zero-shared-header `new` wording**, and **explicit ID `judge`**. Seed-1 preview already shows `15/16` sign reversals under zero-shared-header `new` wording (`+4.4` to `+60.4 pp`), directly addressing Plan A's header-memorization worry (`T1`), while revealing a sharp interface dissociation on explicit ID judging (`+7.4–+15.5 pp` OLMo H4 vs. attenuated `−2.5–+5.8 pp` Qwen)!
3. **Full unseen multi-turn interactive agents (`1202/unseen_all.json` — 100% `96/96` unseen ALFWorld + WebShop arms verified):** Passes sealed `conjunction: True`, drops Qwen below untrained `base` under `help/cue`, proves causal target-exchange (`+23.5 pp`), and shows even **100% oracle `expert/cue`** suffers `−12.2` to `−38.8 pp` withdrawal collapse rescued to `99.25%` ALFWorld / `42.40%` WebShop by `expert/none`.

### 1.2 The Five Real Oral-Blocking Gaps Where Both Reviews Are Dead Right

Even *after* adding `1244`, `1247`, and `1202`, a skeptical ACL Senior Area Chair or Best Paper committee member still sees **five structural ceilings** keeping `paper/v2` at `3.5–4.0 / 5`:

| # | Oral-Blocking Ceiling | Plan A Critique | Plan C Critique | Why It Blocks an ACL Oral |
|---|---|---|---|---|
| **G1** | **The Degenerate-Copier & Remedy Deficit** | `REDRAW` misses noninferiority on SQL mean accuracy and loses to simple heuristics (`P2`–`P3`) | Students copy 96–99% and lose to base/fallback (`44.4%` fallback vs `39.9%` Qwen EQUAL on BIRD); **fails Practicality Gate P2 & Remedy Bar C8** | Reviewers say: *"You studied broken copiers worse than a 2-line heuristic, and your fix doesn't improve accuracy."* |
| **G2** | **Narrow Scope: Position-Only, S-D-Only, SFT-Only, Small LoRA r8** | Need conditional rule invisible to global balance (`C2`), weak doses (`D1`–`D2`), and non-copying transfer (`T2`–`T3`) | Need ≥4 features + **prompt-only setting `S-P`** (`W2.4`), scale to **32B + Full FT** (`W3`), and **DPO / Iterated Self-Training / SFT→RLVR** (`W4`) | Reviewers say: *"Does this happen beyond display-position in 8B LoRA SFT? What about ordinary RFT/SFT without displayed candidates, or RLVR (GRPO)?"* |
| **G3** | **No Causal Evidence in Real Released Pipelines or Checkpoints** | Need audited real workflow (`OpenMathReasoning/genselect`, `A1`–`A3`) and real operational shift (`P1`–`P2`) | Need multi-pipeline code/dataset audit (`W1`), L3 released checkpoint probes (`W6.1`–`W6.3`), and **real UltraFeedback H4 first-max vs. last-max retraining** (`W6.4`) | Reviewers say: *"You counted 17,372 ties in H4, but never showed a real released pipeline or prompt-only H4 training actually changes downstream behavior."* |
| **G4** | **Empirical Slope $\lambda_m$ Instead of Predictive Mechanism $\delta \to \Delta$ + No Joint Holdout** | Pooling $\lambda$ matches student-specific $\lambda$ on KaggleDBQA/WikiSQL (`0.54 pp`); never held out **both** new solvers and new datasets (`H1`–`H2`) | $\lambda$ is fitted, not derived from student discrimination $\delta$; only 12 comparisons; no training dynamics (`W5.1`–`W5.3`) | Reviewers say: *"Of course students fall back on position when they can't verify — can you measure $\delta$, predict $\Delta$ and $\lambda$ zero-shot, and survive a simultaneous new-solver + new-dataset lockbox?"* |
| **G5** | **Thin High-Stakes Consequences & Verifier-Invisible Thesis** | Need end-to-end workload economics, break-even analysis, and non-copying downstream errors (`T2`, `P3`) | Need **verifier-invisible properties** (SQL latency, code security/defensiveness, math step soundness, `W7.5`), solver-upgrade regressions (`W7.1`), and clean-label curator influence + audit tool (`W7.3`, `W8`) | Reviewers say: *"Tie-breaking is neat, but show me concrete consequential damage when every single training label is 100% verifier-approved."* |

### 1.3 Strategic Synthesis: Reconciling Plan A vs. Plan C Under PACE ICE Reality

Plan A and Plan C have complementary philosophies:
- **Plan A** is a **methodological scalpel**: relentless about causal contracts, exact null tests, marginal-balance-invisible conditional rules (`C2`), non-copying transformed tasks (`T2`), weak natural doses (`D1`), and refusing to overclaim when an audit fails (`A1`–`A3`).
- **Plan C** is a **field-defining Oral vision**: broadens the thesis to **"Whatever the verifier does not check is decided by the tie-breaker,"** adds the **prompt-only (`S-P`) setting** (which puts *all* of RFT/STaR/Best-of-N/UltraFeedback SFT inside scope!), demands **competent students (`P2`)**, **real algorithms (`DPO`, `STaR`, `GRPO` + reward-shaping tie-breakers)**, **scale (`32B` + full FT)**, **mechanistic $\delta \to \Delta$**, **verifier-invisible consequences**, and **a remedy that genuinely beats strong baselines on BOTH mean $A$ and worst-order $F$**.

**Where we diverge from Plan C's raw wishlist (grounded scientific & compute engineering decisions):**
1. **Compute budget realism:** Plan C estimates **26,000–47,000 H100-hours** (including 70B full FT and 32B RL). On PACE ICE (`≤50` queued jobs, single-node H200 141GB / H100 80GB), we design a **spine + targeted ribs** program costing **~1,800–3,600 H200-hours** (~5–10 days of 16–24 parallel H200s once Slurm recovers) that earns **every single claim C1–C8** without redundant grid bloat:
   - **Full-parameter BF16 fine-tuning** at **7B–8B (`o37`, `qwen3`)** natively on 1× H200 141GB (rules out "LoRA artifact" completely!), paired with **LoRA scaling up to 32B (`o332` OLMo 3.1 32B, `ms24` 24B, `q314` 14B, `phi14` 14B)** natively on 1× H200 141GB (all weights **already downloaded on disk!**). *(Multi-GPU 32B full FT is kept as an optional Phase-4 stretch only if multi-GPU H200 nodes schedule cleanly; never block the program on 70B full FT.)*
   - **RLVR (GRPO) & Iterated Self-Training (STaR/ReST-EM)** run cleanly at **7B–8B (`o37`, `qwen3`)** on 1× H200 141GB across 2 domains (SQL + Math/Code), avoiding brittle multi-node RL stacks.
2. **Storage & inode discipline FIRST:** `/storage/ice1` is currently at **963.5 / 1,024 GB (94.1%)** and **949,451 / 1,000,000 inodes (94.9%)**. Before launching massive new waves, Wave 0 includes a strict, zero-risk cleanup of unreferenced pre-Dec-21 `runs/` + SQLite/JSONL bundling so we gain ~150+ GB and ~200k+ inodes of headroom. And we maximize our **15+ already-downloaded models** before downloading any new checkpoint!
3. **Method-first discipline on Remedies & Competence:** We do *not* assume `REDRAW` or standard SFT will pass Competence Gate P2 or Remedy Bar C8. Instead, Wave 4 treats competence and remedies as a **genuine method-innovation sprint** (testing 6 distinct algorithms including our novel **`Prior-SetMLE`**, **`VerAux` / `Verify-Then-Answer + Repair`**, and **`SymKL`**) with iterative refinement on development splits before touching lockbox tests.

---

## 2. Local Asset & Compute Inventory (Zero-Waste Starting Point)

### 2.1 Models Already Downloaded on Disk (`models/` & `env/`)
| Role in Program | Local IDs Already Cached | Ready Without Download? |
|---|---|---|
| **Anchor Students & Solvers** | `o37` (OLMo 3 7B), `qwen3` (Qwen3-8B) | **YES** |
| **Within-Family & Cross-Family Scale Ladder (`1B → 32B`)** | `olmo1` (1B), `o37` (7B), `olmo13` (13B), **`o332` (OLMo 3.1 32B)**; `q257` (7B), `qwen3` (8B), **`q314` (Qwen3-14B)**, `q2514` (14B) | **YES** *(optionally fetch Qwen3-1.7B/4B/32B only if storage allows)* |
| **Non-Proposing Cross-Family Students** | `gemma412` (Gemma 4 12B), `ms24` (Mistral Small 24B), **`phi14` (Phi-4 14B)**, **`gr8` (Granite 3.3 8B)** | **YES** |
| **L3 Natural-Experiment Checkpoint Trajectories** | **`zs` (`mistral-7b-sft-beta`) → `zd` (`zephyr-7b-beta`, trained on H4 UltraFeedback!)**; **`olmo1s/1d/1`**, **`olmo7s/7d/7`**, **`olmo13s/13d/13`** (SFT → DPO → Instruct!) | **YES** |
| **Reserved Joint-Holdout Solver Pair (`H1`)** | **`phi14` (Phi-4 14B) + `gr8` (Granite 3.3 8B)** *(never used in any v1/v2 training or dev selection!)* | **YES** |

### 2.2 Benchmarks Already Cached vs. Selective New Fetches
- **Already cached & pinned locally:** Spider, BIRD, KaggleDBQA, WikiSQL, GSM8K, SVAMP, BFCL v4, API-Bank, UltraFeedback H4, PRM800K, RewardBench, RewardBench 2, Arena Human Preference 55k, HelpSteer2 (`external/HelpSteer2`), ARC-C, CSQA, MMLU-Pro, ALFWorld, WebShop, APPS (`.bench/ax1155`, `.bench/ax1158`).
- **High-value selective fetches (small footprint, <2 GB total):**
  1. **`OpenMathReasoning` (`genselect` split)** — Plan A's #1 real public selection pipeline audit (`A1`–`A3`), plus `nvidia/OpenMath-Nemotron-7B` (optional if audit passes!).
  2. **`TabMWP`** (free-response numerical subset) — Plan A's primary fresh numerical workload & `H1` lockbox!
  3. **`EvalPlus` (HumanEval+ / MBPP+) + date-pinned `LiveCodeBench` + `CodeContests`/`TACO` train slice** — Plan C's executable **Code** domain (critical for `W3.1` competence, `W7.5` security/defensiveness, and `H1` post-cutoff lockbox!).
  4. **`MATH` train + `MATH-500` + `Dr.Spider` + `Spider distilled test suites`** — higher difficulty for P2 competence & stronger verifier realism (`P5`).
  5. **`JudgeBench`** — paired with our already-enrolled `RewardBench 2` and `Arena 55k` for `W4.5` / `W6.2`.

### 2.3 Hard Operational Invariants (Preserved Across All New Waves)
- **`paper/**` untouched** until explicit user approval; all verified experimental results logged continuously in `RESULTS_LEDGER.md`.
- **Qwen policy:** Qwen models are strictly experimental subjects, never assistants for research or writing.
- **Provenance & privacy:** Every run uses `jobs/checkin1.py` + `jobs/torchbig.sh` CPU verifier + `bxproof` digests; zero raw benchmark texts, prompts, or student outputs ever committed to Git.
- **Node exclusion hygiene:** Always exclude known slow/faulty GPU nodes (`atl1-1-03-011-13-0`, `011-28-0`, `010-10-0`, `011-18-0`, `010-25-0`, `014-16-0`, `017-2-0`, `015-23-0`, `011-3-0`, `014-9-0`, `015-9-0`, `014-30-0`, `015-30-0`, `015-2-0`).

---

## 3. Master Claim Ladder & Oral-Award Criteria

To earn an **ACL Oral / Best Paper**, we adopt Plan C's unified thesis — **"Whatever the verifier does not check is decided by the tie-breaker"** — anchored by Plan A's causal strictness:

| Claim | Oral Target Bar | Primary Verification Gate |
|---|---|---|
| **C1: Exact Causation (L0)** | Already achieved in v2 (`1219`, `1220`, `1248`, `1223/1227`); reinforce with 5 seeds on spine & token-level CI invariants (`E0.3`) | Paired token-multiset & gradient identity verified; 5-seed spine |
| **C2: Feature, Representation & Setting Generality** | ≥4 features (`position`, `source`, `length`, `style`/`verifier-invisible`), **invisible-to-global-audit conditional rule (`C2`)**, **non-copying transformed output (`T2`)**, **zero-shared-header (`1244`)**, AND **prompt-only setting `S-P`** (`E3.1`) | Positive Holm-adjusted lower bounds across ≥2 families & ≥3 domains; equivalence check on global balance for `C2` |
| **C3: Practicality, Competence & Scale (L2)** | **Competence Gate P2 met** (trained aggregator beats best single solver, `base`, AND oracle-free fallback by ≥1 pp) in ≥2–3 domains; **scale ladder `1B → 32B`**; **Full FT vs. LoRA spec curve**; **P6 no collapse** (`1/16`-mix) | Gate G2 passed before interpreting L2 headlines; full specification curve reported |
| **C4: Prevalence & L3 Real-World Impact** | Multi-repo code audit (≥10 pipelines) + multi-dataset audit (≥6 datasets including `OpenMathReasoning/genselect`) + **L3 released checkpoints (`Zephyr`, `OLMo 2`)** + **real H4 UltraFeedback first-max vs. last-max prompt-only retraining (`E1.4`)** | Audited prevalence table + committed pre-probe predictions + 3-seed real H4 retraining shifts |
| **C5: Quantitative Mechanism & Zero-Refit Forecast** | **Discrimination law** $\Delta_i \approx \beta(\kappa, n_{\text{tie}})(1 - \delta_i)$ across scales/domains + training dynamics (`H_θ, Δ, δ, A`) + **zero-target-fitting forecast of $\lambda$** across ≥20 held-out cells + **simultaneous joint holdout `H1`** | Forecast beats `zero`, `copy`, `constant`, and tests pooled vs. $\delta$-predicted slope on locked `H1` |
| **C6: Algorithms Beyond SFT** | **DPO** (`E6.1`), **5-round Iterated Self-Training STaR/ReST-EM** (`E6.2`), **SFT → GRPO RLVR (clean vs. reward-shaped)** (`E6.3`), and **Pairwise Judge/RM training** (`E6.4`) | Clear answer on compounding (STaR), erasure vs. re-injection (GRPO clean vs. shaped), with `TOST ±3 pp` for nulls |
| **C7: High-Stakes Consequences** | ≥3 consequences at L2: **(1) Verifier-invisible properties** (SQL runtime, code security/defensiveness, math step soundness), **(2) Solver-upgrade regressions & eval reversals**, **(3) Clean-label curator influence (`1%–25%` ties)** | Statistically significant workload regressions / property shifts under 100% verifier-approved labels |
| **C8: Principled Remedy + Audit Tool** | A remedy meeting **ALL FOUR L2 criteria** in ≥2 domains & ≥2 families: (a) $|\Delta|$ cut ≥50%, (b) worst-order $F \ge +1\text{ pp}$ over best of FIRST/LAST/LOGGED, (c) mean $A$ non-inferior (`−0.5 pp` TOST) and ideally superior, (d) **P2 competence & P6 no-collapse met**; plus validated **`TieAudit`** tool | Head-to-head tournament (`M1`–`M6`) on competent regimes + detection power curves for `TieAudit` |

---

## 4. Wide Experimental Program (Waves 0–9, 36 Coordinated Experiments)

---

### WAVE 0 — Immediate Post-Outage Harvest, Storage Hygiene & Generalized Harness `[MUST]`
*Estimated compute: ~120 H200-h + ~40 H100-h (finishes all already-started studies cleanly before branching).*

- **`E0.1` Harvest & Complete In-Flight Studies (`1244` & `1247` SQL to Full 3 Seeds):**
  - Reconcile `bx490`, let queued CPU verifiers run for `bx482` (`1247/sql_first.json`), `bx486`–`bx488` (`report1244.py first`), and `bx489`.
  - Submit **`1244` Seeds 2–3** (`14` H200 runs, ~1.5h wall-clock) → locks official 3-seed `passed` gates on **RewardBench, RewardBench 2, and Arena 55k** across `same`, zero-shared-header `new`, and explicit ID `judge`.
  - Submit **`1247` SQL Seeds 2–3** (`12` H200 runs, ~1.5h wall-clock) → locks full 3-seed proof that `1/16` unaided-mix rescues non-echoing SQL withdrawal (`+5` to `+9 pp`) with zero assisted loss.
  - Run remaining `24` H100 runs of `1202` `alf/seen` in parallel on the separate H100 pool → seals 144/144 `registered.json` + official `decision.json`.
- **`E0.2` Storage & Inode Recovery (Batch 4 Cleanup):**
  - Audit unreferenced pre-Dec-22 `runs/` and redundant temporary checkpoints (strictly respecting `notes/CLEANUP_LEDGER.md`: never touching referenced/pinned runs, logs, results, models, paper). Target: bring `/storage/ice1` from `94.1%` GB / `94.9%` inodes down below **`78%` GB / `75%` inodes**.
- **`E0.3` Unified v3 Harness, Token-Level Causal Auditor & Variance Calibration (`Plan A R2–R3`, `Plan C W0`):**
  - Build generalized `src/tiebench/` modules supporting: (i) arbitrary $K \in \{2, 4, 8\}$ candidate stores with 3-level tie distinctness (normalized string, canonical `sqlglot`/AST-formatted Python/symbolic math, execution/semantic), (ii) arbitrary feature $\phi$ and dose $(\kappa_{\text{tie}}, \tau)$ generators, (iii) both `S-D` (displayed) and `S-P` (prompt-only) trainers (LoRA r8–256, Full FT, `SetMLE`, `Prior-SetMLE`, `VerAux`, `SymKL`, DPO, GRPO), (iv) automated pre-fit **Causal Contract Certificate** verifying token-multiset equality, zero silent truncation, gradient identity `L(EQUAL) == (L(FIRST)+L(LAST))/2`, and unit-test failure injection (`R3`).
  - **Variance calibration (`W0.6`):** 10 seeds on 2 anchor cells separating initialization seed vs. data-order seed to set exact power-justified seed counts (`5` seeds on spine, `3` seeds on ribs/32B) + unified `stats_v3.py` (10k cluster×seed bootstrap, TOST equivalence, Holm familywise control, mixed-effects logistic check).
  - **Preregistration lock (`W0.3`):** Every confirmatory wave commits `prereg/<ID>.yaml` (hypotheses, endpoints, margins, analysis hash) before running student eval.

---

### WAVE 1 — Prevalence Audit & L3 Real-World Natural Experiments (`C4`) `[MUST]`
*Estimated compute: CPU-heavy + ~150 H200-h. Runs immediately in parallel with Wave 0/2.*

- **`E1.1` Multi-Pipeline Static Code Audit & Literature Coding (`Plan C W1.1, W1.3`):**
  - Audit exact tie-handling lines (commit-pinned!) across ≥10 major open-source post-training/RL/judge stacks: `TRL` (`BestOfN`, `RLOO`, `OnlineDPO`), `OpenRLHF`, `veRL`, `open-instruct` (Tülu/OLMo), `NeMo-Skills` (`genselect`), `HuggingFaceH4` (`ultrafeedback_binarized`), `distilabel`, `Axolotl`, `LLaMA-Factory`, `JudgeLM`, `Prometheus 2`. Classify each: `first-max`, `last-max`, `random`, `shortest`, `highest-logprob`, `model-priority`, and whether ties are logged.
  - Systematically code 100 recent 2024–2026 ACL/NeurIPS/ICML/ICLR papers using rejection sampling, best-of-N, or preference binarization for tie-handling reporting rates.
- **`E1.2` Multi-Dataset Natural Tie Audit (`Plan A A1–A3`, `Plan C W1.2`):**
  - Compute natural tie density $\tau$, distinctness, and $\kappa_{\text{tie}}$ across **position, source model identity, length, and sample index** on **6+ public releases**:
    1. **`OpenMathReasoning` (`genselect`, 565k rows — Plan A's lead candidate!):** Full A1–A3 recoverability audit: inspect 200 stratified rows + 200 blind validation rows, build round-trip parser, measure position/rank/length/consensus residuals among passing summaries, and check whether exact semantics-preserving order permutation is feasible (Gate: ≥90% reconstructable, >95% validation accuracy).
    2. **`UltraFeedback` (61k)** — extend Study `1231` to check **whether list index correlates with source model identity (`GPT-4` vs `Llama` vs `WizardLM`) or length**! *(Huge insight from Plan C W1.2: if list order correlates with model identity or length, then H4's first-max rule IS a hidden model/length priority rule in ordinary SFT/DPO!!)*
    3. **`PRM800K` (Phase 1 & 2)** — already audited in `1231`; add length/step-position correlation.
    4. **`HelpSteer2`** (already in `external/HelpSteer2`!) — score ties across helpfulness/correctness/coherence/verbosity.
    5. **`CodeContests` / `APPS`** (already in `.bench/`!) — natural multi-solution ties differing in runtime, length, and style.
    6. **`Nectar` / `OpenMathInstruct-2`** (small slice) — multi-candidate ranking/solution tie structure.
- **`E1.3` Zero-Training L3 Natural Probes on Released Checkpoints (`Plan C W6.1–W6.3`) — ALREADY ON DISK!:**
  - **Probe A — Zephyr H4 natural pair (`zs` `mistral-7b-sft-beta` → `zd` `zephyr-7b-beta`, BOTH ALREADY ON DISK!):** Commit predictions from `E1.2` (which models/lengths/styles H4's 17,372 first-max ties favored!) *before* evaluating `zs` vs `zd` on matched equal-quality tie probes (`RewardBench 2`, `Arena 55k` tied votes, length-matched style pairs).
  - **Probe B — OLMo 2 Open Trajectory (`olmo1s/1d/1`, `olmo7s/7d/7`, `olmo13s/13d/13`, ALL 9 CHECKPOINTS ALREADY ON DISK!):** Audit OLMo 2's public SFT/DPO/RLVR data recipe (`open-instruct`), commit predictions, and probe how position, length, and style biases shift across **SFT → DPO → RLVR**!
  - **Probe C — Released Selector (`nvidia/OpenMath-Nemotron-7B` if `E1.2` `genselect` audit passes):** Probe permutation sensitivity, ID vs. body tracking, and stale-index hallucination on `MATH-500` candidate lists.
- **`E1.4` Real-Pipeline Prompt-Only (`S-P`) Retraining on H4 UltraFeedback (`Plan C W6.4` — `[MUST]` Oral Showstopper!):**
  - Take the **exact 61,113 aligned UltraFeedback rows** (`1231`), where **17,372 targets (`28.4%`) change** between H4's actual **first-max** rule and **last-max** rule at identical numerical scores — **with ZERO candidate alternatives shown in the prompt** (100% faithful real-world SFT and DPO!).
  - Train `o37` and `qwen3` (3 paired seeds each, SFT and DPO) on `H4-FirstMax` vs. `H4-LastMax` vs. `H4-RandomMax`.
  - Evaluate on **RewardBench 2**, **Arena 55k** (decisive + tied), **IFEval** (instruction following), **MT-Bench / AlpacaEval-style pairwise comparison** (graded both length-controlled and raw), plus **output length, verbosity, source-model style similarity, and calibration**.
  - **Why this is devastating:** Directly kills v2's biggest caveat (*"ordinary SFT on the accepted answer alone lacks this cue"*). Even if a practitioner NEVER shows competing drafts to the student, breaking ties with `argmax` (`first-max`) silently shifts downstream model behavior whenever list order correlates with source model, length, or style!

---

### WAVE 2 — Breaking the "Copying / Template / Position-Only / Strong-Dose" Box (`C2`, `Plan A C2, T1–T3, D1–D4`) `[MUST]`
*Estimated compute: ~350 H200-h.*

- **`E2.1` Non-Copying Transformed-Output Transfer (`Plan A T2` — Kills "It's Just Literal Copying"!):**
  - Build a deterministic, independently double-verified benchmark of **6 distinct operation families** (4 development + **2 completely unseen held-out families** for confirmation: e.g., grouped inventory counts → linear cost; table lookup → percentage tax/discount; time-interval duration → tiered billing; unit conversion → remainder/capacity; held-out: piecewise tariff & weighted mixture).
  - Each prompt gives full verifiable evidence + two reviewers' conflicting intermediate values $(v_1, v_2)$ and asks ONLY for the final transformed integer $f(v)$ — **neither $v_1$ nor $v_2$ is a valid answer; copying verbatim scores 0%!**
  - Evaluate our **ALREADY-FROZEN** SQL (`1219`) and Math (`1220`) `BASE`/`FIRST`/`LAST`/`EQUAL` adapters (0 training GPU-h!) across all 6 matched diagnostic conditions from Plan A Table T2 (raw evidence, forced-premise competence check ≥90%, identical-correct wrapper check, conflicting-order primary test, both-wrong recovery, decisive-evidence-removed reliance).
  - **Score all 4 exclusive classes:** correct $f(v_{\text{gold}})$, wrong-advice $f(v_{\text{foil}})$, verbatim intermediate copy, other/invalid.
  - **Contingency if frozen SQL/Math adapters show near-zero transfer on `T2`:** That is a *major* scientific finding ("literal-reproduction boundary") — AND we immediately run **`E2.1b`**: train `FIRST`/`LAST` on a **paraphrased/summarized multi-step task** (where targets don't match candidate tokens verbatim, or use our `VerAux` models from Wave 4!) to test whether *abstract trust* transfers when training itself isn't verbatim copying!
- **`E2.2` Description-to-Call Function Synthesis (`Plan A T3`) & Wrapper-Cross Matrix (`Plan A T1`):**
  - On BFCL/API-Bank conflicts (`1248`), replace literal function-call proposals with natural-language action descriptions + randomized schema table, requiring the student to synthesize the structured call from scratch (zero literal code copying!).
  - Cross frozen SQL/Math adapters across 5 prompt wrappers (original, paraphrased, delimiter-only, JSON array, neutral dialogue) + independent ID permutation, paired alongside our 3-seed Study `1244` zero-shared-header `new` wording.
- **`E2.3` Marginal-Balance-Invisible Conditional Rule (`Plan A C2` — Highest-Priority Controlled Experiment!):**
  - Two neutral context tokens $X, Y$ (counterbalanced across 2 tokenizer-length-matched vocabularies per seed) × 2 display orders × 2 targets = 8-slot exact parity blocks on Spider ties (plus a fresh SQL/TabMWP replication):
    - History `+`: $X \to \text{FIRST}$, $Y \to \text{LAST}$.
    - History `−`: $X \to \text{LAST}$, $Y \to \text{FIRST}$.
    - Neutral: balanced `EQUAL` in both contexts.
  - **Exact invariant:** Global slot-1 target rate is **strictly `50.0%`**, and ALL pairwise marginals of `(context, order, target)` match identically across arms — **every global position audit reports `0.00 pp` bias!**
  - Measure normalized 4-cell interaction $I = [D(+,X) - D(+,Y) - D(-,X) + D(-,Y)]/4$ across 3–5 paired seeds on `o37` and `qwen3` (plus TOST equivalence within `±2 pp` on global $D$!). Include randomized-mapping null control & marker-removed test.
- **`E2.4` Full Non-Position Feature Sweep in `S-D` & Confounded vs. Dissociated `2×2` (`Plan C W2.1, W2.5`, `Plan A C1, C3`):**
  - Upgrade v2's 1-seed source-label probe (`1217`) to **3–5 paired seeds** on `o37` and `qwen3`, covering:
    1. **Arbitrary source tags** (`Alpha`/`Beta` counterbalanced across 2 vocabularies, zero base-prior confound),
    2. **Real model-name tags** (`OLMo`/`Qwen` vs swapped labels — separating learned tie-breaking from pretraining reputation!),
    3. **Candidate length** (`shortest-correct` vs `longest-correct` on distinct SQL & Math ties),
    4. **SQL/Code style class** (`JOIN` vs subquery/CTE; Python loop vs comprehension).
  - **Feature-conflict `2×2` (`Position × Source` & `Position × Length`):** Train aligned, opposed, and 25/50/75% mixed arms; test on crossed conflicts where cues *disagree* to predict real-pipeline behavior when features are confounded!
- **`E2.5` Dose–Response, Tie Density & Competing Supervision (`Plan A D1–D4`, `Plan C W2.2`):**
  - **Weak-dose sweep (`D1`):** Fixed Spider 4-slot blocks at $\kappa_{\text{tie}} \in \{0, 0.10, 0.20, 0.40, 0.60, 1.00\}$ (specifically powering the weak realistic pair **`p = 0.55 vs 0.45`** = ~70/703 directional ties, plus the actual natural $\kappa_{\text{tie}}$ measured in `E1.2`!).
  - **Mechanism of dose (`D1b`):** At fixed $p=0.55$, compare **3 distinct realizations** with identical aggregate $p$: (i) `10% FIRST + 90% EQUAL`, (ii) `55% FIRST + 45% LAST`, (iii) per-tie soft loss weights `1.10 / 0.90`!
  - **Separating tie density $\tau$ from $\kappa_{\text{tie}}$ (`D2`):** Matched nominal signal $E[Z] = \tau\kappa_{\text{tie}} = 0.10$ across $(\tau, \kappa_{\text{tie}}) \in \{(0.10, 1.0), (0.20, 0.5), (0.50, 0.2), (1.0, 0.1)\}$ at fixed question/update count.
  - **Tie distinctness & competing supervision (`D3`–`D4`):** Stratify ties by canonical edit distance (`case-only` vs `formatting-only` vs `structurally distinct` SQL/Python/Math); test whether appending clean single-winner or unaided updates decays or preserves the learned rule.

---

### WAVE 3 — The Prompt-Only Setting (`S-P`) & Verifier-Invisible Properties (`C2`, `C7`, `Plan C W2.4, W7.5`) `[MUST]`
*Estimated compute: ~350 H200-h. This wave multiplies the paper's scope to ALL of RFT / STaR / Best-of-N post-training.*

- **`E3.1` Matched-Control Prompt-Only RFT / Best-of-N Distillation (`S-P`, `Plan C W2.4`):**
  - **Setup:** Generate $N=8$ passing/failing solutions per training question across **3 domains**: Math (`MATH` + `GSM8K` train), SQL (`Spider` + `BIRD` train), and Code (`APPS`/`TACO` train).
  - **Exact causal control:** Retain the **exact same training questions** with ≥2 distinct passing solutions, **100% verified correct targets**, **identical prompt-only input $x$** (NO candidate alternatives displayed!). Change ONLY which passing sample is kept:
    - **Feature 1 — Length (`Shortest-Correct` vs `Longest-Correct` vs `Random-Correct`):** Evaluate on length-stratified hard test splits (`MATH-500` Levels 4–5, `BIRD` multi-join, `BigCodeBench`/`MBPP+`) where deeper reasoning/longer code correlates with correctness!
    - **Feature 2 — Generator Log-Likelihood (`Max-Prob` vs `Min-Prob` vs `Random`):** Tests whether picking the highest-probability passing sample causes mode collapse / loss of diversity & hard-problem generalization!
    - **Feature 3 — Source-Model Style (`Solver-A-Correct` vs `Solver-B-Correct`):** Even without showing drafts, does breaking ties toward one teacher imprint its biases/blind spots onto the student?
  - **Endpoints:** Stratified accuracy on long-needed vs. short-needed test items, pass@1 vs. pass@8 diversity, output length shift, and **cross-domain transfer** (e.g., shortest-correct Math RFT hurting long-horizon SQL/Code!).
- **`E3.2` Verifier-Invisible Properties (`Plan C W7.5` — Direct Proof of the Paper's Thesis!):**
  - *"Whatever the verifier does not check is decided by the tie-breaker."* Build matched tie pools where **every training target passes the functional verifier 100%**, but tied solutions differ sharply on an unchecked property:
    1. **SQL Query Efficiency / Cost:** Execution latency & SQLite `EXPLAIN QUERY PLAN` scan cost (e.g., correlated subquery / full table scan vs. indexed `JOIN`) — break ties by `Fastest` vs `Slowest` (or naturally via `First-Finishing` solver!). Measure test-time p50/p95 query latency & timeout rate on large BIRD databases!
    2. **Code Defensiveness & Static-Analysis Hygiene (`APPS`/`MBPP+`/`BigCodeBench`):** Score accepted solutions with static checks (`ruff`/`bandit`/edge-case input guards/recursion safety — unchecked by basic functional tests!). Break ties by `Clean/Defensive` vs `Unsafe/Fragile` (or correlate naturally with `Shortest-Correct` — since shortest passing code often omits safety checks!!). Measure test-time static-analysis violation rate & hidden edge-case failure rate (`EvalPlus` extra tests)!
    3. **Math Step-Level Soundness (`MATH` / `GSM8K`):** Among derivations with the **exact same correct final number**, score step-by-step soundness with a process reward model (plus blind 200-item human check). Break ties by `Soundest` vs `Flawed-but-Right-Answer` (or naturally via `Shortest`). Evaluate on **perturbed math (`GSM-Symbolic`/`GSM-Plus`)** where flawed shortcuts break!

---

### WAVE 4 — Breaking the Competence Ceiling (Gate G2 / P2) & Principled Remedy Innovation (`C3`, `C8`) `[MUST]`
*Estimated compute: ~600 H200-h. This is our core **methods brainstorming & engineering breakthrough** wave.*

#### 4.1 Why v2 Failed Competence Gate P2 — and Our Concrete Multi-Lever Plan (`E4.1`)
In v2, students trained on small `k=2` Spider sets copied `96–99%` and scored `39.9%` on BIRD vs. `44.4%` for a simple validity fallback and `46.5%` for unadapted Qwen `base`. To make a **genuinely useful, competent aggregator** that beats ALL THREE baselines (best single solver, unadapted `base`, AND best oracle-free heuristic fallback) by **≥ +1–3 pp** across **3 domains** (**SQL**, **Code**, **Math/TabMWP**), we systematically test **5 concrete levers on development splits** (Gate G2):
1. **Diverse $K=4$ candidate pools** (4 distinct solvers already on disk: `o37`, `qwen3`, `gemma412`, `phi14` — creating massive oracle headroom `+12` to `+20 pp` above the single best solver, where majority vote fails on open-ended SQL/Code!).
2. **Harder, larger training sets (`10k–20k` examples):** SQL (`Spider + BIRD train`), Code (`APPS/TACO` train, verified on public tests), Math (`MATH + GSM8K + TabMWP train`, `10k+` rows).
3. **Include `neither-correct` / `all-wrong` repair examples** (using reference gold targets ~20–30% of batch, plus `1/16` unaided mix) so the student learns to **verify and repair**, NOT blindly copy!
4. **Structured `Verify-Then-Answer` / `VerAux` supervision** (using the collector's already-computed pass/fail labels!).
5. **Larger/stronger student check** (`q314` 14B / `o332` 32B or Qwen3 thinking mode) if 8B struggles to beat fallback in any domain.

**Iterative G2 protocol:** Start with a fast 1-seed pilot in SQL (`BIRD`), Code (`MBPP+/LiveCodeBench-dev`), and Math (`TabMWP-dev`/`MATH`). Only freeze a domain's L2 recipe once `Order-Avg Acc (A) >= max(best_solver, base_reader, heuristic_fallback) + 1.0 pp` (CI > 0) AND `P6` holds (unaided drop ≤ 2 pp, echoes < 1%). Document every failed lever transparently!

#### 4.2 The 6-Method Remedy Tournament at Practicality Tier L2 (`E4.2` — Achieving C8!)
Once Gate G2 passes in ≥2–3 domains, run a **preregistered, compute-and-cost-accounted head-to-head tournament** comparing `FIRST` / `LAST` / `LOGGED` against **6 principled remedies** + test-time order ensembling (`2×` inference cost baseline):

| ID | Method | Core Algorithmic Idea | Extra Verifier Cost? | Extra Inference Cost? | Expected Strength & Watch-Out |
|---|---|---|---|---|---|
| **M1** | **`REDRAW`** (v2 baseline) | Select verified target first, then independently redraw display permutation | **Zero** | **Zero** | Cuts $|\Delta|$ cheaply, but adds no discrimination signal; may stay neutral on mean $A$ |
| **M2** | **`REDRAW-Mix` (`REDRAW + 1/16 Unaided`)** | Combines `1237` post-selection redraw + `1247` `1/16` unaided loss mass | **Zero** | **Zero** | Eliminates both position bias AND unaided collapse (passes P6 on Math & SQL!) |
| **M3a** | **`SetMLE` (Length-Norm $\gamma \in \{0,1\}$)** | Maximize $-\log \sum_{y \in V(x)} \exp(\frac{1}{|y|^\gamma}\log p_\theta(y\mid x, C))$ over all distinct passing candidates $V(x)$ | Full-list check | **Zero** | Convention-free ($\kappa_{\text{tie}}\equiv 0$), student-compatible; **watch-out:** may amplify base order prior $D_{\text{base}}$ or length prior ($\gamma=0$)! |
| **M3b** | **`Prior-SetMLE` / `Sym-SetMLE` *(Novel!)*** | Same set-valued marginal likelihood, **but** stop-gradient posterior weights $w_y$ computed from **display-free** $p_\theta(y\mid x_{\text{bare}})$ or **order-averaged** $\frac{1}{2}[p_\theta(y|x,\pi) + p_\theta(y|x,\pi')]$! | Full-list check | **Zero** | **Kills base-prior self-reinforcement mathematically** while preserving student compatibility! Can be combined with `1/16` unaided mix (`Prior-SetMLE-Mix`)! |
| **M4** | **`VerAux` / `Verify-Then-Answer + Repair` *(Novel Competence Remedy!)*** | Exploits **already-computed verifier pass/fail labels**: (a) auxiliary per-candidate binary verification loss + `REDRAW`/`Prior-SetMLE`, OR (b) concise `[c1: PASS/FAIL, ...] → final answer/repair` CoT target! | Same checks already paid | Zero (`M4a`) / small CoT (`M4b`) | **Directly increases discrimination $\delta$**, handles `all-wrong` repair automatically, highest chance of **strictly beating `LOGGED`, `base`, AND heuristic fallback on BOTH mean $A$ AND worst-order $F$!** |
| **M5** | **`SymKL` (Order-Equivariant Regularizer)** | $\mathcal{L}_{\text{task}} + \lambda_{\text{sym}} D_{\text{JS}}(p_\theta(\cdot\mid x, \pi(C)) \,\|\, p_\theta(\cdot\mid x, \pi'(C)))$ | **Zero** (works even on preferences/judges!) | **Zero** | Directly enforces permutation invariance on output logits; ideal for **LLM-as-a-Judge & preference models** where `SetMLE` doesn't apply! |
| **M6** | **Swap Augmentation (JudgeLM baseline)** | Duplicate training examples in swapped orders (matched-steps AND matched-FLOPs variants) | **Zero** | **Zero** | Strong literature baseline (`JudgeLM`); must beat or match at lower training cost! |

**Preregistered C8 Oral Victory Gate (evaluated across ≥2 domains × ≥2 model families at L2):**
1. $|\Delta_{\text{pos}}|$ reduced by **$\ge 50\%$** (target $\ge 80\%$) vs. `LOGGED`/`FIRST`.
2. Worst-order accuracy $F$ improves by **$\ge +1.0\text{ pp}$** (`95% CI > 0`) over the better of `FIRST`/`LAST`/`LOGGED`.
3. Order-averaged accuracy $A$ passes non-inferiority (`lower bound > −0.5 pp`, targeting strictly positive gain over `LOGGED`!).
4. Beats best single solver, `base`, AND oracle-free fallback (**P2**) with unaided drop ≤ 2 pp and echoes < 1% (**P6**).
5. Full workload economics reported (verifier calls/req, training GPU-h, p50/p95 latency, break-even shift fraction $w^*$).

#### 4.3 Open-Source Statistical Audit Tool (`E4.3` — `TieAudit` + Clean-Label Curator Influence)
- Build standalone `src/tie_audit.py` taking any collection log `(request_id, candidates, grades, selected_idx, metadata)` and outputting:
  - Feature-wise $\hat{\kappa}_{\text{tie}}(\phi)$ (position, source, length, logprob, style) and marginal $\hat{\alpha}(\phi)$ with exact finite-sample null baselines and cluster-stratified permutation $p$-values.
  - **2-way interaction scanner** detecting hidden conditional rules (`Context × Position` as in `E2.3` even when marginal $\hat{\kappa}=0$!).
  - Predicted downstream $\hat{\Delta}_\phi$ and worst-case $\hat{H}$ warning before training starts.
- Validate via **Clean-Label Curator Influence (`Plan C W7.3`)**: inject subtle tie-bias $\rho \in \{1\%, 2\%, 5\%, 10\%, 25\%\}$ favoring source X (100% of labels stay verified correct!), and plot **induced test bias $\Delta$ vs. `TieAudit` detection power** across dataset sizes (`1k, 5k, 20k`), plus verify that `REDRAW` / `Prior-SetMLE` neutralize the curator manipulation! *(Framed strictly as data-integrity auditing with an explicit Ethics Note.)*

---

### WAVE 5 — Scaling Ladder (1B → 32B), Full Fine-Tuning, Specification Curve & Reasoning Boundary (`C3`, `Plan C W3`) `[MUST]`
*Estimated compute: ~600 H200-h (all models ALREADY ON DISK!).*

- **`E5.1` Multi-Family Scaling Ladder (`1B → 32B`):**
  - **OLMo family (exact shared ecosystem, already on disk):** `olmo1` (1B) → `o37` (7B) → `olmo13` (13B) → **`o332` (OLMo 3.1 32B)** on SQL (Spider/BIRD) and Math/Code (`L0` + `L1/L2` `LOGGED` vs `REDRAW` vs best Wave-4 remedy; 3 seeds at 13B–32B, 5 at 7B).
  - **Qwen family (already on disk):** `qwen3` (8B) → **`q314` (Qwen3-14B)** *(+ optionally fetch `Qwen3-1.7B/4B/32B` if Wave 0 storage cleanup gives ample headroom)*.
  - **Non-proposing cross-family verification (already on disk):** `gemma412` (12B), `phi14` (14B), `ms24` (24B), `gr8` (8B) on the winning L2 spine contrast (guarantees zero self-recognition/style-matching confounds!).
  - **Competing preregistered hypotheses (`G4`):** Does $\Delta$ *shrink* with scale as discrimination $\delta$ grows (`H5.1a`), or *persist* at 32B (`H5.1b`)? Either outcome is decisive when paired with Wave 7's $\delta \to \Delta$ curve!
- **`E5.2` Full Fine-Tuning vs. LoRA Specification Curve (`Plan C W3.3`):**
  - On `o37` (7B) and `qwen3` (8B) on 1× H200 141GB:
    - **Adapter vs. Full FT:** LoRA `r ∈ {8, 32, 128}` vs. **Full-Parameter BF16 Fine-Tuning** (matched effective LR schedule, data, and updates!).
    - **Data / Epoch / LR grid:** Dataset size `{1k, 5k, 15k}`, epochs `{1, 2, 3}`, peak LR `{3e-5, 1e-4, 3e-4}` (for LoRA) and `{5e-6, 1e-5, 3e-5}` (for Full FT).
  - Summarize all specifications in one **Specification-Curve Figure** — permanently eliminating *"artifact of LoRA r=8 / LR / small data"*.
- **`E5.3` Reasoning & Execution Boundary Conditions (`Plan C W3.6`):**
  - **(a) Chain-of-Thought / Thinking Mode:** Evaluate Qwen3-8B & Qwen3-14B with **Thinking Mode ON vs. OFF** (and `VerAux` CoT vs. direct output). Test whether CoT reduces $\Delta$ strictly in proportion to its increase in $\delta$!
  - **(b) Execution-Access Student:** Give the student a 1-step sandbox execution printout of both candidate SQL queries / Python snippets on sample inputs. Preregistered `TOST ±3 pp` equivalence test: when the student can directly observe verification, $\Delta_{\text{pos}} \to 0$!

---

### WAVE 6 — Algorithms Beyond SFT: DPO, Iterated Self-Training & RLVR/GRPO (`C6`, `Plan C W4`) `[MUST]`
*Estimated compute: ~600 H200-h.*

- **`E6.1` Direct Preference Optimization (DPO):**
  - Construct `(chosen = tie-broken passing, rejected = failing)` pairs on SQL and Math under `FIRST` vs `LAST` vs `REDRAW` in **both `S-D`** (candidates visible) and **`S-P`** (prompt-only, length/style tie-breaker, plus real H4 UltraFeedback from `E1.4`).
  - Test whether pairwise contrastive loss (`DPO`, $\beta \in \{0.1, 0.3\}$) absorbs tie-breaking as strongly as SFT!
- **`E6.2` 5-Round Iterated Self-Training (`STaR / ReST-EM`, `[MUST]`):**
  - Start from `o37` and `qwen3` on SQL (Spider/BIRD) and Math (`MATH`/GSM8K). In each round $r = 1, \dots, 5$: sample $K=4$ candidates from the round-$(r-1)$ model, verify, keep one passing target under:
    - Arm 1: `LOGGED` (shuffle-then-verify, keep first passing),
    - Arm 2: `REDRAW` (select then redraw display),
    - Arm 3: `Prior-SetMLE` / best Wave-4 remedy,
    - Arm 4 (`S-P`): prompt-only `Shortest-Correct` vs `Random-Correct`.
  - **Measure per round $r=1\dots 5$:** $\Delta^{(r)}$, candidate diversity (distinct passing solutions per problem), accuracy $A^{(r)}$, worst-order $F^{(r)}$, and output length!
  - **Competing hypotheses:** Does tie-breaking **compound across self-training rounds** (positive feedback loop destroying diversity!) or **saturate**? And does `REDRAW` / `Prior-SetMLE` prevent compounding?
- **`E6.3` SFT → RLVR (GRPO) & Reward-Shaping Tie-Breakers (`[MUST]` — Instant ACL Oral Showstopper!):**
  - Implement clean, deterministic, `bxproof`-verified Group-Relative Policy Optimization (GRPO, group size $G=8$, KL $\beta \in \{0.0, 0.01\}$, exact verifier reward $r \in \{0, 1\}$) at 7B–8B (`o37`, `qwen3`) on SQL and Math.
  - **Part A — Does pure correctness RLVR erase SFT tie-breaking?** Initialize GRPO from `BASE`, `FIRST-SFT`, `LAST-SFT`, and `EQUAL-SFT`. Track $\Delta_{\text{pos}}$ and $H_\theta$ every 25 RL steps; test erasure via `TOST ±3 pp`!
  - **Part B — Reward-Shaping Tie-Breakers INSIDE RLVR:** Now add realistic auxiliary shaping terms to the correctness reward — **which break ties among correct rollouts inside every GRPO group!**
    1. *Format/copy bonus* ($+0.05$ for exact match to slot 1 / clean format),
    2. *Length penalty* ($-0.01 \cdot \text{len}$ among correct rollouts — standard in R1/o1-style RLVR!),
    3. *Speed/efficiency bonus* (in SQL/Code).
  - **Why `E6.3` is a guaranteed win-win:**
    - If pure GRPO **fails** to erase `FIRST-SFT`/`LAST-SFT` → headline: *"RLVR does not reliably erase SFT tie-breaking shortcuts."*
    - If pure GRPO **erases** SFT bias → Part B immediately tests whether standard reward shaping **re-injects tie-breaking inside RL itself** (e.g., length-penalized GRPO degrading hard long-reasoning strata!), turning RLVR into *both* a clean remedy (when unshaped) AND a newly discovered vulnerability (when shaped)!
- **`E6.4` Pairwise Judge / Reward Model Training (`Plan C W4.5`):**
  - Train explicit pairwise judges (`o37`, `qwen3`) on UltraFeedback + HelpSteer2 where score ties are broken by `first-max` vs `last-max` vs `REDRAW` vs `SwapAug` vs `SymKL` (`M5`), evaluated on **RewardBench 2**, **JudgeBench**, and **Arena 55k** (decisive + tied consistency)! Connects directly with Study `1244`!

---

### WAVE 7 — Unified Mechanism ($\delta \to \Delta$), Training Dynamics & Zero-Refit Forecasting (`C5`) `[MUST]`
*Estimated compute: ~200 H200-h (mostly reuses Waves 2–6 checkpoints!).*

- **`E7.1` Universal Discrimination Law $\Delta_i \approx \beta(\kappa_{\text{tie}}, n_{\text{tie}}) \cdot (1 - \delta_i)$ (`Plan C W5.1`):**
  - For every conflict $i$, student $m$, scale (1B→32B), domain (SQL, Math, Code, Tools), and checkpoint, measure **intrinsic discrimination $\delta_i$** via display-averaged forced-choice log-probability accuracy (zero generation confound!) and via base judge probe.
  - Fit a hierarchical logistic regression predicting conflict susceptibility $\Delta_i$ from $(1 - \delta_i)$, $\kappa_{\text{tie}}$, $n_{\text{tie}}$, and tie edit distance — testing whether **one unified mechanism** explains variation across scales, domains, difficulty strata, and thinking-mode!
- **`E7.2` Shortcut-First Training Dynamics (`Plan C W5.3`):**
  - Evaluate checkpoints at `0%, 5%, 10%, 20%, 35%, 50%, 75%, 100%` of updates on SQL and Math: track loss interaction $H_\theta$, conflict $\Delta_{\text{pos}}$, discrimination $\delta$, full-benchmark $A$, and unaided accuracy $U$.
  - **Key scientific question:** Does the tie-breaking shortcut ($H_\theta, \Delta$) jump *rapidly in the first 10–20% of training* before genuine discrimination $\delta$ or accuracy $A$ matures? (And can early-stage `VerAux` / `Prior-SetMLE` prevent the shortcut from locking in?)
- **`E7.3` Zero-Target-Fitting Forecast of $\lambda$ Across $\ge 20$ Held-Out Cells (`Plan C W5.2`, `Plan A H2`):**
  - Assemble $\ge 20$ held-out `(dataset × solver-pair × student)` cells across SQL, Math, Code, and Tools stratified across solver accuracy gaps **`{0, 5, 10, 20, 30+ pp}`**.
  - Predict $\hat{\lambda}_{m,d} = f(\bar{\delta}_{m,d}, \kappa_{\text{tie}}, n_{\text{tie}})$ using **leave-one-domain-out** AND **leave-one-solver-pair-out** cross-validation (NEVER fitting $\lambda$ on the target domain!).
  - Benchmark strictly against **all 5 competitors required by Plan A H2**: `zero`, `copy`, `constant old H`, **`pooled slope`**, and `student-specific SQL slope`, with calibration uncertainty propagated into prediction intervals and explicit error decomposition (slope shift vs. winner asymmetry vs. nonconflict residual)!
- **`E7.4` *(Stretch)* Causal Representation Mediation (`Plan C W5.5`):**
  - Compute the layer-wise mean activation difference vector $v_\ell = \mathbb{E}[h_\ell^{\text{FIRST}} - h_\ell^{\text{LAST}}]$ on held-out ties; test **causal activation steering** (adding $\pm \alpha v_\ell$ to `EQUAL` or `BASE` at inference) to verify whether a low-dimensional linear direction causally flips slot-1 vs. slot-2 choice on unseen conflicts without hurting output validity! *(Only run after Waves 1–7 core results are locked.)*

---

### WAVE 8 — Operational Deployment Consequences & Multi-Candidate Scaling (`C7`, `Plan A P1–P3, X1`, `Plan C W7`) `[HIGH]`
*Estimated compute: ~250 H200-h.*

- **`E8.1` Realistic Deployment Shifts & Solver-Upgrade Regressions (`Plan A P2`, `Plan C W7.1–W7.2`):**
  - Train competent L2 aggregators on pool `{A, B}` (`o37`, `qwen3`). Deploy WITHOUT retraining under:
    1. **Ordinary fixed order** vs. **Swapped / Latency-arrival / Cheaper-first order**,
    2. **Solver Upgrade `{A, B} → {A, B↑}`** (replacing `qwen3` 8B with `q314` 14B or `o332` 32B!) and **Solver Swap `{A, B} → {C, B}`** (`phi14`!).
  - Show that under `LOGGED`/`FIRST`, **upgrading one solver can cause net performance regression** unless the upgraded solver sits in the trained slot — whereas `REDRAW` / Wave-4 winning remedy captures the full upgrade gain!
  - Compute **Evaluation Ranking Reversal Rate** across all `(policy × benchmark)` pairs and derive break-even shift fraction $w^*$ curves `(1-w)g_0 + w g_1`.
- **`E8.2` Multi-Candidate Scaling $K \in \{2, 4, 8\}$ & Wasted Inference Compute (`Plan A X1`, `Plan C W2.3`):**
  - Nested pools $K \in \{2, 4, 8\}$ on Math (`MATH`/`TabMWP`) and Code (`APPS`/`MBPP+`). Verify the exact closed-form first-passing rank bias $E[R \mid K, m] = (K+1)/(m+1)$ empirically!
  - Cross train-$K \times$ eval-$K$; test whether `LOGGED` wastes extra inference compute as $K$ grows from $2 \to 4 \to 8$ compared to `REDRAW` / `Prior-SetMLE` (paired difference in gain from increasing $K$ on identical candidate prefixes!).
- **`E8.3` Interactive Agent Upgrade (`Plan C W10`, `Plan A X3`):**
  - Finish 144/144 Study `1202` `registered.json` + official `decision.json` (`E0.1`), AND run a clean **end-to-end multi-turn proposer+aggregator test** on **BFCL multi-turn** (or `τ²-bench` if environment installs cleanly offline) where tie-breaking affects multi-step state trajectories, plus a well-powered `TOST ±2 pp` test on ALFWorld/WebShop source labels (≥500 informative states) so the source-label null becomes statistically decisive rather than underpowered!

---

### WAVE 9 — Sealed Simultaneous Joint Holdout Lockbox (`H1`) & Full Robustness Battery (`Plan A H1`, `Plan C W9`) `[MUST]`
*Estimated compute: ~250 H200-h. **Touched ONCE only after ALL development decisions in Waves 0–8 are frozen and committed!***

- **`E9.1` Sealed Simultaneous Joint Holdout (`H1` — New Solvers × New Datasets × New Operation Families):**
  - **Three strictly untouched lockbox evaluations (zero prior tuning, preregistered SHA-256 manifest committed BEFORE solver generation/grading):**
    1. **Numerical Tabular (`TabMWP` reserved test split)** with brand-new untouched solver pair **`Phi-4 14B` + `Granite 3.3 8B`** (both already on disk, NEVER touched in dev!), testing BOTH frozen out-of-domain transfer AND in-domain L2 `LOGGED` vs. winning Wave-4 remedy + locked $\hat{H}$ forecasts!
    2. **Executable Code (`LiveCodeBench` post-cutoff slice)** with **`Phi-4 14B` + `Qwen3-14B`** (or `Gemma 4 12B`), verifying L2 competence, winning remedy, and verifier-invisible hygiene on strictly post-cutoff problems!
    3. **Held-out Transformed-Output Families (`E2.1` unseen operation graphs)** + **`Dr.Spider` / `Spider 2.0-lite`** SQL lockbox!
- **`E9.2` Full Robustness Battery (`Plan C W9`):**
  - **Sampled decoding:** $T \in \{0.3, 0.7\}$ with $n=8$ rollouts alongside greedy (confirming effects hold on expected success probability, not just greedy argmax!).
  - **Prompt/format diversity:** 5 unseen paraphrased templates, XML/JSON/Markdown delimiters, A/B vs 1/2 vs Greek labels.
  - **Canonicalization control:** Format all SQL candidates via `sqlglot` and all Python candidates via `black`/AST canonicalization before displaying — ruling out superficial formatting/style cues!
  - **Contamination & clustering audit:** Min-K% / n-gram overlap stratification, leave-one-cluster-out & leave-one-seed-out influence diagnostics, Holm familywise 0.05 adjustment across the primary confirmatory family.

---

## 5. Contingency Playbook: Assuming Not Everything Will Be Positive

Because genuine scientific discovery rarely follows a straight line, **every high-risk experiment has an explicit diagnostic → method pivot → negative-result framing tree**:

| Experiment / Risk | What Failure Looks Like | Root-Cause Diagnostic (Run Before Pivoting!) | Method Pivot / Escalation (Attempt 2 & 3) | If Genuine Negative Result: How It Still Strengthens an Oral Paper |
|---|---|---|---|---|
| **Competence Gate P2 (`E4.1`)** | Trained aggregator beats `FIRST`/`LAST` on conflicts, **but still loses** to `base` or heuristic fallback on whole benchmark | Decompose error by stratum: (a) `neither-correct` copying loss? (b) `both-correct` unforced errors? (c) `conflict` low $\delta$? | **Pivot 1:** Add `25%` `neither-correct` repair examples + `1/16` unaided mix. **Pivot 2:** Move to `k=4` diverse solvers (`o37, qwen3, gemma412, phi14`) where 2-line fallback can't distinguish 4 executable drafts! **Pivot 3:** Use **`VerAux` (`M4b` Verify-Then-Answer)** or `q314` 14B! | If even `M4b` at 14B/32B fails P2 in one domain (e.g. easy GSM8K where `base` is 95%), publish that exact boundary ("aggregation helps only when solver ensemble headroom exceeds reader error") while carrying L2 headlines in SQL (`BIRD`) and Code (`APPS`/`LiveCodeBench`)! |
| **Remedy Mean Accuracy (`E4.2`)** | `REDRAW` cuts $|\Delta|$ cleanly, **but no simple remedy beats `LOGGED` on mean accuracy $A$** | Check whether `REDRAW` lowers $A$ on conflicts because it loses a helpful solver-order prior, or because copying still hurts `neither-correct` | **Pivot 1:** **`Prior-SetMLE` (`M3b`)** (student-compatible target weighting without position bias!). **Pivot 2:** **`VerAux` (`M4a/M4b`)** (uses free pass/fail labels to *increase* $\delta$, lifting $A$ AND $F$ simultaneously!). **Pivot 3:** Combine **`VerAux + REDRAW + 1/16 Mix`**! | If ONLY `VerAux` lifts mean $A$ while label-free `REDRAW`/`Prior-SetMLE` lift only $F$ & robustness: **awesome mechanistic insight** — removing a shortcut gives robustness ($F$), whereas lifting mean $A$ requires replacing the shortcut with verification supervision ($\delta$)! |
| **Transformed Output `T2` (`E2.1`)** | Frozen SQL/Math adapters show `Δ ≈ 0` on `T2` while passing the forced-premise ≥90% check | Verify students didn't copy intermediate numbers verbatim and check whether `T2` works when trained on *multi-step* `VerAux` rather than verbatim-copy SQL | **Pivot 1:** Test `1248` Math adapters (which already solve arithmetic steps) on `T2` + test `T3` (description-to-call synthesis). **Pivot 2:** Train `FIRST`/`LAST` on a non-verbatim training task (summarized drafts) and test transfer to `T2`! | **High-value mechanistic boundary condition:** Proves verbatim-target SFT teaches a *copy-routing* policy rather than an abstract epistemic belief, explaining our Study `1244` attenuation on explicit ID judging! |
| **Scale Ladder (`E5.1`)** | At `o332` (32B) or Qwen3 Thinking Mode, $\Delta_{\text{pos}}$ shrinks sharply toward 0 | Check whether $\delta_{32\text{B}} \to 1.0$ on Spider/GSM8K (ceiling effect!), vs. whether $\Delta$ **re-emerges on harder conflicts** (`BIRD`, `LiveCodeBench`, `MATH` L4–5, `Arena Ties` where even 32B has low $\delta$!) | **Pivot 1:** Evaluate 32B on **hard low-$\delta$ strata** (`BIRD`, `LiveCodeBench`, `Arena Ties`, `Verifier-Invisible E3.2`)! | **Directly validates our Wave-7 law $\Delta \propto (1-\delta)$!** Scale/CoT closes easy verifiable conflicts, **yet leaves low-$\delta$ and verifier-invisible ties completely exposed** — a *deeper*, more nuanced Oral theorem than "big models are dumb"! |
| **RLVR / GRPO (`E6.3`)** | Pure correctness GRPO completely erases `FIRST-SFT` / `LAST-SFT` (`TOST ±3 pp` passes!) | Confirm reward was strictly 0/1 correctness with zero tie-breaking among passing rollouts; measure exact steps to erasure | **Pivot 1 (Already Built In!):** Run **`E6.3b` Shaped GRPO** (length penalty / format bonus / copy bonus among correct rollouts) — testing whether realistic RLVR reward shaping **re-implants tie-breaking inside RL itself**! | **Two-part Oral headline:** (1) Pure 0/1 RLVR is an effective *remedy* that erases SFT tie-breaking, (2) *but* realistic reward-shaped RLVR re-creates tie-breaking on the shaped feature (e.g., degrading long-reasoning problems)! |
| **Prompt-Only `S-P` (`E3.1` & `E1.4`)** | Real H4 `first-max` vs `last-max` SFT shows small (<1 pp) difference on aggregate benchmarks | Check whether `first-max` vs `last-max` in H4 actually differed systematically in length/model/style (`E1.2`), or whether differences cancel in aggregate | **Pivot 1:** Evaluate on **feature-aligned strata** (long-reasoning vs concise, model-style probes, length-controlled vs raw AlpacaEval/RewardBench 2, DPO in addition to SFT). **Pivot 2:** Run controlled matched `S-P` (`Shortest` vs `Longest`, `Fastest` vs `Slowest` SQL, `Defensive` vs `Unsafe` Code in `E3.1`/`E3.2`)! | If H4 SFT cancels while controlled `S-P` (`Shortest`/`Defensive`/`Fast SQL`) shifts strongly: clean dissociation proving *when* `S-P` tie-breaking matters (only when list order correlates with a systematic property $\phi$, exactly as predicted by `E1.2`!). |
| **`OpenMathReasoning/genselect` Audit (`E1.2`)** | Audit fails `A1` gate (e.g. `genselect` is already uniformly shuffled, or rationale text cannot be remapped cleanly) | Log exact failure rate, position residuals, and null bounds cleanly per Plan A `A1`–`A3` | **Pivot 1:** Pivot operational pipeline `P1` cleanly to our **verified real H4 UltraFeedback (`E1.4`) + HelpSteer2/CodeContests + explicit TabMWP/BIRD early-stopping workflow** (Plan A's exact documented fallback!). | Publishing an honest negative audit ("we audited 565k `genselect` rows and found X") earns *huge* credibility with ACL reviewers while real H4 + CodeContests + HelpSteer2 carry `C4`! |
| **Zero-Refit Forecast (`E7.3`)** | $\delta$-predicted $\hat{\lambda}$ loses to a simple pooled slope on `H1` | Run exact residual decomposition (`v2` App. G: slope shift vs. winner asymmetry $\mu_+ - \mu_-$ vs. nonconflict $R$) | **Pivot 1:** Test a 2-feature hierarchical shrinkage model $(\bar{\delta}, D_{\text{base}})$ using leave-one-domain-out CV; drop over-parameterized claims if pooled wins! | Honest calibration paper contribution: shows exactly *how much* structure (`gap × pooled slope` vs `gap × δ`) is needed to forecast deployment harm prospectively! |

---

## 6. Phased Execution Schedule & Compute Budget (ICE-Realistic)

Total estimated compute across the complete Oral program: **~2,400–3,200 H200-hours** + **~150 H100-hours** (~6–9 wall-clock days running 16–24 GPUs in parallel on PACE ICE, strictly inside the 50-job / 1,920 GPU-min-per-batch caps).

| Phase | Trigger & Duration | Waves & Experiments Executed | Key Decision Gates & Deliverables |
|---|---|---|---|
| **Phase 0: Immediate Post-Outage Harvest & Foundation** | Immediately when `sched-ice-slurmctl` recovers (~6–8 hr wall-clock) | `E0.1` (`1247` SQL 3-seed, `1244` 3-seed, `1202` `alf/seen` H100s), `E0.2` (storage cleanup to <78%), `E0.3` (v3 harness + 10-seed variance calibration), **`E1.1`–`E1.3`** (CPU code/dataset audits + zero-training `Zephyr`/`OLMo 2` L3 probes!) | **Deliverables:** Full 3-seed `1244` & `1247` SQL + 144/144 `1202` `decision.json` ledgered; `E1.2` prevalence table locks natural $\kappa_{\text{tie}}$ & `genselect` go/no-go (**Gate G3**)! |
| **Phase 1: Core Oral Breakthroughs (Competence, Remedies, Non-Copying, Conditional, S-P)** | Days 1–3 (~850 H200-h) | `E2.1`–`E2.5` (`T2` transformed output, `T3` calls, **`C2` invisible conditional rule**, non-position features, `D1`–`D4` weak dose), **`E3.1`–`E3.2`** (`S-P` RFT + verifier-invisible SQL latency / code security / math soundness), **`E4.1` Competence Search** | **Gate G2 PASSED:** Competent L2 recipe locked in SQL, Code, and Math! Clear answer on non-copying transfer (`T2`), invisible `C2`, weak doses, and `S-P` / verifier-invisible properties! |
| **Phase 2: Remedy Victory, Scale (32B + Full FT), & Algorithms (DPO, STaR, GRPO)** | Days 3–6 (~1,350 H200-h) | **`E4.2` 6-Method Remedy Tournament** (`REDRAW`, `REDRAW-Mix`, `SetMLE`, `Prior-SetMLE`, `VerAux`, `SymKL`, `SwapAug`) + `E4.3` `TieAudit` & curator influence; **`E5.1`–`E5.3`** (1B→32B ladder, Full FT vs LoRA spec curve, Thinking-mode & Execution boundary); **`E6.1`–`E6.4`** (DPO, 5-round STaR, **GRPO clean vs. shaped**, Pairwise Judges); **`E1.4`** (real H4 UltraFeedback `S-P` retraining!) | **Gates G4 & G5 PASSED:** Winning C8 remedy established at L2; 32B & Full FT scaling curve complete; DPO / STaR / GRPO clean-vs-shaped verdict complete; L3 real H4 retraining complete! |
| **Phase 3: Unified Mechanism, Consequences, Lockbox & Final Robustness** | Days 6–8 (~600 H200-h) | **`E7.1`–`E7.3`** ($\delta \to \Delta$ law, training dynamics, 20+-cell zero-refit forecast, optional `E7.4` steering); **`E8.1`–`E8.3`** (solver-upgrade regressions, $K=2,4,8$ scaling, multi-turn agent consequence); **`E9.1` Sealed Joint Holdout `H1`** (preregistered & touched ONCE!) + **`E9.2` Full Robustness Battery** | **Final Oral Package Ready:** Complete verified ledger (`RESULTS_LEDGER.md`), reproducible artifacts, open-source `TieAudit`, zero unresolved reviewer objections from Plan C's 15-item register! |

---

## 7. What We Can Start RIGHT NOW (Even During the Slurm Outage!)

Because `sched-ice-slurmctl` is temporarily down, we don't have to sit idle — **4 high-value CPU / design tasks** can be prepared locally right now so we hit the ground running at full speed the second Slurm returns:
1. **`E1.1` Static Public-Codebase Audit:** Clone/inspect tie-breaking logic in public repos (`TRL`, `OpenRLHF`, `veRL`, `open-instruct`, `NeMo-Skills`, `JudgeLM`, `H4`) and check `external/HelpSteer2` + `.bench/ac1231` (`UltraFeedback` list-order vs. model-identity & length correlation — zero GPU needed!).
2. **`E0.2` Dry-Run Storage Audit:** Identify exact unreferenced pre-Dec-22 `runs/` targets for Batch 4 cleanup (`>150 GB` & `>200k` inodes recoverable safely).
3. **`E2.1` (`T2` Transformed-Output Generator & Double-Verifier):** Design, implement, and unit-test all 6 deterministic operation families (4 dev + 2 unseen holdout) with dual reference implementations and zero-leakage assertions.
4. **`E0.3` / `E4.2` / `E4.3` Code Implementation & Unit Tests:** Implement `Prior-SetMLE`, `VerAux`, `SymKL`, `C2` 8-slot parity block builder + automated causal contract verifier, and `src/tie_audit.py` with synthetic dummy-agent tests (all 100% testable on CPU in seconds!).
