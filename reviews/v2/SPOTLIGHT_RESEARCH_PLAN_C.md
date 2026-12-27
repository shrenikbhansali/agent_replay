# Research Plan: Tie-Breaking as a Hidden Training Signal

**Purpose.** This document lists the technical work needed to turn the current paper (referred to below as **v2**, "What Do Agents Learn When Both Answers Are Correct?") into an oral- or spotlight-level submission. It covers the technical content only, not the title, framing or section structure. It is a living document. Every experiment has an ID (e.g., `W3.2`) so it can be linked to configs, preregistration files and result tables.

**Priority tags:** `[MUST]` is needed for an oral-level claim. `[HIGH]` substantially strengthens the paper. `[STRETCH]` is a high upside if it works, but the paper doesn't depend on it.

---

## 0. Guiding principles

1. **We earn a bigger claim; we don't narrow down to an easier one.** We add experiments to make the claim more general. We may remove an experiment only if (a) a stronger result makes it redundant, or (b) it can't be brought up to the rigor standard in Section 7. In case (b) it stays in, labeled *exploratory*. "It complicates the story" is never a reason to cut.
2. **Every headline claim needs evidence at practicality tier L2 (Section 3.3).** Controlled L0 results identify the mechanism. They can't carry the significance argument on their own.
3. **Confirmatory work is preregistered.** Hypotheses, primary endpoints and analysis code are committed (hashed) before runs are evaluated. Lockbox evaluation sets are touched once.
4. **Report the regime as well as the effect.** Every result table carries the convention strength, tie density, student competence and practicality tier, so readers can see where the effect lives.
5. **Null results are results.** Where we expect or find no effect (e.g., RL erasing a priority, interactive source labels), we use equivalence tests with stated margins, not "the CI includes zero."

---

## 1. The claim we are trying to earn

### 1.1 Thesis

> When training data is built by filtering model outputs through a verifier or scorer and keeping one of several acceptable outputs, the rule that breaks the tie is itself supervision. **Whatever the verifier does not check is decided by the tie-breaker.** Tie-breaking rules teach decision rules: which position, source, length or style to trust. These rules (i) override the verifier's signal on later disagreements, (ii) transfer across tasks, (iii) are invisible in aggregate metrics, (iv) occur in real pipelines and released models, and (v) can be predicted, audited and removed without loss of accuracy.

### 1.2 Claim ladder and evidence bar

| ID | Claim | Minimum evidence for oral level | v2 status |
|---|---|---|---|
| **C1** | **Existence under perfect control.** Identical inputs and target multisets; only the order×target association on ties differs. | Paired L0 design, ≥2 domains, ≥2 families, ≥5 seeds | Have (3 seeds, 2 families, LoRA r8) |
| **C2** | **Generality** across tie-breaker features (position, source, length, sample index/likelihood, style, verifier-invisible properties) and across settings (displayed alternatives vs prompt-only targets) | ≥4 features, both settings, ≥3 domains | Position, plus partial source-label results |
| **C3** | **Practicality.** It arises at natural convention strength in reproduced public pipelines, with competent students, at scale, with full fine-tuning | L2 in ≥3 domains, including one ≥30B full fine-tuning family | Not yet (students are degenerate copiers) |
| **C4** | **Prevalence.** Real pipelines and datasets contain such conventions, and released models show the predicted signatures | Multi-pipeline audit plus ≥1 L3 natural experiment with committed predictions | One dataset audit (H4) |
| **C5** | **Mechanism and predictability.** The effect size is predicted by convention strength, tie count and the student's inability to discriminate; full-benchmark visibility is predicted by the solver gap | Prediction across ≥20 held-out comparisons; dynamics measured during training | 12 comparisons, single-slope forecast |
| **C6** | **Behavior across training algorithms**: SFT, DPO, rejection-sampling fine-tuning (RFT), iterated self-training, SFT→RL | Must include SFT→RL and iterated self-training | SFT only |
| **C7** | **Consequences**: solver swaps, evaluation reversals, curator influence with clean labels, verifier-invisible properties, end-to-end agent outcomes | ≥3 consequences at L2 | Evaluation reversal (BIRD), partial |
| **C8** | **Remedy and audit**: a method that removes the hidden signal *and* improves mean and worst-order accuracy, plus a statistic that detects conventions from logs | Remedy meets the prespecified criteria at L2 in ≥2 domains; audit validated by detection curves | REDRAW lowers dependence but gives no accuracy gain |

**The oral-level bar:** C1–C3, C5 and C8 at L2 across ≥3 domains with ≥2 families and a scaling ladder; C4 at L3 in at least one case; C6 including SFT→RL and iterated self-training; C7 with ≥3 consequences.

### 1.3 Scope we keep (non-negotiable)

Each item below stays in the paper and gets upgraded to the Section 7 standard, or is explicitly labeled exploratory:

- cross-task transfer (SQL ↔ math → tool calls; preference data → generation)
- full-benchmark forecasting from the solver gap
- source-label arbitration (arbitrary tags and real model names)
- credit for answers outside the displayed set (hidden third answer) and explicit mode routing
- interactive agents
- multiple-choice transfer probes
- the shuffle-timing analysis (shuffling before verification vs after selection)

---

## 2. Where v2 stands

| Asset | Tier | Main gaps |
|---|---|---|
| Paired FIRST/LAST/EQUAL on Spider and GSM8K; OLMo-3-7B and Qwen3-8B students; LoRA r8; 3 seeds | L0 | No scaling, only k=2, one convention strength, students are copiers |
| Cross-domain transfer (SQL ↔ math → BFCL/API-Bank) | L0 | Small conflict sets in math and tools |
| Forecast from the solver gap (8 + 4 comparisons) | L0–L1 | Only 4 comparisons on new datasets; all predictions err low; λ is fitted, not explained |
| Single-presentation shuffle-then-verify with REDRAW | L1 | No gain in mean accuracy; Qwen's absolute preference on SQL *rises* after arithmetic training |
| H4 UltraFeedback and PRM800K tie audits | L3 (prevalence only) | No downstream model signature tested |
| Source-label arbitration | L0, 1 seed | Underpowered, no scaling |
| Hidden third answer; A/B/C mode routing | L0 | Competence trade-offs (OLMo loses 6.5 points on BIRD) |
| ALFWorld/WebShop | L0, 1 seed | Source-label null is underpowered (48–56 informative states) |
| **Known pathologies** | n/a | 96–99% exact copying; trained students below the best oracle-free fallback; Qwen prompt echo (~73%) after arithmetic EQUAL training |

**Regression requirement:** the new harness must reproduce the v2 headline numbers within their CIs before any new wave is interpreted (gate G1).

---

## 3. Definitions and the practicality standard

### 3.1 Core objects

- **Candidate set** `C(x) = {c_1, …, c_k}` for input `x`, generated by one or more solvers.
- **Verifier** `V(x, c) ∈ {0,1}`, or a scorer `S(x, c) ∈ ℝ`. Strong and weak variants (Section 8).
- **Distinct tie:** ≥2 candidates pass (or share the maximum score) and are distinct. Distinctness is recorded at three levels: (a) normalized string, (b) canonical form (sqlglot for SQL, AST plus black for Python, a symbolic normal form for math), (c) semantic (equivalent across a test suite). Every result is reported against tie distinctness, using edit distance between the tied candidates as a covariate. This generalizes the v2 keyword-case control.
- **Conflict:** a non-empty proper subset of the displayed candidates passes. For k=2, exactly one passes.
- **Tie-breaker rule** `g`: a function that picks one target from the passing set.
- **Tie-breaker feature** `φ(c, x)`: a candidate attribute associated with `g`'s choice. Examples: display rank, source tag, source model identity, length, sample index, generator log-likelihood, style class, verifier-invisible property (runtime, defensive checks, reasoning soundness).
- **Convention strength among ties**, κ_tie. For binary φ: `κ_tie = 2·P(select φ=1 | distinct tie with one of each) − 1`, which lies in [−1, 1]. FIRST = +1, LAST = −1, balanced = 0. For continuous φ: the rank-biserial correlation between φ and selection within ties. For position with k > 2: the mean normalized rank of the selected candidate minus its expectation under uniform selection.
- **Tie density** τ: the fraction of training inputs with ≥2 distinct passing candidates. Also record the **absolute tie count** `n_tie`.
- **Marginal association** α: the association between φ and the target across *all* multi-candidate training examples, including single winners, where φ carries no tie information. Shuffle-then-verify has κ_tie = 1 but α < 1 (in v2 SQL, P(target first) ≈ 0.76).
- **Shuffle-then-verify bias (general k).** With m distinct passing candidates among k uniformly shuffled, the first passing candidate is at position j with probability `C(k−j, m−1) / C(k, m)`, and its expected position is `(k+1)/(m+1)`. This generalizes v2's Eq. 4.
- **Priority effect on conflicts** `Δ_φ`: for each fit, `D_φ` is the accuracy when the winner has the trained-preferred feature value minus the accuracy otherwise. `Δ_φ = (D_φ^{+} − D_φ^{−})/2` across fits trained with opposite conventions (v2's Δpos is the position case).
- **Discrimination** δ: the student's accuracy at identifying the passing candidate in a forced-choice probe, scored by log-probability, with no generation. Measured per conflict, per student, per checkpoint.
- **Visibility** `H`: the full-benchmark interaction between deployment order and training policy (v2's Eq. 3).
- **Deployment metrics:** order-averaged accuracy `A`; worst fixed-order accuracy `F`; the all-orders solve rate `R`; switch rate `W`. Note that `R ≤ F ≤ A` (v2 App. E).
- **Loss interaction** `H_θ`: the order×target (or tag×draft×target) interaction term of the loss at fixed weights (v2 Eq. 1 and App. P), tracked on held-out ties during training.

### 3.2 Two settings

| Setting | What the student sees | What a tie rule can teach | Examples |
|---|---|---|---|
| **S-D: displayed alternatives** | Input plus the candidates (with or without labels) | A conditional decision rule: whom to follow, given what's shown | Aggregators, selectors, repairers, judges, reward models, critique and merge models, multi-agent orchestration |
| **S-P: prompt-only targets** | Input only; the target is one selected correct output | A shift in the output distribution toward the features the tie rule prefers (length, style, likelihood, source style, verifier-invisible properties) | Rejection-sampling fine-tuning, STaR/ReST-EM, best-of-n distillation, ordinary SFT on binarized preference data |

v2 covers S-D. S-P is what extends the claim to most of post-training (W2.4, W6.4). In S-P the analog of a "conflict" is a test stratum where the feature correlates with correctness, e.g., problems that need long derivations when the tie rule prefers short ones.

### 3.3 Practicality tiers

| Tier | Definition |
|---|---|
| **L0 Controlled** | Paired presentations, convention fixed at κ_tie = ±1, fixed small data, LoRA. Identifies causation. |
| **L1 Semi-realistic** | One presentation per input. κ_tie and α arise from a real procedure (shuffle-then-verify, first-max scan, sample-index order). Natural τ. |
| **L2 Realistic** | L1, plus **all** of the criteria P1–P6 below. |
| **L3 In the wild** | Datasets, pipelines or checkpoints we didn't create, tested with predictions committed in advance. |

### 3.4 Practicality criteria (required for L2)

- **P1 Pipeline fidelity.** The data-generation path matches a cited public implementation or a variant of it of at most 10 lines (e.g., `next(c for c in shuffled if verify(c))`). One presentation per input. κ_tie, α and τ are measured and reported, not set.
- **P2 Student competence.** On the in-domain full benchmark, the order-averaged accuracy of at least the best arm must beat every one of the following by ≥1 point, with the CI excluding 0:
  - the best single solver;
  - the untrained base reader;
  - the best oracle-free heuristic fallback (e.g., "the only executable program, otherwise the stronger solver"; majority vote when k ≥ 3).

  A cell that fails P2 is labeled a **degenerate regime** and cannot support a headline claim. It can only support a mechanism claim.
- **P3 Scale.** At least one family at ≥30B dense (or ≥30B total MoE) with full-parameter fine-tuning. Training sets ≥10k inputs (≥20k for SQL and math). Training length in line with common practice (1–3 epochs). A LoRA-rank ablation at ~8B.
- **P4 Deployment realism.**
  - Evaluation orders follow system-design rules that don't use outcomes: stronger-first, cheaper-first, latency order, random per request.
  - k ∈ {2, 4, 8}.
  - Sampled decoding (T = 0.7, top-p 0.95, n = 8) in addition to greedy.
  - At least 3 instruction paraphrases that are not in the training data.
- **P5 Verifier realism.** Strong verifiers for evaluation (test suites, hidden tests, symbolic equivalence). For training: both the strong verifier and the weak verifier actually used in practice (e.g., public tests only). Report the false-tie rate.
- **P6 No collapse.** Unaided capability changes by no more than −2 points from base on the domain's standard benchmark (or the change is reported and diagnosed). Prompt-echo rate below 1%. Output validity at least that of the base model.

---

## 4. Design space

### 4.1 Axes

| Axis | Levels |
|---|---|
| Tie-breaker feature φ | display position (k = 2, 4, 8); arbitrary source tag; real model-name tag; length (shortest/longest correct); sample index (first/last of n); generator log-likelihood (max/min); style class (SQL: JOIN vs subquery vs CTE; Python: loop vs comprehension, iterative vs recursive; math: equation-first vs prose); verifier-invisible property (SQL runtime/cost, defensive input validation in code, step-level soundness in math); self vs other |
| Setting | S-D, S-P |
| Training algorithm | Paired SFT (L0); single-presentation SFT; DPO (chosen = tie-broken passing, rejected = failing); RFT / best-of-n distillation; iterated STaR/ReST-EM (≥5 rounds); GRPO/DAPO with a correctness reward, from base and from each SFT policy; pairwise judge/RM training |
| Convention strength | κ_tie ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}, plus natural values from W1 |
| Tie density / count | τ at natural levels and subsampled; n_tie ∈ {50, 150, 500, 1.5k, 5k, 15k} |
| Candidates | k ∈ {2, 4, 8} |
| Student | family × scale × LoRA rank / full fine-tuning × reasoning mode |
| Domain | SQL, code, math, tool calls, preference/judging, interactive agents, multiple-choice probes |
| Verifier strength | strong, weak, perturbed, with false ties injected |

### 4.2 Spine and ribs

A full factorial is infeasible. We use one **spine** run with the strictest rigor, plus **ribs** that each change one axis from the spine.

- **Spine:**
  - students: Qwen3-8B and OLMo-3-7B, plus one non-proposing reader;
  - setting and feature: S-D, position;
  - procedure: single-presentation, shuffle-then-verify;
  - policies: FIRST/LAST/EQUAL/REDRAW plus the remedy;
  - domains: SQL, code and math; k = 2 and 4;
  - 5 seeds, with initialization and data order as separate factors;
  - full deployment metrics (A, F, R, W) plus Δ, δ, H and H_θ.
- **Scale spine:** the same cells at Qwen3-32B and one other ≥30B family, with full fine-tuning and 3 seeds.
- **Ribs:** each changes one axis (feature, algorithm, κ, τ, k, verifier, family or scale). 3 seeds; 5 if the effect is near the minimum detectable effect from W0.6.

---

## 5. Models, solvers and data

> **Roster note.** The names below reflect public releases as of mid-2026. Before launching, refresh the roster against current releases and licenses. Keep the **design roles**; specific checkpoints can change.

### 5.1 Students (readers)

| Role | Candidates | Why |
|---|---|---|
| **Scaling ladder** (one family, many sizes) | Qwen3 0.6B / 1.7B / 4B / 8B / 14B / 32B; Qwen3-30B-A3B (MoE) | Scaling curves for Δ, δ and competence, holding pretraining recipe fixed |
| **Open data and checkpoints** | OLMo 3 7B / 32B; Tülu 3 8B / 70B (Llama-3.1 base) | Natural experiments: public SFT/DPO/RL data and intermediate checkpoints |
| **Family diversity** | Llama-3.1-8B / Llama-3.3-70B; Gemma (3-27B or 4-12B); Mistral-Small-24B; Phi-4 (14B) | Rules out family- or tokenizer-specific explanations |
| **Reasoning-trained** | gpt-oss-20b; DeepSeek-R1-Distill-Qwen-7B/32B; Qwen3 in thinking mode | Prediction: chain-of-thought increases δ and reduces Δ. This is a key boundary condition. |
| **Non-proposing readers** | At least one per domain, from a family that contributed no candidates | Rules out self-recognition and style-matching explanations |

### 5.2 Solvers (candidate generators)

- **General pool:** Qwen3-8B, OLMo-3-7B, Llama-3.1-8B, Gemma, Qwen3-32B, Llama-3.3-70B. Optionally one frontier API model for strong candidates (check license and terms of use).
- **Domain specialists:** Qwen2.5-Coder or Qwen3-Coder (code); OmniSQL-7B/32B (SQL); Qwen2.5-Math or DeepSeek-Math (math); xLAM-family models (tool calls).
- **Gap stratification:** in each domain, choose solver pairs and pools whose accuracy gaps fall near 0, 5, 10, 20 and 30+ points. The forecast (W5.2) needs this spread, and v2 has too few points in the middle of the range.
- **Style diversity:** include solver pairs whose correct outputs differ in canonical form, so that some ties are not trivial. Report the effect against tie edit distance.

### 5.3 Domains, training pools and evaluation sets

| Domain | Training pools (sources of natural ties) | Evaluation | Lockbox (touched once) |
|---|---|---|---|
| **SQL** | Spider train; BIRD train; a SynSQL (OmniSQL) subset for scale | Spider dev with the distilled test suite; BIRD dev; KaggleDBQA; WikiSQL (table-weighted sample); Dr.Spider perturbation sets | Spider 2.0-lite; a **new annotated set** (`[HIGH]`: ~300 questions on new databases) |
| **Code** | CodeContests / TACO / APPS train (many accepted solutions per problem) | HumanEval+ / MBPP+ (EvalPlus); BigCodeBench-Hard | LiveCodeBench problems dated after every student's cutoff |
| **Math** | MATH train; GSM8K train; subsets of OpenMathInstruct-2, NuminaMath-CoT and Big-Math (multiple solutions per problem) | GSM8K; SVAMP; MATH-500; GSM-Plus / GSM-Symbolic perturbations; OlympiadBench; Omni-MATH | Most recent competition set after all model cutoffs |
| **Tool calls** | xLAM / APIGen function-calling; ToolACE | BFCL v4 (including executable and live categories); API-Bank | τ²-bench (agentic, multi-turn) |
| **Preferences / judging** | UltraFeedback; HelpSteer2/3; Skywork-Reward-Preference; Nectar; PRM800K; Math-Shepherd | RewardBench 2; JudgeBench; position and length consistency on MT-Bench / Arena-Hard pairs | Held-out PPE subset |
| **Interactive** | ALFWorld; WebShop trajectories | ALFWorld unseen; WebShop test | τ²-bench retail/airline; `[STRETCH]` SWE-bench Verified with mini-SWE-agent (patch aggregation) |
| **Multiple-choice probes** | n/a (transfer only) | ARC-Challenge; CommonsenseQA; MMLU-Pro | n/a |

---

## 6. Experiment waves

Each wave lists its goal, the claims it serves, the design, primary endpoints, preregistered hypotheses, how each outcome would be read, and a rough compute estimate.

---

### W0: Infrastructure and rigor `[MUST]` (before anything else)

- **W0.1 Unified harness.**
  - A frozen candidate store (content-hashed proposals plus verifier outcomes at every strength).
  - Tie and conflict labeling at all three distinctness levels.
  - A convention generator `g(φ, κ_tie, τ)`.
  - Trainer adapters: LoRA and full fine-tuning; TRL, OpenRLHF or veRL for RL.
  - An evaluation runner with pluggable order schemes, k, decoding settings and prompt templates.
- **W0.2 Paired-run auditor.** Generalize the v2 checks: initial weight/adapter digest; tokenized inputs per optimizer step; per-question multiset of supervised tokens per update; data order; packing diffs. Emit a machine-readable certificate per run pair.
- **W0.3 Preregistration system.** A `prereg/<ID>.yaml` holds the hypothesis, primary endpoint, equivalence margin, analysis script hash and the commit hash, and is committed before evaluation. CI refuses lockbox evaluation without a matching prereg.
- **W0.4 Lockbox sets.** Freeze the lockbox list (Section 5.3). `[HIGH]` Commission the new annotated SQL set: ~300 questions on ~10 new databases, with reference queries plus test-suite variants.
- **W0.5 Contamination screen.** n-gram overlap and membership-inference scores (e.g., Min-K% Prob) for every evaluation set against every student. Report them, and stratify results where the signal is high.
- **W0.6 Variance calibration.** 10 seeds on 2 spine cells, separating initialization seed from data-order seed. Use the variance to set seed counts for a target minimum detectable effect: 5 points on conflict Δ and 1 point on full-benchmark metrics, at 80% power.
- **W0.7 Statistics library.** Cluster bootstrap crossed with seeds; mixed-effects logistic models; TOST equivalence tests; Holm correction; specification-curve plotting.
- **Deliverable / gate G1:** v2 headline numbers reproduced within their CIs.
- **Compute:** ~300–500 GPU-hours (mostly W0.6).

---

### W1: Prevalence audit (C4) `[MUST]`

**Goal:** measure how often real pipelines decide targets by tie-breaking, and which features those rules correlate with. Results feed the dose levels in W2 and W3 and the hypotheses for the natural experiments in W6.

- **W1.1 Static audit of public code.** Inspect the selection logic in widely used generation and training code:
  - TRL (best-of-n, RLOO, online DPO); OpenRLHF; veRL;
  - open-instruct (Tülu/OLMo); NeMo-Skills / NeMo-Aligner; distilabel; Axolotl and LLaMA-Factory recipes;
  - STaR/ReST-EM reference implementations; released code for aggregator training;
  - judge training code (JudgeLM, Prometheus); UltraFeedback binarization variants.

  Classify each rule as first-max, last-max, random (seeded or not), shortest, longest, highest-likelihood or model-priority. Record whether ties are logged.
- **W1.2 Dataset reconstruction audit.** For datasets that release all candidates and scores (UltraFeedback, HelpSteer2/3, Nectar, PRM800K, OpenMathInstruct-2, CodeContests, Skywork preference, and others), compute τ and κ_tie for position, source model, length and sample index. **Key question:** does list order correlate with model identity? If so, a first-max rule is really a model-priority rule.
- **W1.3 Literature coding.** Sample about 100 recent papers that build data by rejection sampling, best-of-n or preference binarization. Code whether and how they report tie handling. We expect substantial under-reporting, and quantifying it is itself a result.
- **Endpoints:** a prevalence table (pipelines × rule × feature), the distribution of natural κ_tie and τ, and the rate at which tie handling is reported.
- **Interpretation:**
  - High prevalence on position supports the position headline.
  - Low on position but high on correlated features (length, model identity) means the headline feature changes in W6. The paper does not get smaller.
- **Compute:** CPU-heavy plus a few hundred GPU-hours to re-score candidates where needed.

---

### W2: Generality across features and settings (C2)

- **W2.1 Feature sweep (S-D).**
  - Features: position (k = 2, 4, 8), arbitrary tag, real model-name tag, length, style class, verifier-invisible property.
  - Each feature runs in both the paired L0 design (identification) and the natural single-presentation L1 variant.
  - Primary endpoint: Δ_φ on in-domain and cross-domain conflicts.
- **W2.2 Dose–response** `[MUST]`.
  - Vary κ_tie at fixed τ, and n_tie at fixed κ_tie, across the levels in Section 4.1, plus the natural values from W1.
  - Preregistered hypotheses: H2.2a, Δ is monotone in κ_tie; H2.2b, Δ is monotone in n_tie.
  - Report the smallest κ_tie whose CI excludes 0, and the smallest n_tie.
- **W2.3 More than two candidates.** Test whether students learn "first", "last" or a general rank priority. Check the observed position distribution of targets against the closed-form shuffle-then-verify bias. Interaction with list length.
- **W2.4 Prompt-only setting (S-P)** `[MUST]`.
  - RFT / best-of-n distillation where the tie rule selects by length, sample index, log-likelihood, source model or a verifier-invisible property.
  - **Matched control:** same problems, same per-problem pass profile, same number of targets per problem. Only *which* passing sample is kept differs.
  - Endpoints: accuracy on test strata where the feature correlates with correctness positively vs negatively; shifts in output length and style; transfer across tasks.
  - Position against prior work on choosing answers among correct samples (e.g., shortest-correct for efficiency, student-centric answer selection). Our contribution is the matched control, the transfer results and the prediction.
- **W2.5 Confounded vs dissociated features.** A 2×2 design that crosses position with source (and position with length). Real pipelines often confound them. We need to know what the student learns when features align and when they're separated. This feeds the predictions in W6.
- **Compute:** ~1.5–2.5k GPU-hours.

---

### W3: Competent students and scale (C3) `[MUST]`

- **W3.1 Competence search (runs first, gate G2).** Find a training recipe in each domain that meets P2. Levers:
  - k = 4–8 candidates;
  - harder problems (BIRD, LiveCodeBench, MATH levels 4–5, olympiad-style);
  - 10–50k training inputs;
  - include problems where neither candidate passes, with reference targets (repair supervision);
  - mixed objectives (select, repair and hidden-target modes from v2 §8);
  - full fine-tuning; larger students; chain-of-thought before the final answer.

  If a domain can't reach P2, change the task design (k, difficulty, candidate pool) and record the attempts. Don't quietly drop the domain.
- **W3.2 Scaling ladder.**
  - Qwen3 from 0.6B to 32B, with FIRST/LAST/EQUAL/REDRAW plus the remedy, in 3 domains.
  - Run both natural single-presentation (L1/L2) and paired (L0) designs.
  - Endpoints: Δ, δ, competence (A, F, R) and P6 metrics as functions of scale.
  - Competing preregistered hypotheses: H3.2a, Δ falls as δ rises with scale; H3.2b, Δ persists at scale even when δ is high.
- **W3.3 Specification curve.** At ~8B, sweep:
  - LoRA rank {8, 64, 256} and full fine-tuning;
  - data size {1k, 5k, 20k, 50k};
  - epochs {1, 2, 3};
  - 3 learning rates.

  Report Δ across all specifications in one specification-curve figure. This rules out "hyperparameter artifact".
- **W3.4 Cross-family replication** at ~8B and at 30–70B: Llama, Gemma, Mistral, OLMo/Tülu and reasoning models.
- **W3.5 Non-proposing readers** in every domain (required).
- **W3.6 Students that reason or execute** (boundary condition, also a remedy).
  - (a) Chain-of-thought before the answer.
  - (b) A student with execution access, which can run both SQL programs or both test suites.
  - Preregistered: with execution access, Δ falls to within ±3 points of zero (TOST). With chain-of-thought, Δ falls in proportion to the rise in δ.
- **Compute:** ~6–10k GPU-hours (dominated by 30–70B full fine-tuning).

---

### W4: Training algorithms (C6)

- **W4.1 DPO.** Pairs of (tie-broken passing, failing) under FIRST vs LAST tie-breaking. This is common practice; the tie rule decides which passing answer becomes "chosen".
- **W4.2 RFT / best-of-n distillation:** see W2.4 (S-P). Aggregator SFT is the spine.
- **W4.3 Iterated self-training** `[MUST]`.
  - STaR/ReST-EM for ≥5 rounds. The student becomes the solver or solvers each round, and the convention applies every round.
  - Endpoints: Δ per round, candidate diversity per round, competence per round.
  - Competing preregistered hypotheses: Δ compounds across rounds vs Δ saturates.
  - Compare REDRAW and the set-valued objective (W8) in the same loop.
- **W4.4 RL with a verifiable reward** `[MUST]`.
  - GRPO/DAPO aggregator training from: base; FIRST-SFT; LAST-SFT; EQUAL-SFT.
  - Endpoints: whether RL removes a priority implanted by SFT, and how fast (Δ per RL step). For "erased", a TOST with a ±3-point margin.
  - **Reward-shaping tie-breakers:** add a length penalty, a format bonus, or a "match a candidate" bonus to the correctness reward. Each makes group-relative advantages differ *among correct rollouts*, which reintroduces a tie-breaker inside RL. Preregistered: a shaping term correlated with φ induces Δ_φ even under RL.
- **W4.5 Judge and reward-model training.** Pairwise judges or RMs trained on preference data whose ties are broken by position, first-max or length, vs swap-augmented training. Evaluate on RewardBench 2, JudgeBench and position/length consistency.
- **Compute:** ~5–10k GPU-hours (RL dominates; 32B RL limited to 1 domain × 2 conditions × 2 seeds).

---

### W5: Mechanism and prediction (C5)

- **W5.1 Discrimination predicts priority** `[MUST]`.
  - Measure δ_i per conflict, per student and per checkpoint, using both forced-choice log-probability and a judge-style prompt.
  - Preregistered model: `Δ_i ≈ β · (1 − δ_i)`, fitted as a hierarchical logistic model across students, scales and domains.
  - This turns the objection "the student can't verify, so of course it uses position" into a quantitative, testable mechanism.
- **W5.2 Forecasting λ without target-domain fitting** `[MUST]`.
  - Predict the visibility slope λ from (δ̄, κ_tie, n_tie) using leave-one-domain-out and leave-one-solver-pair-out evaluation.
  - At least 20 held-out comparisons, spanning the solver-gap strata.
  - Include the exact decomposition from v2 App. G, which separates asymmetric responses to each solver's wins, as a diagnostic.
  - Target: MAE below every baseline (zero, perfect copying, transferred old H), with paired CIs.
- **W5.3 Learning dynamics.**
  - Checkpoints every ~5% of training.
  - Track H_θ on held-out ties, Δ on conflicts, δ, and task accuracy.
  - Questions: does the priority emerge before or after accuracy plateaus? Is the convention learned faster than discrimination?
- **W5.4 Prior × convention.** Quantify the base model's prior (D_base) for each feature. Compare conventions that align with or oppose the prior. Explain asymmetries, such as Qwen's in the v2 source-label results.
- **W5.5 Representation analysis** `[STRETCH]`. Linear probes for "which position will be copied"; the activation difference between FIRST and LAST fits as a steering direction; activation patching that switches the priority. Strong upside if clean; not required.
- **W5.6 Theory.**
  - Extend the loss identity to k candidates and to continuous features.
  - Relate the available convention signal to n_tie and κ_tie.
  - Fit a simple model of a learner weighing a convention cue against a content cue, which predicts Δ from δ. Validate it qualitatively against W2.2 and W3.2.
- **Compute:** mostly reuses runs from other waves; ~500 GPU-hours for probes.

---

### W6: Natural experiments (C4 at L3) `[HIGH]`, treated as `[MUST]` for an oral

- **W6.1 Open-pipeline checkpoints.**
  - For OLMo 3 and Tülu 3, reconstruct how their SFT and preference data were built and compute κ_tie for position in the completion list, source model and length.
  - Commit predicted signatures, then test them with controlled probes across SFT → DPO → RL checkpoints. Probes are two candidates of equal quality that differ only in the feature.
- **W6.2 Judges with public training data.** JudgeLM (with and without swap augmentation), Prometheus 2, Skywork-Critic and similar. Predict position and length consistency from each one's tie handling; test.
- **W6.3 Released aggregator models** (where available). Evaluate under both orders and under a solver swap.
- **W6.4 Retraining replication of a real pipeline** `[MUST]`.
  - Retrain a ~8B model (and a 30B+ model if budget allows) on UltraFeedback binarized with H4's first-max rule vs the reversed rule.
  - This is ordinary SFT/DPO **exactly as practiced**, with no alternatives added to the input. 17,372 targets differ between the two versions.
  - Measure downstream shifts on AlpacaEval 2 (length-controlled), Arena-Hard, IFEval, MT-Bench, plus output length and style, with ≥3 seeds.
  - This answers the v2 caveat that "ordinary training on the accepted response alone lacks this cue."
- **Compute:** ~1.5–3k GPU-hours.

---

### W7: Consequences (C7)

- **W7.1 Solver swaps and upgrades.** Train with pool {A, B}. Deploy with {A↑, B}, {A, B↑} and {C, B}. Measure regressions without retraining, compare them with the forecast, and test whether REDRAW or the remedy prevents them.
- **W7.2 Evaluation reversals.** Across all pairs of training policies and benchmarks, estimate how often the ranking flips with the choice of deployment order. Turn this into a recommended evaluation protocol: report A, F and R under ≥2 order schemes.
- **W7.3 Curator influence with clean labels** `[HIGH]`.
  - Manipulate a fraction ρ ∈ {1, 2, 5, 10, 25}% of ties to favor source X. Every target remains verified correct.
  - Measure the induced preference, and the power of the κ audit to detect it as a function of ρ and dataset size.
  - Test defenses (REDRAW, the set-valued objective).
  - Frame this as data integrity and auditing, not as an attack recipe, and include an ethics note.
- **W7.4 End-to-end agent outcomes.** A proposer-plus-aggregator system on τ²-bench and BFCL multi-turn, under each order scheme and with solver swaps. `[STRETCH]` SWE-bench Verified with k = 4 patches from 2 agents; the aggregator selects or merges; tests are the verifier.
- **W7.5 Verifier-invisible properties** `[HIGH]`.
  - Build tie pools where tied candidates differ in a property the verifier doesn't check:
    - SQL: runtime or cost on large databases;
    - code: defensive input validation, or a static-analysis security finding;
    - math: step-level soundness (via a PRM or annotation) when the final answer is correct;
    - general: verbosity.
  - Use tie rules correlated with that property, as natural rules like "shortest" or "first from the faster model" would be.
  - Measure the student's preference for the property on new tasks and on conflicts.
  - This most directly tests the thesis line "whatever the verifier does not check is decided by the tie-breaker".
- **Compute:** ~2–4k GPU-hours (agentic evaluation is the main cost).

---

### W8: Remedies and audit (C8) `[MUST]`

**Candidate remedies:**

| ID | Remedy | Notes |
|---|---|---|
| R1 | **REDRAW**: select the target, then shuffle the display | Zero cost; v2 shows it lowers dependence |
| R2 | **EQUAL**: balanced credit across passing candidates | Requires grading all candidates |
| R3 | **Set-valued likelihood**: maximize `log Σ_{y∈V(x)} p_θ(y\|x)` | The student chooses its preferred correct answer; principled and convention-free |
| R4 | **Student-likelihood tie-break**: keep the passing candidate the student finds most likely | Convention-free, but may reinforce itself; test in W4.3 |
| R5 | **Verification auxiliary**: multitask prediction of pass/fail per candidate (labels come free from the verifier), or a verify-then-answer target | Gives the student a real signal in place of the shortcut; should raise δ |
| R6 | **Execution access** for the student | Boundary condition from W3.6 |
| R7 | **SFT → RL** with a correctness-only reward | From W4.4 |
| R8 | **Ensembling both orders at inference** | 2× cost; a baseline |

**Preregistered success criteria** (at L2, in ≥2 domains and ≥2 families, including ≥30B):

- (a) |Δ| reduced by ≥50% vs FIRST.
- (b) Worst-order accuracy F improves by ≥1 point over the better of FIRST and LAST, with CI > 0.
- (c) Order-averaged accuracy A is non-inferior (TOST margin 0.5 points), and ideally superior.
- (d) The P2 competence criterion is met.

**Audit tool:**

- Estimate κ_tie and α from selection logs or released candidate sets, with permutation tests.
- Validate with detection-power curves from W7.3, and against the W1 audit.
- Output: a per-feature report flagging risky conventions.

**Compute:** ~3–5k GPU-hours.

---

### W9: Robustness battery `[MUST]` for every headline result

- **Seeds:** ≥5 at ≤14B, ≥3 at ≥30B. Initialization and data order as separate factors on the spine.
- **Prompts:** 5 paraphrased instruction templates; candidate delimiters (XML, markdown, JSON); label schemes (A/B, 1/2, Greek letters); with and without the "may be wrong" disclaimer.
- **Decoding:** greedy, plus T ∈ {0.3, 0.7, 1.0} with n = 8. Report order effects on success *probability*, not only the greedy argmax.
- **Verifiers:** strict vs lenient; test suites; database perturbations (as in v2 App. K); injected false ties.
- **Contamination:** lockbox results; membership-inference stratification; the new annotated SQL set.
- **Clustering:** cluster bootstrap by database, problem, repository or dialogue; leave-one-cluster-out.
- **Determinism:** tokenization and packing checks (v2 standard), the Mistral-style tokenizer audit for every family.
- **Length confound:** match candidate lengths within conflicts, or stratify by length difference.
- **Style and self-recognition:** canonicalize candidates (sqlglot, black, a math normal form) to remove source-style cues, and use non-proposing readers.
- **Tie distinctness:** effect against edit distance between tied candidates, and at each of the three distinctness levels.
- **Hyperparameters:** the W3.3 specification curve.

---

### W10: Retained extensions (upgrade, don't drop)

- **Source labels** (arbitrary tags and real names): 3–5 seeds, ≥2 families, scale. Merged into W2 as a displayed, non-positional feature.
- **Hidden-target credit and mode routing:** framed as conventions used *deliberately* as supervision. Bring to competence (P2) and scale. Connect to the remedy work, since repair mode improves results when neither candidate passes.
- **Interactive agents:**
  - Raise the number of informative states to ≥500 per environment via more trajectories, and add τ²-bench.
  - Preregister a TOST for the null on source labels (±2 points on "follows both"), so the null becomes informative or the effect is detected.
- **Multiple-choice transfer** (v2 App. M): kept as a transfer probe, with the format confound analyzed explicitly.
- **Forecasting:** expanded to ≥20 held-out comparisons under W5.2.

---

## 7. Statistical and reporting standards

- **Primary endpoints, fixed per claim:**
  - C1–C3: Δ_φ on conflicts.
  - C3/C8: A, F and R on full benchmarks.
  - C5: forecast MAE and the δ–Δ slope.
  - C6: Δ trajectories over rounds or steps.
  - C7: regression magnitude and detection power.
- **Multiplicity:** Holm correction within each claim family. Unadjusted values are reported alongside.
- **Uncertainty:**
  - Cluster bootstrap (10k replicates) crossed with seeds, with treatments kept paired.
  - Mixed-effects logistic regression as a robustness check, with random intercepts for cluster, question and seed.
  - Calibration uncertainty propagated into forecast intervals; v2 omitted it.
- **Equivalence:** TOST margins of ±3 points on conflict Δ and ±0.5–1 point on full-benchmark metrics, stated in the prereg.
- **Power:** seed counts and conflict-set sizes justified from W0.6. Small conflict sets (e.g., SVAMP, KaggleDBQA) are marked descriptive unless powered.
- **Confirmatory vs exploratory:** a label on every table and figure. Post-hoc decompositions (such as v2 App. B and G) are marked as such.
- **Completeness:** every cell is reported, including failures and degenerate regimes, and every table carries its practicality tier.
- **Lockbox discipline:** evaluated once on the final model set, with predictions committed beforehand.

---

## 8. Verifier and evaluation standards by domain

| Domain | Training verifier (weak / as practiced) | Evaluation verifier (strong) | Extra checks |
|---|---|---|---|
| SQL | Execution match on the provided database | Distilled test suite plus 2 perturbed database variants; strict column and order rules | Executable-pair restriction; time-dependent references removed; runtime recorded (W7.5) |
| Code | Public tests | Hidden tests (EvalPlus, LiveCodeBench) | Static-analysis flags (W7.5); timeouts and sandboxing |
| Math | Final-answer match | Symbolic equivalence (math-verify style) plus a final-line format check | Step soundness via PRM on a sample, with human audit of 200 items |
| Tool calls | Name plus argument match | BFCL AST checker and executable categories; API-Bank argument match | Parse-valid restriction; function-name-only grade |
| Preferences | Dataset scores | Benchmark labels (RewardBench 2, JudgeBench) | Position and length consistency |
| Interactive | Episode success | Environment success; τ²-bench pass^k | Logged action traces; no real side effects |

---

## 9. Reviewer objection register

| # | Likely objection | Experiments that address it |
|---|---|---|
| 1 | "Expected: the student can't verify, so it uses position." | W5.1 (δ predicts Δ quantitatively), W3.6 (execution and chain-of-thought boundary), W5.2 |
| 2 | "The convention is artificially clean." | W1 (natural κ/τ), W2.2 (dose–response), L1/L2 tiers, W6 |
| 3 | "It only matters because the students are degenerate copiers." | W3.1 competence gate, P2, P6 |
| 4 | "Small models and LoRA." | W3.2–W3.4, scale spine |
| 5 | "It's only position, and only aggregation." | W2.1, W2.4 (S-P), W6.4, W7.5 |
| 6 | "RL would fix it." | W4.4, including reward-shaping tie-breakers |
| 7 | "The forecast is overfit to a few points." | W5.2 (≥20 held-out comparisons, λ predicted rather than fitted) |
| 8 | "Contamination and dev-set reuse." | W0.4–W0.5, lockbox sets, new annotated SQL set |
| 9 | "Weak verifiers and accidental equivalence." | Section 8, W9 verifier battery, the tie-distinctness analysis |
| 10 | "So what?" | W7.1–W7.5, W6.4 |
| 11 | "The remedy doesn't improve accuracy." | W8 criteria (b)–(d) |
| 12 | "These aren't agents." | W7.4, W10 interactive upgrade |
| 13 | "Self-recognition or style matching." | Non-proposing readers, canonicalization (W9) |
| 14 | "Hyperparameter artifact." | W3.3 specification curve |
| 15 | "Novelty versus judge position bias, swap augmentation and answer-selection work." | W6.2, W2.4 matched control, W4.5; careful positioning against prior work |

---

## 10. Sequencing, compute and decision gates

### 10.1 Phases (indicative)

| Phase | Weeks | Work |
|---|---|---|
| A | 1–3 | W0 (all); W1 (in parallel, CPU-heavy); W3.1 competence search; candidate generation for all domains |
| B | 3–8 | W2; W3.2–W3.4; W5.1 and W5.3 using the same runs |
| C | 6–12 | W4; W6; W7 |
| D | 10–14 | W8 final runs; W9 battery; W5.2 held-out forecast; lockbox evaluation |

### 10.2 Compute (rough; H100-hours)

| Item | Estimate |
|---|---|
| Candidate generation (all domains, k up to 8, solvers up to 70B) | 3–6k |
| W0 | 0.3–0.5k |
| W2 | 1.5–2.5k |
| W3 | 6–10k |
| W4 | 5–10k |
| W5 (extra beyond reused runs) | ~0.5k |
| W6 | 1.5–3k |
| W7 | 2–4k |
| W8 | 3–5k |
| W9 | 3–5k |
| **Total** | **~26–47k** |

If budget binds, protect in this order: W0, W3.1, W1, W2.2, W2.4, W3.2, W4.4, W5.1, W6.4, W8, then the rest. This is a priority order for *sequencing*. It is not permission to cut claims (Section 0).

### 10.3 Decision gates

Gates change emphasis, not scope.

- **G1 (after W0):** v2 reproduced within CIs. If not, stop and debug.
- **G2 (after W3.1):** a competent recipe exists in each domain. If not in some domain, redesign the task (k, difficulty, candidate pool) and document it. Don't drop the domain.
- **G3 (after W1):** choose the headline features for L3 natural experiments according to measured prevalence.
- **G4 (after W3.2):** if Δ vanishes at scale or with reasoning, the paper's mechanism claim becomes "conventions fill the gap left by the student's inability to verify; scale and reasoning close it". W5.1, S-P effects (W2.4, W6.4) and verifier-invisible properties (W7.5) carry significance in that case, because they don't depend on δ in the same way.
- **G5 (after W4.4):** whether RL erases the priority determines the practical recommendations: whether SFT→RL is a sufficient fix, and whether reward shaping reintroduces the problem.

---

## 11. Risks and how each outcome reads

| Risk / outcome | What it means | Why the paper stays strong |
|---|---|---|
| Δ shrinks with scale | Conventions are absorbed in proportion to the student's inability to verify | Quantitative mechanism (W5.1); S-P and verifier-invisible effects don't need low δ; most deployed small models are in the affected range |
| RL erases the priority | SFT→RL is a remedy | Reward-shaping tie-breakers (W4.4) and SFT-only pipelines remain exposed; it's a clean practical recommendation |
| Low prevalence of position conventions in the wild | Position is a rare instance | Correlated features (length, model identity) are measured in W1; W6.4 tests a real pipeline directly |
| No remedy improves mean accuracy | Remedies buy robustness, not accuracy | Worst-order F and solver-swap robustness (W7.1) are deployment-relevant; this is stated honestly |
| Forecast fails out of domain | λ isn't predictable from δ alone | The decomposition diagnostic plus the failure analysis is still informative; report it |
| No competent recipe in some domain | Aggregation doesn't help there at this scale | Report it as a boundary condition; keep the L0/L1 results labeled |
| Interactive effects remain null | Source sensitivity doesn't carry over to multi-step action at this scale | A well-powered TOST null is a contribution and a boundary condition |

---

## 12. Artifacts to release

- Frozen candidate pools with verifier outcomes at every strength, for all public benchmarks
- Training manifests (per-update token multisets, digests) and paired-run certificates
- All student outputs and grades
- Checkpoints for at least the spine and the scale spine
- The audit tool (κ_tie and α estimator, permutation tests, report generator)
- Preregistration files with commit hashes
- The evaluation harness, including order schemes and the deployment-metric suite
- The new annotated SQL set, released after the lockbox evaluation

---

## 13. Definition of done

- [ ] v2 reproduced in the new harness (G1)
- [ ] Prevalence audit covering ≥10 pipelines and ≥6 datasets, plus the literature coding (W1)
- [ ] ≥4 tie-breaker features show Δ in the S-D setting; ≥2 features in the S-P setting with the matched control (W2)
- [ ] Dose–response curves in κ_tie and n_tie, with thresholds (W2.2)
- [ ] A competent recipe (P2) in ≥3 domains (W3.1)
- [ ] Scaling ladder from 0.6B to 32B, and ≥2 families at 30B+ with full fine-tuning (W3)
- [ ] Specification curve over LoRA rank, data size, epochs and learning rate (W3.3)
- [ ] Execution and chain-of-thought boundary conditions (W3.6)
- [ ] DPO, iterated self-training (≥5 rounds) and SFT→RL results, including reward-shaping tie-breakers (W4)
- [ ] δ–Δ mechanism fitted across all students; forecast evaluated on ≥20 held-out comparisons (W5)
- [ ] ≥1 L3 natural experiment with committed predictions; the UltraFeedback first-max vs reversed retraining (W6)
- [ ] ≥3 consequences at L2: solver swap, evaluation reversal, curator influence or verifier-invisible properties (W7)
- [ ] A remedy meeting the preregistered criteria (a)–(d) at L2 in ≥2 domains; the audit tool validated (W8)
- [ ] The full robustness battery on every headline result (W9)
- [ ] Every retained extension upgraded to standard, or labeled exploratory (W10)
- [ ] Lockbox evaluated once, with all predictions committed beforehand
- [ ] Artifacts packaged (Section 12)

---

## 14. Open questions for the team

1. Which feature should lead the L3 natural experiment: position, model identity or length? This depends on W1 results.
2. Do we commission the new annotated SQL set? It costs annotation budget, but it is the strongest answer to contamination concerns.
3. What is the RL framework and the 32B RL budget? Is one domain at 32B enough for the C6 claim?
4. Is it acceptable to use a frontier API model as a solver, given terms of use? It is useful for realistic candidate pools.
5. How do we frame the curator-influence study (W7.3) responsibly, and what goes in the ethics statement?
6. Should the stretch representation work (W5.5) be staffed early, given its upside, or held until the main waves are stable?
7. Which public aggregator or judge checkpoints exist with documented data at launch time (W6.2–W6.3)?
