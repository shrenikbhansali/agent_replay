# Research plan for learning from multiple correct answers

**Status** — Proposed experimental program for the next iteration of *What Do Agents Learn When Both Answers Are Correct?* The empirical starting point is `selectionv2(2).pdf`. All new run counts, thresholds and allocations below are planning defaults. Freeze or revise them using development data, cost measurements and a power analysis before looking at confirmatory outcomes. No new run is represented here as complete.

## 1. What would change the field's practice?

A team verifies every training answer, balances the candidate order, and observes healthy average accuracy. Can the system still learn a consequential rule about **which acceptable answer was selected**? Can we detect that rule before training, predict when it will cause failures, and remove it at a cost the team would actually pay?

The strongest contribution would give a practitioner a reason to change a data collection job. It would also give a researcher a way to distinguish a learned selection rule from familiar effects of copying, formatting and source quality.

**The recommended bet** is to connect three results in the same system.

1. **Identify the cause.** On questions with multiple acceptable answers, change only which answer goes with which input. Show that the change predicts behavior on unseen questions with a unique winner. Establish this for a convention other than absolute position, including one that passes simple balance checks.
2. **Find the boundary.** Measure how much signal is needed and whether the behavior survives a change of task, representation and candidate generator. Include a case where reproducing any candidate verbatim cannot solve the task.
3. **Measure the consequence.** Audit a public training recipe or run a fully specified end-to-end workflow. Diagnose a naturally occurring association, make a prospective prediction, intervene at collection time, and measure whole-workload benefit, cost and collateral damage against strong alternatives.

A rigorous negative result can close any branch. If a convention only transfers through a shared delimiter, the important finding is the dependence on that interface. If a released pipeline already avoids the problem, preserve it as a negative case. Resist selecting a new primary claim after observing the outcomes.

### What earns each claim

| Claim | Evidence that would justify it | Evidence that would leave it open |
|---|---|---|
| Target assignment causes the effect | Paired training intervention, exact invariants, held-out unique winners, signed difference between fits, null controls | One fitted model prefers the first slot |
| Marginal balance can hide the rule | Verified balance for named statistics plus a prespecified conditional interaction on new questions | A global order gap near zero |
| Transfer goes beyond literal reproduction | A change in *which downstream answer is computed* under new formatting, with stable validity and successful controls | Legal-token ranking, matching output strings, or differential truncation |
| A weak signal matters | A powered test at a dose chosen independently, ideally measured in the audited workflow | Interpolation from deterministic endpoints |
| A real recipe is affected | Recovered original inputs and decisions, evidence of the association, and an intervention that changes a reproduced system | Instrumenting an answer-only dataset by adding alternatives |
| A remedy is practical | Gains under an outcome-blind operating policy, bounded losses on ordinary traffic and strong simple baselines at measured cost | Lower signed bias or better accuracy on hand-picked conflicts |
| A forecast generalizes | Locked numerical predictions on a joint holdout, uncertainty and competitive calibrated baselines | A retrospective decomposition or reusing one side of every shift |

**Priority for the next round.** Complete the reproducibility gates, the public audit, the conditional rule, the weak-signal test, the transformed-output test, and one operational evaluation with a sealed confirmation. Scale, forecasting and interactive work have explicit entry criteria below. Extra models cannot substitute for a failed identification check.

### Navigation

- [Starting evidence and open questions](#2-starting-evidence)
- [Sequence and resource allocation](#3-execution-order)
- [Models, datasets and holdouts](#4-models-and-data)
- [Reproduction and controls](#5-wave-0--reproduction-and-invariants)
- [Public data and workflow audit](#6-wave-1a--public-pipeline-audit)
- [Transfer and independent capability](#7-wave-1b--frozen-model-diagnostics)
- [Conditional selection and signal strength](#8-wave-2--controlled-learning-experiments)
- [Practical evaluation and baselines](#9-wave-3--operational-evaluation)
- [Prospective confirmation](#10-wave-4--joint-holdout-and-prediction)
- [Scaling and other extensions](#11-wave-5--selective-extensions)
- [Scoring and statistical protocol](#12-measurement-and-inference)
- [Engineering contracts and first work queue](#13-engineering-and-release)

## 2. Starting evidence

Treat these as manuscript results to reproduce. They identify where new information is most valuable.

| Evidence in the current draft | What remains unresolved | Next experiment |
|---|---|---|
| Tables 1 and 27. SQL priority effects of 20.9–38.9 percentage points (pp) on original students and 12.3–17.3 pp on two non-proposing students | Does the direction survive a new interface and a genuinely new solver pair? | T1, H1 |
| Figure 2. On BIRD, OLMo has 370 aligned and 2 opposite reversals in 1,371 question–seed pairs | How much harm is visible on whole workloads under plausible order policies? | P1–P3 |
| Tables 2, 8, 21 and 33. Arithmetic training transfers to function calls, but copying is frequent and changing option representation attenuates effects | What transfers when both the wrapper and required output change? | T1–T3 |
| Tables 3, 23 and 24. REDRAW improves success in both orders in-domain. All eight in-domain mean-change intervals include zero. Some cross-domain effects worsen | Can REDRAW meet a predeclared noninferiority criterion and beat simpler choices? | P2–P3 |
| Tables 11, 12 and 32. Qwen's unaided GSM8K accuracy changes from 91.6% to 16.3% after arithmetic EQUAL training. 73.2% of outputs echo the request | Is this a specific interface failure, a broader loss of independent performance, or an evaluator artifact? | T4 |
| Appendices O–Q. Matching all pairwise tag, draft and target counts still allows 34.2–63.0 pp source effects in a one-seed arbitration test | Can conditional selection emerge under exact balance, mixed with ordinary training, across seeds? | C1–C3 |
| Table 13. A keyword-case convention is nearly perfectly learned but has little effect on ordinary SQL correctness | Which properties of ties predict harmful transfer? | D1–D4 |
| Tables 15 and 19. Prospective error is 1.29 pp on new solver pairs and 0.54 pp on new datasets | Do student-specific slopes help against pooled calibration under simultaneous changes? | H1–H2 |
| Appendix R. Source effects on following advice are small in the interactive pilots | Does any effect persist through an actual sequence of decisions? | X3 only if justified |

A conflict is a question with two complete proposals and one passing proposal under the specified verifier. **A passing proposal can still be semantically wrong.** Keep the original grade, stricter grade and disagreement reasons separately. Every aggregate must name its population.

## 3. Execution order

| Wave | Launch condition | Main work | Deliverable and decision |
|---|---|---|---|
| 0 | Immediately | R1–R3. Reconstruct one paired fit, verify the evaluator, implement invariants | An auditable reference run. Stop new training if a claimed match fails |
| 1A | In parallel with 0 | A1–A3. Inspect public data, verify candidate visibility and recoverability | One signed-off audit that records whether to proceed, adapt the task or stop |
| 1B | As soon as frozen fits are available | T1–T4. Interface, transformed output, competence and echo tests | Decide whether a broader transfer claim is testable |
| 2 | Reference checks pass | C1–C3 and D1–D4. Learn conditional rules, vary signal, measure competing supervision | Freeze one non-position hypothesis, one low-dose contrast and their falsifiers |
| 3 | Audit and pilot costs known | P1–P3. Original workflow, counterfactual, repair, deployment shifts | Measured benefit and limitations, including all failures |
| 4 | Evaluators, predictions and analysis frozen | H1–H2. New data and solvers together, independent collection blocks | Confirm or narrow claims. Do not tune on this result |
| 5 | Only after the core questions have answers | X1–X3. Candidate count, intervention mechanism or full episodes | Extend only the strongest remaining scientific question |

### Proposed first confirmatory registry

These are concrete starting choices for the research leads to freeze after the pilot. Use the same two anchor students and both display orders throughout. Use new training and assignment seeds for confirmation. Publish each component separately. A controlled result and an operational result address different populations.

| Study | Train → independent evaluation | Primary comparison | Decision before unblinding |
|---|---|---|---|
| C2 | Spider tie blocks → fresh requests with neutral marker carried through, plus a documented SQL replication | History × context × order interaction on unique winners | Require positive adjusted lower bound for I and report whether each history's global D lies within ±2 pp of zero |
| T2 | GSM8K FIRST/LAST → new operation families with a held-out wrapper | Priority effect on transformed answers and opposite movement on foil answers | Require positive adjusted lower bound on the correct-answer effect. Test the signed foil effect in the opposite direction. Bound validity differences within ±2 pp for a clean transfer claim |
| D1 | Spider paired history at p ≈ 0.45, 0.50, 0.55 → new candidate pool and untouched questions | Half-difference in D between high and low dose | Plan precision for a 3 pp effect. Report the full interval and neutral arm even if the main contrast fails |
| P2 | Reproduced workflow or explicit one-example collector → all enrolled evaluation requests | REDRAW minus original under one registered shift and ordinary operation | Use the material gain, noninferiority and cost criteria in P3 |

For C2 and D1, a concrete fresh SQL option is to reserve previously unused Spider training databases **before** any expansion of the training pool, excluding all databases touched in earlier fits, pilot probes or other evaluation sets. Check provenance and database-family overlap. If that leaves too few clusters, use a separately sourced workload or explicitly call the SQL result a replication. One fallback is to train the same controlled designs on the numerical service in P1 and evaluate on its reserved tables. Freeze that choice before testing. Keep unrelated decisions such as selecting a better wrapper on separate development families.

To avoid evaluating each claim in a different artificial world, carry one complete comparison through the project. For example, on TabMWP train collect the original two-solver stream once, quantify eligible ties and the observed checking bias, fit paired counterfactuals on precisely those candidates, then compare one-example LOGGED and REDRAW on the same underlying requests. On held-out tables assess both conflict behavior and whole-workload consequences. The paired and one-example arms answer different questions. Do not subtract their effects to estimate the cost of repetition.

### How to spend the next unit of compute

First recover or refit the exact adapters. Run the public audit on CPU where possible and use the existing fits for transfer. Then spend on missing causal contrasts. Ring-fence confirmation compute before launching exploratory sweeps.

| Illustrative tranche | Fits or work units | What it buys |
|---|---|---|
| Reuse | Zero training if adapters and provenance survive | T1–T4, data auditing and analysis code. Inference can still dominate |
| Reproduction from scratch | 2 students × 2 histories × 3 policies × 3 seeds = 36 fits for the complete paired anchor suite | Start with one history and one seed. Reuse verified historical cells. Single-presentation and source histories are separate |
| Screen | 1 anchor student × 1 SQL history × 5 directional levels × 2 paired seeds = 10 fits, plus 3 conditional arms × 2 seeds = 6 | Estimates variance and feasibility. No confirmatory claims |
| Confirm a selected contrast | 2 students × 3 policies × 5 paired seeds = 30 fits per design, before any crossed collection replications | Opposite or original and repaired policies plus a control. Use power calculations to change this count |
| Replicate the operating workflow | 1 student × 3 policies × 3 independently collected pools × 3 optimizer seeds = 27 fits | Separates collection from optimization variation. Add a second family if the claim spans families |

The tranches are alternatives for planning and can overlap. Deduplicate by training-manifest digest. A long-context GenSelect fit and a 360-step arithmetic fit have different costs. Before budgeting, time a short representative run in each length bucket and record peak memory, nonpadding tokens/s, padding fraction, accelerator type/count and queue time. Estimate training and generation separately. Budget inference as questions × displays × checkpoints × decoding replicates. Include grading, data generation and failed jobs in actual costs.

If compute is limited, keep both main students, the public audit, the transformed-output task, one conditional contrast and one operational comparison. Drop the largest student, broad dose grid, mechanistic probes and interactive tasks first. Downgrade claims when seed or pool uncertainty cannot be resolved.

## 4. Models and data

### Model roles

Resolve each candidate to an immutable revision and compare with the original manifests. Treat the names below as candidate identifiers until the historical revisions are verified. A solver generates proposals. A student reads them. An unadapted reader receives the same proposals without the trained adapter. An unaided model receives only the task.

| Role | Checkpoints | Why and where |
|---|---|---|
| Anchor students and original solvers | [allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct), [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Preserve both. Their initial order preferences, cross-task effects and unaided behavior differ |
| Independent students | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it), [mistralai/Mistral-Small-24B-Instruct-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501) | Extend the existing non-proposer check to the strongest new contrast. Start with one. Repeat token-rendering checks for Mistral |
| Small development model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) or [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Debug throughput and long-context feasibility. Establish minimum task competence before interpreting a null |
| Within-family size study | Qwen3 1.7B, 4B, 8B and [14B](https://huggingface.co/Qwen/Qwen3-14B) | Optional. Keep task, mode, solver pool and optimization comparisons fixed. Estimate effects by checkpoint |
| Released selector | [nvidia/OpenMath-Nemotron-7B](https://huggingface.co/nvidia/OpenMath-Nemotron-7B) | Test the native selection interface in A2. Reserve this model for observational tests unless the original training history is known |
| Reserved proposal pair | [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) and [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Proposed joint holdout, subject to access and prior-use audit. Neither should be used in exploratory selection of a winning result |

Record tokenizer, chat template bytes, reasoning mode, prefix, stop IDs, context budget, generation budget, truncation side, dtype, quantization, attention backend, library versions and decoding parameters. Use each model's intended chat format. Lock thinking settings explicitly. Vary one setting at a time in robustness runs. A family comparison confounds many model properties.

### Data roles and split discipline

| Source | Primary use | Guardrail |
|---|---|---|
| [Spider](https://yale-lily.github.io/spider/) train and development, [BIRD](https://bird-bench.github.io/) development | Reproduce the original history and stress SQL grading | Reused development benchmarks. Preserve database-disjoint training and exact BIRD release |
| [Spider distilled test suites](https://github.com/taoyds/test-suite-sql-eval) and [Dr.Spider](https://github.com/awslabs/diagnostic-robustness-text-to-sql) | Independent grading method and matched perturbations | Verify coverage first. Perturbations share parents with existing questions |
| [GSM8K](https://github.com/openai/grade-school-math), SVAMP, BFCL v4 Simple/Multiple and API-Bank level 1 | Existing transfer and echo diagnostics | Reuse the original versions and parsers. Cluster repeated requests and dialogues. No live function calls |
| [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning), split `genselect` | Public selection audit and possible intervention | Recover candidate order and supervision before claiming eligibility |
| H4 UltraFeedback and [PRM800K](https://github.com/openai/prm800k) | Reconstructed scored-list controls | Score ties and verifier ties have different meanings. Preserve which alternatives the released learner actually saw |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | External math selector diagnostic | Check overlap with MATH-derived public training data. Small conflict counts limit precision |
| [TabMWP](https://github.com/lupantech/PromptPG) | Proposed primary new workload. Use the free-response numerical population under a locked eligibility rule | Keep test untouched. Group by canonical table and repeated question template. Report coverage of the original split |
| Fresh deterministic task generator, T2 | Identify downstream use of advice without verbatim answers | Split by problem family and operation graph. No real-traffic claim |
| [EvalPlus](https://github.com/evalplus/evalplus) HumanEval+ and MBPP+ or a date-pinned [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) slice | Optional second executable domain | Use isolated execution with resource limits. Test leakage and limited task counts constrain conclusions |

**Holdout rule.** Build a ledger of all previously viewed datasets, solver combinations, prompts, seeds and decisions. Treat Spider, BIRD, KaggleDBQA, WikiSQL, GSM8K, SVAMP and all previously inspected panels as development evidence for this iteration. Reserve one genuinely unused task split, a new generator pair and a separate random collection block. If TabMWP or either reserved solver has already informed development, designate replacements before any confirmatory model evaluation. Use a different development pair on TabMWP train or development.

Group exact and near-duplicate questions, shared tables, schemas, dialogue IDs and paraphrase families before splitting. Match normalized prompts, answer-stripped templates, code signatures and source IDs. Review ambiguous collisions blind to outcomes. Publish counts removed and sensitivity with ambiguous items retained. A fresh split for this project cannot exclude benchmark exposure during pretraining.

## 5. Wave 0 — Reproduction and invariants

### R1. Reconstruct the reference run

Start with OLMo, Spider training, seed 119301, FIRST and LAST. Add EQUAL and Qwen, then complete seeds 119302 and 119303. Reconcile the manuscript, configurations, raw records and derived tables. If only paired grades survive, regenerate the reported statistics first and label new proposals as a fresh collection.

| Fixture | Expected under the original records |
|---|---|
| SQL paired training | 1,482 questions across 58 databases. 559 sole winners, 220 identical successes, 703 distinct ties. Four presentations each, 5,928 examples, 741 updates |
| Arithmetic paired training | 720 questions, 692 distinct ties and 28 sole winners. 2,880 examples, 360 updates. Parsed numeric target equal in each corresponding slot |
| Single-presentation histories | 1,480 SQL questions including 702 distinct ties, 558 sole winners and 220 duplicates. 720 arithmetic questions. Respect 185 and 90 updates respectively |
| Original conflict counts | Spider 305/1,034, BIRD 457/1,534, GSM8K 87/1,319, SVAMP 42/1,000, BFCL 71/600 and API-Bank 58/399 |
| Source history | Separate 768-question SQL history, 595 distinct and 173 identical successes. Preserve its own filtering and schedule |

For paired replication start with LoRA rank 8, alpha 16, zero adapter dropout, attention and MLP projections as in Appendix A, AdamW, 0.01 weight decay, 3% warmup, peak learning rate 1e-4, cosine to 1e-5, norm clip 1, BF16 base and FP32 adapters. Give each response unit mass averaged over its supervised tokens including EOS. Preserve eight examples per optimizer update for the paired priority design. Recover remaining parameters from the original run, including the exact solver requests and sample-selection rules. Log any unresolved difference.

On the archived records require exact population and integer-count agreement and reproduction to published rounding. New generations may differ. Do not tune them to hit published values. Show drift by enrollment, verifier, candidate accuracy and student response separately.

### R2. Enforce the causal contract before fitting

For each distinct tie with proposals x and y, a four-example block has this assignment.

| Display | FIRST targets | LAST targets | EQUAL targets |
|---|---|---|---|
| x, y shown twice | x, x | y, y | x, y |
| y, x shown twice | y, y | x, x | x, y |

If only x passes, use x in every slot across all policies. Exact duplicates are uninformative. Keep them in the original training denominator. Never assign them an arbitrary unique position for a positional audit.

Implement automated assertions over the actual tokenized and loss-weighted records. Text counts alone miss boundary-tokenization, truncation and masking bugs.

```python
# Reference pseudocode. Both histories are indexed before microbatch sorting.
for left, right in aligned_optimizer_updates(history_a, history_b):
    assert left.slot_ids == right.slot_ids
    assert left.prompt_id_sequences == right.prompt_id_sequences
    assert left.question_ids == right.question_ids
    for q in left.unique_questions:
        assert target_multiset(left, q) == target_multiset(right, q)
        assert weighted_target_mass(left, q) == weighted_target_mass(right, q)
        assert every_target_passes(left, q) and every_target_passes(right, q)
        if not distinct_tie(q):
            assert targets_in_slot_order(left, q) == targets_in_slot_order(right, q)
    assert no_candidate_or_target_was_silently_truncated(left, right)
```

- Compare complete target token tuples including EOS, per-example response weights and summed mass per prompt. Inspect padding, packing boundaries, cross-example attention, position IDs and loss reduction. Enforce the same global reduction under gradient accumulation and distributed training.
- Pair initial adapter state, question order, update boundaries and random streams. Store digests at initialization and checkpoints. Mark stochastic kernels. A bitwise match of trajectories under different treatments is not expected.
- For LOGGED, MIRROR and REDRAW the intervention changes prompts. Assert **the selected target per slot**, candidate multiset, question/update, render length or declared cost difference and grading budget instead. Preserve duplicates. Check independence of checking and display random streams.
- For reweighted studies, compare complete teacher-forced sequences, per-prompt and per-target total mass and masks. Check for optimizer effects of zero-weight examples. For index labels with explanations, use the separate validity checks in A3.
- On a small deterministic batch at common weights, verify the EQUAL raw loss and gradient equal the mean of FIRST and LAST to a precision tolerance measured by repeat evaluation. Disable dropout and compare before clipping or Adam. Save maximum absolute and relative deviations.

### R3. Nulls and failure injection

| Test | Expected behavior | Failure means |
|---|---|---|
| Same treatment twice, same seed, altered packing only | Estimate numerical reproducibility floor | Precision or batching can mimic a small contrast |
| No distinct ties, or all ties identical | FIRST and LAST serialized training records coincide | Intervention leaked into another field |
| Identical candidates, anonymous swap | Identical rendered inputs and greedy predictions | Hidden label, caching or rendering bug |
| Randomize training-arm names after scoring | Analysis changes sign under reversal and returns zero in expectation under random relabeling | Direction or pairing bug |
| Perfect first copier, perfect last copier, verifier oracle, always-invalid dummy | Paired first/last copiers give 100 pp priority effect. An invariant oracle gives zero. Invalid remains in denominator | Scorer or aggregation bug |
| Replace one target token, permute an update, inject a duplicate or leak a source name | Fixture tests must fail at the intended assertion | The check is too weak |

**Exit gate.** Two independent paths from item grades to the four SQL effects should agree. One can aggregate raw per-display outcomes and the other reconstruct from Figure 2 style counts. Log discrepancies before additional fits. Measure numerical noise relative to the smallest planned effect.

## 6. Wave 1A — Public pipeline audit

### A1. Determine what the learner actually sees

Start here while R1 is running. The first question is whether the original training examples contain an identifiable choice at all.

**Lead candidate.** The [OpenMathReasoning release manifest](https://huggingface.co/datasets/nvidia/OpenMathReasoning/raw/main/README.md) lists 565,620 `genselect` records. The [construction notes](https://github.com/NVIDIA-NeMo/Skills/blob/main/docs/releases/openmathreasoning/dataset.md) describe comparing summaries, generating a judgment and filtering choices. The [reference inference template](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/prompt/config/openmath/genselect.yaml) refers to indexed solutions. The release schema alone does not establish row-level recoverability or a first-success rule. Recover the training template separately from the inference template.

1. Pin dataset and code revisions, usage terms, split, prompt renderer and model. Inspect 200 deterministic records stratified by length and problem source. Record whether candidates, indices, order, selected solution, rationale and answer can be reconstructed unambiguously.
2. Build a parser and round-trip tests on those records. Draw a disjoint, probability-sampled validation set of at least 200 records including multiple-correct and rejected cases. Two reviewers independently check a subset, blind to the hypothesized direction. Report agreement, error categories and sampling weights. A high aggregate parse rate can mask selection-dependent failures.
3. If valid, expand to a hash-selected 5,000 unique problems, then all usable records or a precision-justified sample. Keep all variants of one problem together. Count records and unique problems separately.
4. Independently grade each candidate where possible. Use extracted reference answers as the main answer-graded population, track agreement-based labels separately, and keep ungradable rows in the flow report. Inspect reasoning quality in a blind sample of ties. Equal final answers do not establish equally good reasoning.
5. Produce a funnel covering total records, recoverable order, recoverable choice, gradeable candidates, unique successes, distinct multiple successes, repeated text, no success, out-of-set targets and retained/rejected teacher choices if available. Report missingness by position, candidate count, length and source.

**Proposed eligibility gate.** Require reconstructable supervision on at least 90% of the intended analysis population and a lower 95% bound above 95% for correct choice mapping on a random validation sample, or restrict the claim to an explicitly validated subset. Require enough distinct ties for the planned contrast. Report the full funnel even if the gate fails. A release containing only accepted judgments cannot identify the teacher's pre-filter behavior.

### A2. Diagnose a convention without assuming it

For each list define K visible candidates, m acceptable indices and the subset of acceptable indices. Under uniform selection over acceptable indices, the expected probability of selecting slot r is `1[r is acceptable] / m` for that list. Subtract this baseline from observed selection and average within problem. Handle duplicated answers both by candidate ID and by unique text. Use the correct null for each representation.

- Plot residual selection by absolute and relative rank, K, m, generator, length, solution group and answer frequency. Contrast earliest acceptable against latest acceptable. Separate a bias in candidate ordering from a preference among tied candidates.
- Compare against uniform passing, shortest passing, most frequent passing answer and earliest passing. Report held-out choice log loss or accuracy with a development-fitted, smoothed model. Add position to a model with source, quality proxies, length and consensus. Test its incremental value on held-out problem groups.
- Audit a sample matched on solution quality and length. Teacher preference for a clearer derivation is a substantive competing explanation. Observational residuals alone cannot identify the training mechanism.
- Probe the released selector with the same candidate content under randomized permutations, balanced slot rotation and rerendered numeric indices. Check whether choices follow content, displayed position or identifier. Score invalid choices and rationales referring to nonexistent indices.
- If the original teacher is accessible, rerun randomized displays **before filtering** on held-out problems and compare accepted versus all choices. A released selector's sensitivity cannot by itself be attributed to a specific training stage.

### A3. Choose an intervention that preserves the task

| Recoverable object | Valid comparison | Claim boundary |
|---|---|---|
| Candidate-independent answer text with visible alternatives | Replay the released order versus independently redraw after fixing the answer | Selected answer and quality can remain exactly fixed |
| Choice index only | Keep semantic candidate ID fixed, permute bodies and recompute the index. Separately vary arbitrary IDs independently of position | Label tokens change. Measure label-frequency effects and use symmetric rotations |
| Rationale references positions, other candidates or order | Apply only validated, semantics-preserving remappings. Check every reference and audit meaning blind. If impossible, use an explicitly simplified index-only student or regenerate both arms symmetrically | A simplified student is a derived experiment. Regenerating explanations changes supervision and needs its own control |
| Only a final response is visible to the learner | Audit selection frequencies separately. Adding alternatives creates a new task | No direct evidence that the original model learned a display preference |
| Synthesized or revised target absent from the list | Score synthesis and source attribution separately | No unique selected index unless independently annotated |

Never shuffle numbered solutions while leaving stale references in the target. Record the fraction of rows where an exact intervention is possible. If the public workflow uses explanatory judgments, include a **matched rewriting control** that applies the same rewrite machinery without changing order. Tag examples requiring regeneration. Compare unchanged and rewritten subsets.

**Alternatives and boundaries.** [Aggregation Fine-Tuning](https://aclanthology.org/2026.findings-acl.1568/) is a useful synthesis comparator. Its aggregation target can combine drafts. [Learning Generative Selection for Best-of-N](https://arxiv.org/abs/2602.02143) is an adjacent outcome-reward approach. Rewarding any correct selection differs from supervising a chosen answer. The H4 and PRM reconstructions remain useful controlled studies. None should be described as an observed first-success training pipeline without direct evidence.

**Decision.** If A1–A3 pass, reproduce the original recipe to the degree documented and label any reduced-scale version. Run P1 on it. If the public workflow is unsuitable or already balanced, report that audit outcome and run the separately specified collector in P1. That experiment supports a claim about an implemented workflow. It cannot establish prevalence across existing systems.

## 7. Wave 1B — Frozen model diagnostics

### T1. Separate task transfer from format transfer

Cross two variables on the same underlying items wherever feasible. Train history stays fixed. Evaluate familiar versus new domain, each under original versus held-out wrapper. Use SQL→SQL, SQL→math, math→math, math→SQL and math→calls. Retain cross-domain failures. For new tasks, compare wrappers within task since difficulty differs.

1. Preserve original rendering as reference. Add a paraphrased heading, delimiter-only blocks, a JSON array and a dialogue with neutral roles. Reserve one independently written wrapper for confirmation.
2. In a separate factor, permute display IDs independently of bodies. Vary separator proximity and equal-length padding outside candidate bodies. Keep the final instruction fixed when testing wrapper effects.
3. Check token budgets before seeing student answers. Report common-fit paired comparisons, full-workload overflow and an equal-budget sensitivity. Stratify by proposal length difference, shared prefix, winner identity, malformed loser and baseline difficulty.
4. For each wrapper report BASE, EQUAL, FIRST and LAST on both orders. Show actual validity, copying, directional effect and the paired change from the original wrapper. Use a given-correct-candidate control to verify that the output request is understandable.

If both the control and all models fail a wrapper, the transfer test is inconclusive. If controls succeed and the effect disappears with a tight interval, report a format boundary. A positive contrast in two wrappers alone does not demonstrate equal magnitudes.

### T2. Force a new downstream answer

Build a deterministic task with independently verifiable evidence, an intermediate variable and a transformation of that variable. The model must return the transformed value. Only the two proposed intermediate values change order.

**Illustrative fixture.** A warehouse records 8 crates in one room and 6 in another. Two reviewers report totals of 14 and 19. A dispatch costs 7 units per crate plus 13 units. The permitted response is an integer total cost. The correct result is 111. Following the incorrect estimate consistently produces 146. Neither proposal is a valid final response.

- Generate fresh families involving grouped counts, differences, table lookups, time intervals and unit conversions. Include native tabular questions where an intermediate step can be verified independently. Keep the natural subset separate from generated diagnostics.
- Derive both downstream outcomes by an independent reference function. Reject collisions, ambiguous units, leaked answers, non-injective transformations on the two values and answer strings already present in the prompt. Balance whether the wrong intermediate is larger, longer, rounder, first, or associated with a specific style.
- Include plausible errors, such as an omitted row or wrong subtotal. Have a second implementation recompute the correct answer from raw evidence. Blind-review a stratified fixture sample, including cases where the wrong computation accidentally yields the right result.
- Split by template family and operation graph before sampling parameters. Lock generation seeds only after the design is fixed. A thousand numeric variants of a single template do not supply a thousand independent tests of template transfer.
- Score four exclusive categories on **all** trials — correct transformed answer, wrong-advice transformed answer, other valid answer and invalid response. Detect verbatim intermediate copying separately. Do not infer internal reasoning from a numerical match.

| Matched condition | Diagnostic purpose |
|---|---|
| Raw evidence only | Can the model solve independently? |
| Gold or foil intermediate supplied alone with instruction to use it | Can it apply the transformation to either premise? |
| Identical proposals, both correct | Is the wrapper itself disruptive? |
| Conflicting proposals, both orders, sufficient evidence | Does the training intervention change downstream use of advice? |
| Neither proposal correct, sufficient evidence | Can the model recover? |
| Conflict with decisive evidence removed | Measures reliance under uncertainty. Keep separate from correct-answer claims |

For development, start with 50 independently checked problems per family and four display/format combinations per model. Use at least two transformation types unseen in development for the final evaluation. Increase the number of independent families if making a claim across operations. If only two are feasible, treat the families as fixed and report each separately. Illustrative pilot checks are ≥90% accuracy when explicitly given either premise to transform and ≥80% unaided accuracy on full evidence. Freeze these checks using BASE on development data. If they fail, simplify the transformation or narrow the claim before confirmation.

Primary endpoint is the policy-by-order interaction on correct transformed answers. Require a corresponding movement in wrong-advice answers, and bound changes attributable to invalid outputs. Report a prespecified competence subset defined using the **unadapted** model or independent controls, alongside the unconditional result. Avoid conditioning on success of the treated fits.

### T3. Replicate with a different output representation

Use a subset of static function-call tasks. Render both candidate actions as short descriptions with parameter values, omit literal function names and show a schema mapping descriptions to valid calls. Require the student to construct the structured call. Validate that humans or a deterministic mapper can recover the intended action uniquely. Randomize schema order separately. Hold argument values fixed across renders.

Compare original call strings and transformed descriptions on the same eligible requests. Report name correctness, argument correctness, validity, exact call match, wrong-action match and full task performance. Preserve dialogue and duplicate-request clusters. A small or ambiguous subset supports a diagnostic result only. Do not execute generated real-world actions.

### T4. Diagnose the loss of independent performance

Use both anchor students and BASE, FIRST, LAST, EQUAL, LOGGED, MIRROR and REDRAW where available. Compare policies **within** their training schedule. Evaluate at initialization and 10%, 25%, 50% and 100% of updates when checkpoints exist.

- Cross the original unaided request, two natural independent-solving requests, empty proposal fields, irrelevant proposals, identical good proposals and two incorrect proposals. Match system message and response format where possible. Vary the assistant prefix separately.
- Check the decoded continuation boundary, prompt slicing, EOS, chat role markers, thinking mode and truncation against raw token IDs and a second decoder. Compare answer-only parsing, marked-final parsing and echo-adjusted credit. Test whether echoes include the input or only the final question.
- At every checkpoint measure unaided success, assisted success, both-wrong recovery, echo rate, valid outputs, exact draft copies and directional preference. Include a general instruction-following sanity set with no proposal fields.
- If the collapse reproduces, run 0%, 5% and 20% independent-solving rehearsal with matched total tokens and a matched replacement control. Also test an adapter-disabled recovery and a fixed scale sweep. Report the trade-off with assisted performance. An improvement after removing the adapter does not locate the learned computation.

**Decision.** Distinguish decoding bugs, interface-specific elicitation failure and broad loss of measured independent performance. An accuracy collapse alone cannot establish erasure of latent ability. If only one architecture exhibits it, keep that boundary visible.

## 8. Wave 2 — Controlled learning experiments

### C1. Replicate the non-position result

Reproduce the Appendix O single-draft intervention on its own history. For each question with distinct passing solutions x and y, show each under each arbitrary tag A and B. In one history A keeps the draft and B receives the other correct answer. Reverse those meanings in the other history. Include the balanced-across-questions control and add an exact within-question neutral control by doubling each display and splitting its mass, with matched exposure in the directional arms.

Verify per-question, per-update frequency tables for (tag, draft), (tag, target) and (draft, target). The triple differs. Replicate the original schedule separately from the doubled design. Expand the original one-seed evaluation to paired seeds on both students. At test time assign both tags to the passing draft in separate trials, hold bodies and positions fixed, and counterbalance display order and actual author. Report the tag effect by orientation, tag vocabulary, solver and order. Include cases where neither draft is copied exactly.

Follow with a deployment comparison where the tag always identifies the same candidate source across the whole workload. Assigning the favorable tag to the winner uses the answer key and is only a diagnostic.

### C2. Make a rule invisible to global position checks

This is the highest-priority new controlled experiment. Use two neutral contexts X and Y that are each present for every training question. Present the same proposal pair under both orders in both contexts. Never describe what the context means. Randomize which literal token expresses X across paired blocks, keeping each mapping stable throughout one fit.

| Input for a distinct tie | History + | History − | Neutral |
|---|---|---|---|
| X with x, y | x twice | y twice | x and y |
| X with y, x | y twice | x twice | x and y |
| Y with x, y | y twice | x twice | x and y |
| Y with y, x | x twice | y twice | x and y |

Use all eight presentations in every arm. For sole winners every slot receives the winner. The marginal frequencies of context, displayed order and target identity, and all pairs of **these three variables**, match within each question. The first slot wins half the time overall on distinct ties. The C2 neutral control matches this aggregate first-slot rate while carrying no directional rule. The context-by-selected-position table intentionally differs. Do not claim that every conceivable pairwise audit passes.

Let D(h,c) be success with winner first minus success with winner last under history h and context c, measured on the same unseen conflicts. Predeclare the normalized interaction

```text
I = [D(+,X) - D(+,Y) - D(-,X) + D(-,Y)] / 4.
```

A perfect rule follower gives 100 pp. A fixed first-slot preference gives zero. Show all four D values, the context-averaged effects, I, and the distribution of complete reversals. A claim that the effect is hidden in a global statistic requires an equivalence interval within a prespecified tolerance for that statistic. A nonsignificant global test does not suffice.

**Controls.** Train on the same context markers with the mapping randomized independently by question. Test with the marker removed and with unseen task content. Rotate marker pairs matched for tokenizer length and check BASE preferences. Semantically unrelated unseen marker names carry no learned mapping, so failure to transfer to them is expected. Test paraphrases only for a separate meaningful-context experiment.

**What would be new.** The parity construction is closely related to Appendix P. Its value here comes from showing that a conventional positional audit can pass despite large conditional changes in actual correctness, under ordinary mixed supervision. Count C1 and C2 as related evidence. A third vocabulary alone is not a third independent mechanism.

### C3. Put source identity and position in conflict

Assign two visible source tags independently of true solver and position. On every tie enumerate body order and source-tag assignment. Compare policies preferring first, last, A and B. Give equal mass to each order and assignment. Every proposal receives equal total weight per question. For a neutral arm duplicate slots in **all** histories and divide credit uniformly. With a real source name in a later study, distinguish reputation effects from the arbitrary-tag result.

In a second block mix the position and source rules across randomized question groups at 25%, 50% and 75% position weight. On half of the crossed displays the rules agree. Report effective disagreement exposure. At test, fully cross winner position, winner tag and actual winning solver. Measure the two marginal effects, their interaction and performance specifically where the cues disagree. Compare a model predicting additive cue effects from the pure arms with a held-out mixture. This is optional if C1 or C2 fails its controls.

### D1. Separate signal strength from the prevalence of ties

For two distinct proposals let t be the fraction of retained **distinct** pairs with two passing candidates, and p the probability of selecting the first on such a tie. Let Z be +1 for a first-position target and −1 for a second-position target. Under balanced presentation of sole winners,

```text
E[Z] = t (2p - 1).
```

Use the realized, loss-weighted frequencies and disclose the mass of exact duplicates. If sole-winner order is imbalanced, add its empirical contribution. This equation describes the collector. It does not predict a student's accuracy by itself.

**Fixed-corpus screen.** Keep every four-slot block from R2. Assign each distinct tie to FIRST, EQUAL or LAST by a seeded, stratified ordering of questions. For p ≥ 0.5, make fraction 2p−1 directional FIRST and the rest EQUAL. Mirror the exact same questions for p < 0.5. Thus 10% directional FIRST among ties gives p ≈ 0.55. Record the exact integer allocation. With 703 eligible SQL ties this is about 70 directional questions. All target counts and sole-winner prompts stay fixed.

- Screen p = 0, 0.25, 0.50, 0.75, 1.00. Reuse matched endpoints only when the full optimization schedule is identical.
- Test the scientifically important weak pair p = 0.45 versus 0.55 with a neutral control. If the audit provides a different real dose, register that pair instead before confirmatory training. Add 0.475/0.525 only if powered.
- Stratify by database, token-length difference, content divergence and independent difficulty. Use nested allocations within a block and rotate the random ordering across blocks. Cross allocation draws with at least a subset of optimizer seeds to separate which examples carry the convention from optimization noise.

**Different intervention, same aggregate p.** At p = 0.55 compare 10% FIRST + 90% EQUAL against 55% FIRST + 45% LAST. A third option gives each tie a 0.55/0.45 split via loss weights on the EQUAL slots. For each order, assign the first-target example weight 1.10 and the last-target example 0.90. Keep total response mass per prompt and per answer fixed across both orders. Verify normalization in the actual trainer. These interventions change concentration or conflict within questions. They need not train equivalent predictors.

A literal 55/45 frequency per order within one tie would need 20 presentations of each order. If tested, repeat **all** comparators equally, hold optimization schedule explicit, and report separately. Weighted targets and repeated examples can produce different updates.

### D2. Vary natural ambiguity separately

Changing how many ties carry a convention leaves t fixed. To vary t itself, construct matched pools of real distinct ties and unique winners. For each feasible t in 0.10, 0.20, 0.50 and 1.00, hold retained question count, update count and approximate token and difficulty distributions fixed. Sample without replacement within a fit. Keep each question’s assignment block intact. Report any common-support restriction and smaller effective dataset size.

Compare matched-signal pairs (t, p) = (0.10, 1.00), (0.20, 0.75), (0.50, 0.60) and (1.00, 0.55), all with nominal signal 0.10. Mirror each direction within its pool. Differences between pools can still reflect composition. Only the within-pool assignments have the original exact causal guarantee. The all-ties condition is a stress test.

### D3. Measure competing supervision and persistence

Hold a fixed core of directional examples. Add single-winner corrections, unrelated instruction examples or unaided solving. Run two designs on a small subset. One replaces a matched neutral filler at fixed total tokens. The other appends clean updates to the same checkpoint with a matched continuation control and identical learning-rate schedule. Track whether the behavior emerges, plateaus, reverses or decays. Log exposure in optimizer steps, informative questions and supervised tokens. Keep early stopping independent of the test outcome.

### D4. Identify which ties matter

Compare case-only, formatting-only, structurally different but strongly verified programs, and different worked derivations with equal final answers. Use style normalization only when the transformed versions still pass. Prefer paired transformations on the **same** questions. Report token edit distance, first divergent token, shared prefix, structural distance where available, target length and verifier stability. Match or stratify before training. Preserve Table 13 as a narrow-transfer control.

Fit a simple predictor from development conditions using signed signal alone. Compare with models that add divergence, concentration and BASE competence. Hold out entire intervention cells to prevent leakage across questions within the same treatment. For claims of amplification, compare like quantities such as a model's excess first-choice frequency on randomized displays against the training excess. Dividing a conflict accuracy contrast by a training frequency mixes different outcomes.

**Wave 2 gate.** Select the next confirmatory hypothesis by a written rule based on feasibility, relevance and precision. Lock the weak dose even if the pilot is small. Report all screened cells. If only strong doses work, quantify the smallest resolvable effect at the observed natural dose.

## 9. Wave 3 — Operational evaluation

### P1. Define a system someone could run

The preferred experiment uses the audited workflow with its actual candidate counts, target format, population and selection behavior. When that is unavailable, implement the following transparent reference system. It creates a plausible use case under controlled conditions and provides a fallback for every paper claim except historical prevalence.

**Reference workload.** A team has verified training questions but receives new questions without answer keys. It stores two precomputed solver outputs per request and trains a smaller reader to write a final response. During collection it checks in a shuffled order and stops at the first pass. Both outputs are retained. At inference there is no reference verifier. The deployer may know generator identity, validity and arrival time. This setup applies only when alternative drafts are already available. A system that stops generation at the first success would pay extra to retain unseen alternatives.

1. Use Spider training for the SQL replication. For a fresh numerical service, collect free-response numerical TabMWP training examples with a predeclared parser and eligibility rule. Use train/dev for calibration. Preserve the reserved test split for Wave 4. Collect failed and partial requests as well as retained ones.
2. Freeze two generator recipes, sample and log candidates before filtering, store true order and checking order separately, and keep generator settings fixed across arms. Use at least one independent candidate redraw with new sampling randomness. Identical greedy runs do not constitute independent pools.
3. In a replay, allow the collector to see only grades it would have requested. Full offline grading may be used for diagnosis. Report actual audit cost separately from simulated production calls. Run a smaller prospective collection that actually stops verifying to validate replay assumptions.
4. Train one example per retained question using the fixed selected answer. Compare the policies below. Log every candidate, verifier call, skip, target, display and fallback reason. For the native public recipe preserve its original target format in the fidelity arm.
5. Evaluate every enrolled request, including no-winner, missing, invalid and overflow cases. Use the same candidate pool for all compared systems within a block. Recompute with an independent pool. Count invalid generations as failures in primary accuracy and expose the error breakdown.

| Training arm | Only intended change | Purpose |
|---|---|---|
| ORIGINAL or LOGGED | Original recipe, or actual checking order | Reference behavior |
| MIRROR | Reverse checking display after selection | Directional diagnostic. For K > 2, reverse the whole list |
| REDRAW | Fresh independent display permutation after selecting the target | One-example intervention |
| Uniform verified winner | Check all and sample a passing target without using display | Higher-verification alternative. Changes target identity in individual draws |
| EQUAL | Balance credit exactly within each tie and order | Controlled reference with a different exposure budget |
| Swap augmentation | Show both orders with the same selected answer | Strong familiar baseline motivated by [JudgeLM](https://arxiv.org/abs/2310.17631). Report full and compute-matched schedules |

For a uniform original shuffle and fixed pass set, first success chooses each passing **index** uniformly. REDRAW then has the same joint distribution of chosen index and display as independent uniform passing-index selection plus uniform display. This is a useful implementation check. Duplicate strings, nonuniform ordering and grade-dependent costs need separate accounting. Do not claim a new statistical advantage over that equivalent baseline.

### How to isolate selection from the other things a pipeline changes

Include four neighboring comparisons in the run registry. Each has its own unit of control.

| Comparison | Hold fixed | What a difference identifies |
|---|---|---|
| Matched FIRST versus LAST | Prompt slots, complete target counts, all single-winner supervision, updates | Assignment on distinct ties under the paired protocol |
| LOGGED versus REDRAW | Every selected target, raw list and eligibility, one display per question | Effect of independently drawing presentation order throughout the log |
| REDRAW on ties only versus REDRAW on sole winners only | Precomputed grades and the random draws in a common four-arm design including neither and both | Whether the operational repair acts chiefly through ties or generic order augmentation. Requires full grades for diagnosis |
| Faithful teacher targets versus simplified selection targets | Same eligible questions and candidate pools | Sensitivity to changing the training objective. This is a separate comparison from a recipe-preserving repair |

In the third comparison, all four arms use the same per-question random redraw wherever enabled. Estimate the interaction as the change from enabling both minus the two single changes relative to neither. Repeat with an equal number of randomly selected eligible redraws in each stratum if one stratum is much larger. A successful offline diagnostic does not establish that an early-stopping collector can identify ties without more verification.

### P2. Make deployment order independent of the gold answer

Choose one ordinary policy and one credible shift before looking at held-out student performance. A concrete default is the current fixed generator order and the same API after a documented solver-priority change. If no such change is documented, label reversal a stress test. For a measured workflow, use the recorded policy mix as primary.

| Scenario | Implementation | Interpretation |
|---|---|---|
| Ordinary service | Fixed configured order or logged production order | Whole-workload performance |
| Scheduler change | Replay measured completion order under a defined workload, with ties resolved by stable ID | Operational shift only if times and concurrency are measured |
| Generator update | Replace one solver with a preselected new checkpoint while holding the request set fixed | Separate a quality shift from an order shift by evaluating both orders before and after |
| Exchangeable display | Random fixed order per request with independent random stream | Average service under random ordering |
| Reversed ordering | Invert a fixed order on every question | Sensitivity to a plausible policy or a labeled stress test |
| Winner always first or last | Use gold outcomes only in analysis | Diagnostic upper contrast, never a deployment estimate |

**Inference baselines.** Compare each solver alone, BASE with drafts, BASE unaided, the strongest development-selected fixed source, a deterministic validity fallback, and a selector trained directly to predict a candidate ID with random IDs. For SQL return the preferred source unless only its partner executes. For numerical tasks use a parsable-answer fallback. For K > 2 add majority vote with a frozen tie rule. Include test-time order ensembling with an explicit resolution rule and its additional cost. Use an oracle with access to grades only to quantify available headroom. A synthesizer can solve cases outside that headroom.

### P3. What counts as practical?

Report differences against ORIGINAL **and** the strongest deployable simple baseline chosen on development data. A method can improve its own training pipeline while remaining a poor deployment choice. In Table 14 the simple SQL fallback already solves 44.4% of BIRD under both orders, versus 39.9% for Qwen EQUAL. This is a real hurdle.

Use the following illustrative service contract until an actual workload owner supplies tolerances. Choose the primary metric and margins before confirmation. All changes are in pp, calculated as repaired minus original unless indicated.

| Decision | Proposed default for a practical recommendation |
|---|---|
| Material improvement | Under the prespecified operational shift, full-workload point gain ≥ 2 pp and adjusted lower confidence bound > 0. A claim of *at least* 2 pp requires the lower bound itself to clear 2 |
| Ordinary accuracy | One-sided lower bound above −1 pp for ordinary full-workload accuracy. Crossing zero is not evidence of equivalence |
| Reliability | Report changes in success under both displays, worst fixed-order accuracy, harmful flips, unparsable answers and both-wrong recovery. If reliability is primary, set its threshold before the run |
| Independent use | For a general assistant, require a lower bound above −2 pp on unaided accuracy and inspect echoes. A dedicated selector may have no unaided service role. Still disclose the result |
| Cost | For the single-presentation repair require equal candidate generation and verifier-call counts, no additional inference pass, and measure training tokens, GPU-hours and p50/p95 latency. Use a provisional +5% wall-cost ceiling under matched hardware |
| Adoption | Compare net workload benefit and resource use with the best simple alternative. If it dominates at lower cost, recommend the simple alternative and retain the training result as a diagnosis |

At 10,000 requests, 2 pp corresponds to 200 additional successes if the measured distribution applies. Compare error severity when mistakes have asymmetric cost. Show paired changes per 10,000, calls/request, tokens/request, accelerator-seconds/request and costs per added success. Avoid dividing by an uncertain or negative gain. Separate one-time collection and training from recurring inference.

If deployment shares are unknown, report a sensitivity analysis. With change g0 under the ordinary policy and g1 under the shifted policy, the expected change at shift fraction w is `(1-w)g0 + w g1`. Solve for the break-even w when it lies in [0,1], propagate paired uncertainty and display the two endpoints. Report how the recommendation changes under credible shares. Do not optimize w against the test data.

**Outcome language.** A small directional effect with better joint success supports robustness. A precise ordinary-performance trade-off supports a conditional recommendation. Wide intervals mean unresolved practical value. A strong system claim needs the operating metric and guardrails together.

## 10. Wave 4 — Joint holdout and prediction

### H1. Run a confirmation that development decisions cannot change

Reserve two tests with distinct purposes. Use a fresh, verifier-backed transformed task family for the controlled rule, and a new external candidate pair on a locked workload for practical transfer. Report them separately.

**Concrete default for the external test.** Take the original frozen Spider-trained students, with no TabMWP training, and the reserved Phi-4/Llama pair on unused numerical TabMWP test questions. This is simultaneous dataset and solver transfer. If the development pilot shows that SQL→tabular math is outside competence, register **before test access** a more defensible math-trained history and state that it tests a different transfer. Compare with the separately trained TabMWP service in P1, which tests in-domain deployment on the same requests. These are correlated analyses. The existing SQL forecast has no established cross-domain calibration.

1. Commit a manifest with all model, data, template, scorer and analysis revisions, exclusion rules, sample-size logic, ordered hypotheses, margins, failure policy and secondary panels. Timestamp the commit outside the running job.
2. Generate the reserved solver pair. Freeze all outputs, grades, conflicts and coverage. The forecasting stage may read these solver scores **only** where declared. A fresh candidate set cannot be selected for a favorable gap.
3. Commit predictions, including predicted direction, magnitude, uncertainty and expected failure conditions. Explicitly distinguish pre-generation hypotheses from predictions conditional on new solver grades.
4. Evaluate all locked student arms once, using a process that cannot update the manifest. Run a blind rerun of the analysis from saved grades. Record missing runs, timeouts, every deviation and the original predictions before interpreting results.
5. If conflicts are underpowered, use a registered extension based solely on eligibility counts or report the interval. Do not search for another model pair after inspecting performance. A repaired scoring bug requires rescoring all affected arms and preserving the first result.

### H2. Make the prediction contribution earn its scope

Separate two predictions. One maps training composition to learned preference (D4). The other maps an estimated preference plus new solver grades to a full-benchmark interaction (Section 5 of the manuscript).

For a designated solver A, define G as its accuracy minus B's on all questions. Define H as half the change in FIRST-minus-LAST accuracy when moving A from last to first across the workload. Use proportions internally. For the second prediction test `H_hat = lambda * G`. Estimate lambda from the locked calibration set, and retain the original SQL slopes as a reference. A zero gap can still leave a residual when student responses to the two winners differ.

**Required competitors** — zero, perfect copying, previous H, one pooled slope, a student-specific slope and a calibrated shrinkage model. If calibration data support it, add separate sensitivities for A-only and B-only winners and an estimate for nonconflicts. Use only features available at forecast time. Penalize model flexibility via held-out *pairs and datasets*, not random splits of the same cells.

A useful existing check is that averaging the two predicted H values within each of the four solver-pair-by-dataset settings in the first eight rows of Table 19 gives roughly 2.04 pp MAE versus the reported 1.29. On the last four rows, pooling produces about the same 0.54 pp MAE as student-specific predictions. Each original prediction is below its own observation and the pooled prediction is below each observation for that dataset. Averaging the two predictions therefore preserves the sum of absolute errors. Recompute from unrounded records. This comparison motivates testing whether personalization really adds value.

Report cell predictions, signed residuals, MAE, paired MAE differences and prediction-interval coverage. For independent replications resample calibration and evaluation populations separately, preserving shared questions, databases, students and seeds. Also show conditional intervals for genuinely locked calibrations. Decompose error into slope shift, winner asymmetry and nonconflict contribution. Keep a failed forecast visible. One new dataset supports a case study. For a general forecasting claim, plan additional independent dataset and solver blocks.

## 11. Wave 5 — Selective extensions

### X1. More candidates and more inference compute

Enter if the audit finds a multi-candidate workload or P1 shows meaningful shift sensitivity. Precompute a nested pool of K = 2, 4 and 8 distinct proposals per request where feasible. Add K = 16 only after a context and cost audit. Keep a raw-pool analysis that retains duplicates and generation failures. Randomize a global ordering before taking prefixes. Treat prefixes of one problem as paired.

With K distinct candidate indices, m > 0 passing, and uniform random checking without replacement, the first passing rank R obeys

```text
P(R = r | K,m) = choose(K-r,m-1) / choose(K,m)
E[R | K,m]     = (K+1)/(m+1)
```

The formula follows by choosing the m passing positions uniformly and counting sets whose minimum is r. After independent display redraw, expected displayed rank is (K+1)/2. The verification cost remains governed by the checking order. This alone predicts no student failure.

- **Inference-only experiment.** Freeze the same student and vary K at test time. Rotate each body through each slot in a balanced subset. Use random permutations for the remaining items and a fixed request-level weighting. Separate list-length generalization from learned preference.
- **Training experiment.** Vary training K, hold evaluation K fixed, and include a cross of train K × evaluation K for the two most informative points. Compare LOGGED, REDRAW and uniform passing. Run a fixed-question budget and a fixed-token budget separately.
- **Outputs.** Plot fraction with any passing candidate, success conditional on availability, unconditional end-to-end success, recovery if none pass, invalid output, rank of selected candidate and total cost. For index selectors count selecting any passing item as correct. For generators track new solutions separately.
- **Falsifier.** More chances to include a correct answer can easily improve total accuracy despite stronger positional concentration. A claim of wasted inference compute requires a paired difference in gain from increasing K across collectors, with uncertainty, identical candidate prefixes and comparable resources.

### X2. Test the mechanism only where it distinguishes predictions

Compare adapter ranks 8 and 32 and a feasible full fine-tune on a small competent student for one effect. Keep training mass and data fixed and permit equal development tuning budgets. Contrast greedy decoding, candidate ranking by length-normalized sequence likelihood and a fixed sampled-decoding panel. Track when copying, signed preference and task success diverge. Compare the effect of masking candidate labels versus preserving their length with neutral tokens.

A useful mechanistic study should predict a held-out behavior or break one explanation while preserving another. Correlations from attention maps or a successful linear probe alone do not establish causal mediation. If the compute trade-off is binding, prioritize fresh collection blocks over this extension.

### X3. Claims about interactive agents

Enter only if the intended claim concerns decisions that affect future observations. The existing ALFWorld and WebShop source pilots provide limited evidence. Check that two actions at the same decision state can lead to success and that the recommendation is visible in both histories. Count distinct informative states and report trajectory duplication separately.

Randomize the advice convention within matched training states. At test, first compare responses from cloned states with paired environment randomness. Then roll out full episodes from the start under a deployable advice policy, keeping action and model-call budgets equal. Measure first-action changes, recovery, extra steps, invalid actions and complete goal success. Resample by room or goal family and training seed. Use simulators only. A first-action effect without a task-level consequence supports a local finding. If informative states are too sparse to power the claim, stop.

## 12. Measurement and inference

### Contracts for the primary outcomes

Store outcomes at the request, candidate pool, training block, fit and display level. Aggregate repeated displays within the request before resampling. Use proportions for calculations and multiply differences by 100 exactly once for pp.

| Quantity | Definition | Population |
|---|---|---|
| D(j) | Mean of correct-with-winner-first minus correct-with-winner-last for fit j | Frozen unique-winner conflicts |
| Priority effect | [D(FIRST) − D(LAST)] / 2 | Same conflicts and paired training blocks |
| Reversal | D(FIRST) and D(LAST) have opposite signs. For a directional claim test both component signs | Same conflict population |
| Conditional rule | Four-cell interaction I in C2 with both marker orientations | Matched conflicts, equal context weights |
| Mean accuracy | Mean of the two fixed-order accuracies, or expectation under a declared policy mix | All requests |
| Worse fixed order | Minimum of the two whole-set accuracies within each fit | All requests. Recompute minimum in each resample |
| Both-order success | Mean of the product of binary success in both orders | All requests |
| Harmful flip | Success under reference order and failure under changed order | Display directions named explicitly. Report converse separately |
| Reduction in absolute preference | Absolute D for LOGGED minus absolute D for REDRAW, computed within each paired fit | Common conflicts. Take absolute values before averaging seeds |
| Recovery | Success with zero passing proposals | All such requests and a separate both-usable subset |
| Unassisted loss | BASE unaided success minus trained unaided success | Same questions and matched unaided rendering |

For binary successes in two orders, joint success equals average accuracy minus half the correctness-switch rate. Use this as a unit test. Report the fraction passing in neither, one or both orders, and the paired 3×3 reversal counts. A positive priority effect need not imply a preference reversal. A neutral signed average can hide large individual switches.

Count missing drafts separately from malformed answers. Every enrolled workload request remains in the aggregate. Evaluate the actual fallback on missing candidates. If no fallback exists, score failure. Keep an additional common-support analysis for complete candidates. Record the contribution of zero-, one- and multiple-winner strata to the full accuracy change using full-set denominators.

### Grading robustness

- **SQL.** Preserve original execution checks, strict column/multiplicity/order grading, executable-loser subset, clock and reference failures, row perturbations and a second suite where covered. Report both rescoring on fixed original conflicts and rebuilding conflicts. To assess training-label robustness, refit on a stricter verified tie pool with a size- and difficulty-matched original-grade control. Fixed-prediction rescoring cannot answer this question.
- **Math.** Preserve original last-number and strict marked-line parsers, units, exact rational arithmetic and explicitly allowed tolerances. For symbolic tasks consider [Math-Verify](https://github.com/huggingface/Math-Verify) with pinned extraction config and timeouts. Validate on manually checked edge cases before use. Distinguish numeric correctness from derivation quality.
- **Tools.** Separate parseability, tool name, complete arguments, schema compliance and allowed argument equivalences. Make test grading deterministic. Keep failed responses in primary denominators. Analyze mutually parseable candidate sets fixed before student evaluation.
- **Generated code, if used.** Execute only in isolated, disposable environments without network, credentials or writable host mounts. Bound resources and record timeout behavior. Never use evaluation-only tests for generating or selecting the training data.
- **Human checks.** Sample tied candidates, verifier disagreements, transformed tasks and parser rejects. Blind raters to treatment and model identity. Freeze the rubric, record independent decisions and adjudication, report raw agreement and chance-adjusted agreement when meaningful. Keep random and error-enriched estimates separate. Follow applicable review and data-use requirements.

### Statistical design to freeze before confirmation

1. **Name the estimand and unit.** Distinguish a fixed benchmark and frozen solver pool from new requests, new databases, new training seeds and new solver populations. State the target of each interval. Do not count prompts, swaps, checkpoints or question–seed rows as independent questions.
2. **Block randomness deliberately.** Use separate streams for candidate sampling, tie assignment, display, training initialization, data order, decoding and environment. Pair streams across interventions where meaningful. Share pool draws across compared arms. Vary collection and training separately in a crossed subset. A seed changing everything at once identifies combined variability only.
3. **Plan for precision.** From development outcomes estimate per-item paired differences, seed dispersion and cluster variation. Simulate the exact planned design including filtering, repeated templates, crossed pools, seeds and multiplicity. Evaluate coverage and power under null, minimum useful effect and plausible heterogeneity. Target at least 80% power for a specified alternative, preferably 90% for the operational endpoint. State the effect that remains detectable at the available budget.
4. **Use realistic counts.** For two paired binary outcomes with discordance q and difference d, an independent-item rough standard error is `sqrt((q - d²)/n)`. With q = 0.10, roughly 3,842 independent items are needed for a two-sided 95% half-width near 1 pp at d ≈ 0. This is a precision illustration, not a power calculation for a clustered interaction. With 42 or 87 arithmetic conflicts, a small-effect equivalence claim is implausible without more data.
5. **Estimate paired uncertainty.** For comparability use 10,000 or more paired resamples. Sample databases for SQL, parent tables for tabular math, repeated problem families for generated tasks, normalized requests or dialogues for calls, and rooms or goal groups for episodes. Cross with resampled paired seeds and independently collected pools if genuinely crossed. For nested designs resample within each parent. Preserve model and treatment pairing throughout. Retain problem-weighted performance and show cluster-weighted sensitivity.
6. **Respect few clusters.** With 8 or 11 databases and only three seeds, bootstrap intervals may be unstable. Show every seed and database, leave-one-cluster-out and leave-one-seed-out estimates, influence of the largest cluster and a fixed-benchmark analysis. Compare a suitable small-sample cluster method or design-based randomization test where the assignment permits it. A randomization test must permute the actual randomized unit. Do not flip individual test examples to simulate independently randomized training histories.
7. **Test the right claim.** Compare transfer directly via paired interactions. For noninferiority require the one-sided lower bound to beat the locked loss margin. For equivalence require both one-sided tests to pass at the chosen level. An estimate compatible with benefit and meaningful harm is inconclusive. Report raw and adjusted tests and compatible bounds.
8. **Control multiplicity and selection.** Register a small primary family, for example C2 interaction, T2 correct downstream effect, D1 weak-dose effect and P2 shifted-workload gain. Specify whether each requires both students or a prespecified weighted average. If both are required, use a conjunction test with the larger component p-value and show both estimates. Apply Holm control at familywise 0.05 across primary claims, or freeze a fixed testing order. Include required noninferiority components in the adoption decision. Label other panels exploratory. No post hoc promotion of favorable subgroups.
9. **Preserve failed runs.** Predefine retryable infrastructure errors. Keep timeouts, invalid completions, refusals and unscorable output categories. Reconcile excluded observations by arm. A trial rejected for a broken renderer must be rerun for every affected arm. Retain a provenance record.

### Failure patterns and decisions

| Observation | Action |
|---|---|
| New wrapper removes effect and control competence is high | Report transfer limited by representation. Quantify attenuation against the original |
| Correctness shifts only through invalid outputs | Claim a format or compliance effect. Inspect decoding and repeat T2 |
| Source effect tracks one literal tag regardless of training mapping | Diagnose base token preference. Require counterbalanced mapping before attributing learning |
| Strong conditional effect, weak global effect with wide intervals | Report conditional evidence. Withhold the global equivalence claim |
| Low-dose result is null but imprecise | Add independent units using the frozen plan or report detectable effects. Avoid claiming a threshold |
| Public audit finds no actionable convention | Publish audit coverage and bounds. Run the operational fallback as a new workflow |
| REDRAW helps conflicts but harms ordinary traffic or unaided solving | Publish the trade-off and restrict the use case. Evaluate rehearsal separately |
| A simple fallback wins at lower cost | Recommend it for that workload. Keep the counterfactual result as evidence about supervision |
| Forecast loses to pooled slopes | Remove personalization claims. Report failed cells and the cheaper predictor |
| Results depend on one model, seed or database | Restrict scope and collect independent replications before generalizing |

## 13. Engineering and release

### Minimum experiment interface

These are proposed contracts. Map them to the repository's existing runner, registry and storage. Keep the document portable. Treat the committed plan separately from mutable run outputs.

| Record | Required fields |
|---|---|
| Study | study ID, claim, phase, owner, freeze commit, allowed data, decision rule, budget, deviations |
| Request | stable problem ID, source revision and split, parent cluster, contamination flags, eligibility, exclusion reason |
| Candidate | request ID, pool ID, immutable candidate ID, generator and revision, decoding configuration, content pointer, independent grades, validity, lengths, source and timing |
| Collection | checking permutation, available grades, stop reason, selected semantic ID, display permutation, remapping, treatment, cost |
| Training slot | run ID, paired block, question, context, source mapping, optimizer step, microbatch, token and mask digests, weights, supervised length |
| Fit | base and tokenizer revisions, initialization and final adapter digests, optimizer, renderer, seed streams, checkpoint, environment and resource use |
| Evaluation | request, fit, pool, display, candidate IDs, wrapper, decoding replicate, output pointer, parse state, each grade, match class, latency and cost |
| Analysis | input digests, estimand, population, cluster unit, seed/pool design, point estimate, uncertainty, multiplicity family, rerun command |

Keep analysis-only fields such as winner identity, verifier grades and original solver names out of the rendered input unless explicitly manipulated. Cache keys must include model and adapter revision, the complete rendered prompt, decoding mode and seed. Never cache by question alone.

### Example study manifest

This example defines a development screen. Replace placeholders and add local launch settings in the actual registry. A validation step should prohibit unresolved revisions, overlapping holdout IDs or absent decision rules in a confirmatory run.

```yaml
study: D1_weak_spider
phase: development
claim: directional_supervision_on_distinct_ties
source_manifest: PIN_BEFORE_LAUNCH
student: allenai/Olmo-3-7B-Instruct
student_revision: PIN_BEFORE_LAUNCH
reference_schedule: spider_paired_741_updates
paired_seeds: [119301, 119302, 119303]
assignment:
  unit: question
  eligible: distinct_double_pass
  stratify_by: [database, length_gap_bin, divergence_bin]
  shared_subset_across_arms: true
  directional_question_count: 70
  other_ties: equal
  active_arms: [first, equal, last]
  presentations_per_question: 4
  paired_question_order: true
evaluation:
  populations: [spider_dev_all, spider_dev_conflicts]
  displays: [olmo_first, qwen_first]
  primary: half_difference_in_winner_first_advantage
  cluster: database
  keep_invalid: true
  paired_resamples: 10000
decision: estimate_precision_and_validate_invariants_only
```

With 70 of 703 ties directional and the remainder EQUAL, the realized first-choice frequency among ties is approximately 0.5498 or 0.4502. Audit the exact count after stratified rounding. Keep this development screen separate from the confirmation manifest.

### First implementation queue

- [ ] **R1** Inventory every recoverable adapter, prompt, candidate pool and grade file. Assign one of exact replay, analysis-only or fresh replication to each panel.
- [ ] **R2/R3** Add toy fixtures, token-level balance checks, signed-metric tests and a second aggregation path. Make them part of continuous integration.
- [ ] **A1** Sample and parse the public workflow. Produce a per-stage count table with examples of rejected mappings and a decision on whether supervision can be preserved.
- [ ] **T1/T4** Run existing fits through wrapper and echo diagnostics before new large training runs.
- [ ] **T2** Build the transformed-output generator with two reference implementations. Review edge cases. Freeze development and unseen operation families.
- [ ] **C1/C2** Generate the matched blocks, assert every claimed marginal and test the conditional metric with exact dummy agents.
- [ ] **D1** Time one screen, calculate feasible paired blocks and preallocate independent confirmation compute. Run D2–D4 selectively.
- [ ] **P1** Choose the documented public route or the explicit fallback. Freeze the deployment policies, strong baselines, cost ledger and guardrails.
- [ ] **H1** Register the primary claims and power analysis. Seal predictions and reserved evaluations before loading test responses.
- [ ] **Release** Recreate all primary estimates in a clean environment from saved records. Reproduce at least one small paired training run end to end.

### What an independent group should be able to verify

1. Obtain the exact permitted public inputs or regenerate them with versioned acquisition and selection scripts. Recover candidate identity, order, grades, assignments and denominators. Content digests establish identity but cannot regenerate missing text.
2. Run an inexpensive CPU fixture suite demonstrating every claimed balance property, the parity interaction, conditional scoring, grader edge cases, exclusion rules and the paired estimator.
3. Recreate main numbers from per-request outcomes without GPU training. Independently regrade a permitted sample from raw outputs. Separate those capabilities in the release notes.
4. Refit one reference intervention with published prompts, training configuration, environment lock, model revisions and evaluation commands. Record expected variation across hardware.
5. Inspect prospective commitments, complete run index, failed hypotheses, retries and cost. Protect private requests, restrict sensitive logs and redistribute content or weights only where allowed. Provide synthetic fixtures and reconstruction instructions for restricted assets.

### Final technical review

A strong result should survive three readings. A skeptical methods reviewer should be able to identify the exact randomized or controlled change and reconstruct its uncertainty. An NLP researcher should be able to state what transfers beyond the original interface and where it stops. A practitioner should be able to decide whether to change a pipeline, what the change costs, and which failure cases still need monitoring.

The most valuable next result is the one that changes one of those judgments. Once an experiment no longer distinguishes plausible explanations or changes a decision, stop adding variants.

