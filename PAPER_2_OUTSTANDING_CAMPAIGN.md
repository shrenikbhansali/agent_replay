# Can a stable leaderboard choose the wrong reward model?

**Paper 2 campaign, v1 · 31 December 2026 · independent branch acl-v4-ranking.** [Ledger](PAPER_2_LEDGER.md) · [Starting instructions](PAPER_2_CODEX_HANDOFF.md) · [Reviewed baseline](paper/extensions/ranking.pdf) · [Analysis notes](rank2/theory.md) · [Prior art](rank2/literature.md) · [Source screen](rank2/archive_screen.md)

## Executive assessment

The strongest existing result is constructive and sharp. The weakest inference would be to infer a large loss in deployment from a leaderboard changing. On the score archive underlying the paper, the original winner usually survives random pairing. A newer field eliminates even the conspicuous IFEval switch effect in the same simulation. We should publish that negative result. The useful question concerns whether the model an evaluation keeps choosing is the one a lab should use.

Three experiments speak to different parts of that question.

1. **Fix the scores, change who meets.** How many rankings are possible, and how likely are they? Retain the 13! certificate and its conditioning.
2. **Fix the reports, change what they omit.** Give a decision maker all aggregate scores for every balanced matching. What deployment outcomes do those numbers certify? Establish sharp utility intervals, explicit witnesses, the resulting minimax choice and a minimal reporting repair. This is a question about the information in a published statistic. The evaluator with raw scores can evaluate the target directly.
3. **Fix the cost, change what is measured.** Can a pilot predict where pairwise evaluation is adequate, where one should sample more prompts, and where one should score a larger list? Does acting on it improve a decision on separate prompts? Compare directly to strong low-cost proxies and direct evaluation. A useful result could be a reliable limit on the regrets and costs involved.

## Evidence inventory and decisions

| Study | Conclusion supported by the record | Limit or decision |
|---|---|---|
| [GPQA verification](rank2/evidence/gpqa_replay.json) | All 13! orders in one PPE supplemental metric, gap 128/2560, sharp. Strict released runner-up loss for the leader 1.4084352 × 10⁻⁶ under independent uniform row draws, any strict loss ≤1.5130208 × 10⁻⁶. | Hold fixed the 512 rows, five passing occurrences, within-side failures, multiplicities and archived right-wins-ties rule. This is a conditional law and a score-aware construction. Neither estimates the release mechanism. |
| [Exact joint scores](results/v4/matching/swap/incumbents/) | Every one of 720 orders of six Qwen3, OLMo, Mistral and Granite judges at fixed 13 reference totals on both GPQA and IFEval. Full reconstruction of both objectives, all 2,880 files, from cached grids. | Conditional on measured grids. The numerical replay retains all 720 full orders on GPQA if every gap is protected and only 13 when the lead is protected. A changed instruction retains 4 full orders on the former. [Record](results/v4/matching/swap/repeat/). |
| [Original model selection](paper/extensions/crossfit.json), [prompt bootstrap](reviews/v4/extensions/prompt-control.json) | IFEval 25.590% model switches, 6.909% test grade disagreement. Prompt resampling at fixed pairs 61.779% and 16.908%. Mean 64.448% with random opponents, 64.771% averaged. Direct 63.057%. GPQA 2.805% and 0.951%, three other tasks zero observed pairing switches. | Checks from raw archive exactly match saved fold outputs. Separate experiments, overlapping folds and shared files. The two random labs have equal mean by design. Direct uses more scores. |
| [Expanded-field check](rank2/evidence/ppe_dev.json) | In the 16-model field Skywork V2 Llama 3.1 8B 40M wins on every file in every fold on all five tasks. 13-model IFEval switch Monte Carlo SE 0.555 pp, grade SE 0.152 pp. | Development only. SE conditions on partitions and resamples files as a unit across all folds. Zero observations give no universal guarantee. |
| [Fresh endpoints and joint judges](paper/every-ranking/joint.tex) | A second pass with different opponents reduces scalar variance and increases variance on all 15 joint contrasts on both task averages. The safety subset goes the other way. | The two-read covariance theorem does not transfer by analogy to different deployment decisions. Crossing all pairs is free only after scalar scoring. |
| [Alternate drafts](paper/matching/README.md) | Dependence at fixed row laws can make the GPQA runner-up very likely to win with score access. Shared shuffles in the released best-of-K procedure never changed the winner in the earlier comparison. | Preserve these boundaries. Omit the retrospective four-model budget reversal from the main argument. Do not merge unrelated option-order or writer experiments. |
| [New balanced diagnostic](rank2/evidence/ppe_dev.json) | On five PPE panels with distinct responses and 5+5 grades, every pooled matching report together is compatible with each deployment ordering of 16 models. | Different sublists and different observer. Strict ranks made with common random priority. Excludes errors and repeats across prompts, one generator per prompt. Need sensitivity, independent check and external panels. |

## Reviews, novelty and scientific bar

Both [prior readers](reviews/v4/extensions/README.md) prefer the expanded version. Codex (4/5) wants executable certificates, expanded fields, winner-pair attribution and Monte Carlo uncertainty. Claude (3.5/5) highlights the narrow score-access story, prompt noise, weak novelty in the budget example and risk of treating disagreement as a loss. The [earlier correspondence](reviews/v4/matching/) already covers alternative couplings, pairwise controls and prompt law. Moving to a more elaborate optimizer would leave the central objection intact.

Independent prospective critiques [Claude Opus 5.5 High](reviews/rank2/strategy-v1/claude.md) and [Codex High](reviews/rank2/strategy-v1/codex.md) both challenge the sufficiency of the proof alone. Neither read a new manuscript. Claude emphasizes prospective, held-out deployment gains, shrinkage and bias versus sampling noise. Codex suggests the converse for all K, query lower bounds, fixed-cost racing, and primary paired policy utility rather than comparisons to a noisy maximum. Adopt these. Check accelerator timing before making any throughput claim. A large new RL study would change the estimand and is justified only by demonstrated selection consequences and available compute. No review is a human acceptance decision.

The [novelty assessment](rank2/literature.md) gives linked primary sources and a [bibliography](rank2/literature.bib). PPE already proposes multiple metrics including direct best-of-K. Wen et al. vary prompts and responses against synthetic reward optimization, primarily correlating metrics over models. Viola studies regret-compatible scores under summary constraints including PPE. Gui et al. compute exact finite curves on PPE. Rank weights, AUC, variance reduction, assignment potentials and equivalence of acyclic orientations have prior art. Credit those ingredients. The distinct bets are the sharp identified set conditional on *all indexed files*, a decision experiment with independent grades and prompt splits, and a cost rule whose predictions can fail. Search for closer work before asserting novelty.

## Competing hypotheses

- H1. A paired contrast's margin and variance components forecast switch risk better than margin alone. If direct resampling wins, recommend it. Assess both the shared-prompt conditional event and unconditional repeated laboratory choice.
- H2. With enough prompts, pairing variation can disappear while proxy bias still chooses a worse model. Compare signed gains, discordance, practically equivalent winners and mask-specific contributions. Counterhypothesis is that the low-variance proxy selects at least as well at useful budgets.
- H3. Complete matching reports can fail to identify any ordering even when all their numbers are stable. For strict ranks the latent score change is a rotation of a grade word subject to a pooled offset. Test unequal grade counts and the loss of ambiguity when conditioning on row reports. Keep this inverse problem distinct from the fixed-score benchmark intervention.
- H4. A score-only evaluator with labels can discover the winning grade exactly before seeing the whole list. It can stop when all candidates opposite the current leader have been exhausted. Compare the savings with an information lower bound and genuine runtime. All methods skip uninformative homogeneous lists and can cache identical model inputs.
- H5. A one-step deletion variance estimate can choose between greater prompt coverage and measuring more candidates per prompt while keeping the target fixed. Test whether the variance rule reduces *selection regret*. The conclusion need not follow from lower variance.
- H6. The mechanism may be different near the first rank. Audit concentration of the highest-ranked failures, length, generator mixture, formatting, class balance, tie treatment and grader disagreement. Do not claim consequences for future training, homogenization or knowledge loss without an intervention.

## Sources and feasibility

| Source | Eligible decision | Boundary |
|---|---|---|
| PPE 13 and 16, plus six joint judges | Reproduction, development, mechanism, equal-cost simulations and method tests | Explored extensively. Never use as independent confirmation. |
| [Quantized verifier archive](rank2/evidence/quant_structure.json) | Qwen2.5 1.5B generator, 800 GSM8K questions, 32 slots, six bfloat16 judges including PRM, Skywork Qwen and Llama, Tülu. 703 mixed and 500 with five of each grade. More generators for sensitivity. | Split by question across all releases. MATH and MATH500 risk overlap with PPE. Do not treat quantization variants as independent models. |
| [AceMath](rank2/evidence/ace_structure.json) | 64 candidates, 7B and 72B score arrays align on all panels. College Math 2,781 distinct normalized prompts, 1,815 mixed, 1,344 with five of each grade. OlympiadBench, Minerva and GaoKao permit additional tests. | Only one archived judge family. Verify candidate sources, duplicates and truncation. Exclude GSM8K, MATH500 and MMLU-STEM from independent cross-source claims. Consider rescoring additional families under a frozen manifest. |
| [RewardBench 2](rank2/evidence/rb_structure.json) | One positive, three distractors on 1,763 ordinary rows. 17 public score files, 7 Skywork V2 and other families. Compare number of distractors against true four-way reference retrieval. | Repeated identifiers. Verify text-level alignment, exclude mismatches. Ties have a different protocol. No ordinary balanced rematching. Previously exposed prompts in another project. |
| [StrictPRMBench](rank2/evidence/strict_structure.json) | Seven process and outcome caches with common keys and labels, 500 nominal GSM8K prompts, 157 mixed, 84 admit five of each grade. | Resolve IDs, avoid reusing GSM8K as another independent test. Diagnostic only pending crosswalk. |
| Remaining [screened releases](rank2/archive_screen.md) | RM-Bench grids, other preference sets and candidate generators as qualified in the screen | Do not alter the labels of fixed preference pairs by implicitly assuming transitivity. |

## Planned design and inferential gates

Before opening confirmation outcomes commit a separate versioned protocol with exact eligibility, split construction, grade and tie rules, deterministic model roster, baseline and comparison families, costs, practical thresholds, seeds and exclusions. Open only the pilot, then commit numerical predictions and policies before looking at evaluation or test outcomes. One primary comparison per specified environment and simultaneous intervals across confirmatory claims. Additional diagnostics remain descriptive.

Compare at common scalar query budgets. Include one-pair breadth, five pairs if feasible, full cross on the same scored answers, direct best-of-K on fewer prompts, exact early stopping, best-of-small-K proxy, paired elimination and a corrected hybrid. Charge pilots and partial evaluations. A joint judge needs a separate invocation per ordered pair and cannot generally select by scalar maximum. Separate evaluations and account for both orientations. Distinguish recorded replay query counts, tokens, actual elapsed time and sunk generation costs.

Report selection distribution and expected signed difference of test utility under each rule, using the same deployment rows and coupled tie breaking. Use a finite held-out best fixed judge as the descriptive regret reference. A maximum over noisy means is optimistic. Give simultaneous intervals or an independent choice of comparator. Evaluate conditional assignment, changing endpoints, resampling prompts, changing generator and changing candidate field separately. Use repeated files for Monte Carlo precision. Resample independent prompt clusters, retaining all linked rows. Bootstrap policy development, selection and deployment separately where estimating variability from all three samples. Check the consequences of non-smooth ties. Avoid treating pair contrasts, tasks, correlated folds or repeated files as independent units.

For a simple paired binary difference with discordance q the rough 80% power threshold is 2.80√(q/n). At 7% discordance and 1,000 prompts that is 2.34 pp. At 0.32 pp the implied sample is about 53,600. Simulated policy expectations may have much less noise. Estimate their paired influence directly and show conditional versus full uncertainty. If effects are small, report upper limits or inconclusiveness. A nonsignificant test does not establish equivalence.

## Waves and stopping choices

1. Reconstruct the scalar and joint proof, selection, alternate prompt control, expanded-field comparison, inventory and independent strategy advice. Complete.
2. Test sharp bounds by brute force, per-row and pooled reports. Rebuild a self-contained solver-free checker with anonymized proof data and negative tests. Develop allocation, selection policies and forecasts on PPE. Check source prompts and grader quality prospectively.
3. Freeze pilot, held-out populations and optional new model measurements. Stage scoring as soon as feasible. Commit a forecast file and compare the locked policies. Stop claiming gains if they depend on a selected weak pair, a single source or test choices. Retain failures.
4. Investigate the strongest finding with a separate untouched population. Pursue the stronger theorem if deploying the rules does not improve real decisions. Aim to predict when a simpler method suffices and bound the losses still possible.
5. Develop a new paper under paper/ranking-decision, verify its tables and rendering, then obtain isolated first reads from both models. Address material concerns, rerun checks, reconcile queue, push and verify snapshots.

Use rank2/submit.sh for small CPU batches. Monitor squeue for the user, leave four slots in ordinary operation and defer on a running Paper 1 tick. Recheck QoS and quota before GPU jobs, use H100/H200 only when justified, keep private outputs under .bench. Do not interfere with other dispatchers. Stop new submissions by 2027-01-01 09:30 UTC. No reviewed manuscript or preexisting result is modified.

## Possible papers

- **Every Ranking from the Same Answers** if the new information theorem and the exact certificates lead. The central surprise would be that knowing every aggregate pairing score can still leave every deployment ranking possible.
- **When Should a Lab Trust the Winner?** if a policy predicts costly mistakes and corrects them prospectively.
- **More Questions or More Answers?** if a simple design rule materially improves the cost of a reliable selection at matched utility.

The oral bar is an independently checkable sharp result plus a validated consequence or a precision guarantee that changes practice. The award bar also requires evidence that a new rule consistently improves decisions or achieves material verified savings versus strong alternatives in different settings. Treat a 1 pp gain or a 25% measured cost saving as a planning target to investigate, never as evidence. No present award claim.

## Checklist

- [x] Isolated branch, original clock and resource safeguards
- [x] R0, R1, source catalog, initial novelty audit, two external strategy responses
- [x] Candidate and prompt crosswalk, independent grading sensitivity
- [x] Pilot and test plan locked by Git revision before outcome access
- [x] Validated arithmetic, calibrated uncertainty and charged costs
- [x] Frozen predictions, evidence table, falsification tests and matched comparison
- [x] Independent artifact replay and interpretable figure
- [ ] Draft, compiled anonymous review packet, blind reviews and revision
- [ ] 12-hour status and remote verification
- [ ] End-of-window reconciliation, claim audit and remote verification
