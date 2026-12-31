# Strategy critique: "Which evaluation actually chooses a better reward model?"

## Bottom line

The program has a correct but elementary identifiability theorem, an exact adaptive-scoring trick, and a fragility construction. The supplied evidence argues *against* pairing noise mattering in practice:

- Averaging all assignments moves IFEval by only 0.32 pp (64.45% → 64.77%).
- Three of five tasks show zero winner switches under reassignment.
- On GPQA, the runner-up overtakes the leader with probability about 1.4×10⁻⁶.
- Prompt resampling (16.91% grade disagreement) is a far larger source of disagreement than opponent reassignment (6.91%).

As framed, successful execution would yield a solid Findings or main-track paper, not an oral and not an Outstanding Paper. The publishable core is item 2, the target-mismatch question. It is only decisive if it becomes a frozen, prospective test of whether evaluations *choose* reward models that do better on deployment-relevant outcomes.

## The contribution that would merit Outstanding

The winning paper would deliver a **validated decision theory of reward-model evaluation** with three parts:

1. An estimand that equals the deployment target, such as best-of-K accuracy, or regret relative to the field's oracle model.
2. A budget-allocation result saying how to split a fixed scoring budget between prompts, candidates per prompt and pairs. The result would have to be derived, forecast before outcomes are seen, and confirmed on fresh data and fresh model fields.
3. A demonstration that current pairwise leaderboards pick materially worse models than the proposed protocol at equal cost. "Materially worse" means realized held-out regret that matters to practitioners, not a two-sided disagreement rate.

Fragility constructions are supporting material only. They show what is possible, not what happens.

## Audit of the proposed theorem (item 1)

**Correctness.** I checked the sketch, and it appears sound under the stated assumptions.

- *Rotation.* Demoting an intact prefix with i passes and j failures changes each pass–failure indicator by −1[p∈prefix] + 1[q∈prefix]. This change has potential (row-plus-column) form, so every perfect matching's count shifts by exactly j−i.
- *Top grade after rotation.* The new top is a pass exactly when the walk steps down next. That happens at levels [L+1, H]. A failure top corresponds to levels [L, H−1].
- *Row extremes.* The row minimum −L and maximum m−H follow from the usual Hall-type prefix argument.
- *Necessity.* A pass at the top wins every pairing, so the number of lists with a pass on top satisfies N ≤ A. A failure at the top caps that row at m−1, so B ≤ (m−1)R + N.
- *Sufficiency.* This reduces to interval-sum feasibility: choose shifts s_r with Σs_r = 0, where each s_r lies in its permitted interval. Each interval is non-empty because H_r − L_r ≥ 1.

**Novelty is thin.** Seeing indexed totals over every matching tuple reveals the comparison matrix only up to row and column potentials. This is the standard gauge freedom from assignment-problem duality (Egerváry/Kuhn). For threshold ("Ferrers") matrices, those potentials correspond to cyclic rotations of the ranking. A reviewer will call this a lemma.

The more useful statement is a **two-model reversal corollary**: given two models' (A, B) pairs, when can pairwise totals fail to order their top-1-of-2m accuracy? This is the decision-relevant claim, and it is currently missing.

**Counterexamples and scope breaks.**

- *Unequal pass and failure counts.* Take one pass and two failures, ordered F₁ > P > F₂. Size-1 matchings expose each indicator individually. Rotating F₁ to the bottom changes w(P, F₁) from 0 to 1, which is observable. The gauge disappears, so the bound does not transfer to real PPE rows, where pass counts vary.
- *PPE's sampled pairs.* PPE draws five pairs, not complete perfect matchings, so the observer model differs from the benchmark's.
- *Ties.* Quantized classifier scores produce ties. Half-credit ties break the 0/1 threshold structure, and the top grade then depends on the tie-breaking rule.
- *Who the observer is.* Anyone holding the score files identifies everything. The theorem therefore concerns information lost by *summary reporting*. Say so explicitly, or reviewers will dismiss it as artificial.

## Items 2–3: target mismatch and adaptive scoring

**Item 2 is the real paper, but the formula is not new in kind.** The weight C(T−p−n, K−2)/C(T, K) is the probability that a given positive–negative pair are the best of each grade in a random K-subset. It gives a U-statistic for best-of-K accuracy, the direct analogue of the unbiased pass@k estimator (Chen et al., 2021). Top-weighted AUC variants are long established in ranking.

The empirical question is open and important: does pairwise accuracy reverse best-of-K orderings, and why? A warning sign is already in the evidence: direct best-of-32 selection scored *worse* on IFEval (63.06%). If the target-matched metric loses on held-out data, the explanation may be estimator variance rather than "pairwise accuracy is wrong." Plan from the start for:

- shrinkage, or a combined estimator;
- a bias–variance decomposition of selection regret.

**Item 3 is exact but low-impact.** The cost formula T−W + (W+1)/(b+1) checks out:

- The procedure scans winning-grade items only while a losing item leads. It therefore stops at the first winning item that beats the losing maximum, at expected position (W+1)/(b+1).
- All losing-grade items must be scored before stopping, contributing T−W.

However, the cost never falls below the size of the losing grade. Candidate generation, not reward-model scoring, dominates benchmark cost. Batching erases most per-call savings. Present it as an appendix utility. Compare it against best-arm identification and sequential halving (Karnin et al., 2013) only if the savings are headline-worthy.

## Alternative explanations to rule out

1. **Prompt mix and task weighting.** Rank reversals across aggregations are expected (cf. Zhang & Hardt on diversity–stability trade-offs in multi-task benchmarks). Mismatch may simply be reweighting.
2. **Cross-prompt calibration.** Both pairwise and best-of-K metrics are within-prompt. RL training uses cross-prompt reward scale, so neither may predict policy outcomes.
3. **Generator and style confounds.** These include length, formatting, and generator identity correlating with grade. Restricting to "distinct-answer sublists" changes the population being studied.
4. **Grader error.** Answer-extraction or verifier false positives on GPQA, MATH and GSM8K could be what actually drives the top-1 differences.
5. **Duplicate candidates.** Duplicates shrink the effective T and inflate the apparent precision of best-of-K.
6. **Training overlap.** The Skywork classifiers may have been trained on data overlapping PPE sources. That would explain why adding them "destroys" the original leaderboard examples.
7. **Small fields and the winner's curse.** With 13–16 models, rank statistics are very noisy, and selecting on a pilot inflates the apparent gap.

## Strong baselines

- Paired prompt-cluster bootstrap of the leaderboard.
- Unbiased best-of-K estimators at several K.
- Per-prompt Kendall τ and nDCG-style top-weighted metrics.
- The RewardBench 2 best-of-4 format.
- A hierarchical model × prompt random-effects model.
- Margin-only selection.
- A direct best-of-K pilot.
- Spending the same budget on more prompts with fewer candidates per prompt. This baseline is likely the strongest, and it is the one most likely to defeat the paper.

## Prior art to check

I cannot verify these citations' details here.

- Frick et al., PPE ("How to Evaluate Reward Models for RLHF").
- Wen et al., "Rethinking Reward Model Evaluation: Are We Barking up the Wrong Tree?" This is the closest threat: it relates accuracy to downstream regret and argues for more responses per prompt.
- Razin et al., on accuracy versus reward variance as a teacher signal.
- Kim et al., on reward-model evaluation through overoptimization.
- Gao et al., overoptimization scaling laws.
- RewardBench and RewardBench 2; RM-Bench; RMB.
- Madaan et al. and Miller, on evaluation variance and error bars.
- Singh et al., "The Leaderboard Illusion."
- Dror et al., on significance testing in NLP.

## Decisive replacement experiment

**A prospective decision-validity trial at matched scoring cost.**

**Data.**
- Generate fresh candidate pools *after* freezing the protocol.
- Use verifiable domains: math with exact answers, code with hidden tests, and verifiable instruction constraints.
- Use 3 domains, T = 64 candidates per prompt, from several generators.
- Keep all near-duplicates for a prompt together.
- Lock disjoint pilot, evaluation and deployment prompt sets.

**Model field.**
- Preregister at least 20 reward models across families, including generative judges.
- Treat the field as a sampled unit and report leave-family-out results.

**Rules compared.** At equal numbers of scored responses (counting pilot calls):
- (a) PPE-style pairwise accuracy;
- (b) AUC;
- (c) the rank-weighted best-of-K estimator;
- (d) a shrinkage blend of (a)–(c);
- (e) the "more prompts, fewer candidates" allocation.

**Primary endpoint.**
- Realized best-of-K accuracy regret of the chosen model versus the field oracle on deployment prompts, for K ∈ {4, 16, 64}.
- Uncertainty from a paired prompt-cluster bootstrap. Seeds and simulations are not independent replicates.

**Frozen forecasts.**
- Before outcomes are opened, record each rule's predicted winner-switch probability and expected regret.
- Score forecast calibration afterwards.

**Downstream extension.**
- Train policies (e.g. GRPO or best-of-N distillation) with the top four reward models under each rule.
- This tests whether the best-of-K winner is also the best RL teacher.

**Null commitment.**
- If no rule beats (a), report the largest avoidable regret compatible with the confidence intervals.

## What execution would earn

| Outcome | Verdict |
|---|---|
| Theorem, fragility constructions, PPE re-analysis only | Findings / main track; not oral |
| Pairwise and best-of-K orderings reverse on fresh data, with mismatch quantified per model, but small regret (<1 pp) | Solid main paper |
| Matched-cost rule cuts realized best-of-K regret by ≥2–3 pp with CIs excluding zero in ≥2 of 3 domains, with calibrated frozen forecasts | **Oral advocacy** |
| The above, plus a budget-allocation result confirmed prospectively, transfer to RL-trained policy outcomes, and a released protocol that changes benchmark construction | **Outstanding Paper candidate** |

## What I could not check

- The pinned archive, the two enumerators and the integer certificates.
- The quoted figures: 1.4084×10⁻⁶, the sharpness of the 128/2560 lead, and the 25.59% and 16.91% disagreement rates.
- PPE's exact row structure and pass-count distribution.
- Whether per-candidate RewardBench 2 score files exist in usable form.
- Prompt overlap across the mathematical archives.

All proposed outcomes in the table above are hypothetical. The only evidence is the starting results quoted in the note.
