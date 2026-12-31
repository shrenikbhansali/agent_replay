# What Every Pairwise Leaderboard Leaves Out

The paper claims that even exhaustive equal-exposure pairwise leaderboard reports generally fail to identify best-of-\(K\) performance for \(K\geq 3\), yet pairwise evaluation can still be an effective way to select a reward model under a limited scoring budget.

## Summary

This paper studies three related but distinct evaluation problems. First, holding model scores fixed, it investigates how changing the assignment of comparison partners affects a leaderboard. Second, holding every indexed pairwise report fixed, it characterizes the possible hidden rankings of correct and incorrect answers and their implications for downstream selection. Third, restoring the observed scores, it compares evaluation policies according to the deployment accuracy of the judge they select.

The theoretical centerpiece is a characterization of identifiable averages in terms of full-grid pair credit and rotation-invariant functions of ranked grades (Theorem 1). The paper complements this with sharp bounds, computational witnesses on archived answer pools, and a budget-matched selection study on three panels. It recommends retaining mean grades by rank when scores are already available.

**Overall assessment:** This is a strong paper with an unusually clean distinction between information loss and decision quality. I find the central mathematics convincing. The empirical results are informative, although the practical-benefit threshold is substantially less discriminating than the presentation suggests.

## Strongest contributions

### 1. A substantive identifiability result

The question in §3 is considerably stronger than whether two rankings with the same AUC can have different top-ranked answers. The observer receives the aggregate result of *every indexed assignment*, including the correspondence between assignments and totals. Establishing what remains unidentified under this observation model is interesting in its own right.

I checked the main argument of Lemma 1 (lines 171–195). The assignment swaps recover rectangle contrasts, and summing these contrasts indeed identifies differences in pass win counts modulo \(N\). These residues locate the passes relative to the circular ordering of failures, recovering the grade word up to rotation. Conversely, a rotation shifts all file totals proportionally to its change in grid credit, making cancellation across rows sufficient.

The necessity argument of Theorem 1 is particularly elegant. Two compensating rotations force the change in a universally identifiable statistic to depend only on the grade moved. The full-circle constraint then gives precisely the decomposition in Eq. (1). The assumptions of a common composition and at least two rows matter here.

The subsequent budget boundary follows: the weights in Eq. (2) are affine only for \(K=1,2\), and the triangular-basis argument rules out nontrivial identifiable linear combinations of the remaining budgets. Appendix A strengthens this result while responsibly quantifying how small isolated-budget ambiguity can be.

The closest precedents I know are work on recovering binary labelings from AUC, including Whitehill (2019), and the source-to-sink equivalence of acyclic orientations acknowledged in §3.1. The combination of indexed assignment totals, across-question cancellation, and the resulting functional characterization appears materially distinct. I cannot independently establish priority against all the recent 2026 manuscripts cited.

### 2. Sharp, interpretable constructions

Theorem 2 provides more than an impossibility example. The closed-walk proof gives a sharp interval for the number of successful full-list selections, including arbitrary allocation of those successes to rows. The allowed cut heights for the two possible leading grades yield the stated interval when their summed shifts must contain zero.

The opening example also checks out numerically. Both orders have 56 of 64 grid wins and seven wins on every perfect matching. At \(K=8\), the upper construction succeeds with probability

\[
1-\frac{\binom98}{\binom{16}8}
=0.9993007\ldots,
\]

whereas the lower succeeds with probability \(1/2\). Appendix B explains why these are sharp rather than simply two convenient examples.

The GPQA construction is similarly appealing: conditional on the stated certificate, the guaranteed top gap is \(139-11=128\) wins, or exactly five percentage points. The matching upper-bound argument using the worst ordered pair is convincing.

### 3. Appropriate separation of experimental estimands

The paper repeatedly avoids conflating the existence of adversarial score configurations with their likelihood. This is especially important for the striking \(13!\) and \(24\)-ordering results.

The distinction between judge disagreement, grade disagreement, and expected utility improvement (lines 362–375) is also valuable. The common-randomness comparisons, independent selection and deployment roles, prompt-level resampling, and explicit treatment of ties and repeated answers are substantial strengths. Appendix D's shared-priority calculation appears consistent with the intended disagreement estimand.

## Priority-ordered weaknesses

### 1. Moderate to major: The primary practical threshold exceeds the observed available improvement

**The most decisive check I could perform from the manuscript** was to compare Pair SH in Table 6 against the best deployment judge reported in Appendix E (lines 1035–1040).

| Panel | Pair SH | Best deployment judge | Maximum possible improvement |
|---|---:|---:|---:|
| College | 48.67 | 49.03 | 0.36 points |
| GSM | 84.52 | 85.42 | 0.90 points |
| RB2 | 89.73 | 89.87 | 0.14 points |

On the reported finite-panel point estimates, **even an oracle selecting the best available judge could not improve upon Pair SH by the prespecified one percentage point on any panel**.

This does not invalidate the signed contrasts, their prospective specification, or the bootstrap analysis. The latter addresses variation beyond these particular observed questions, and the realized ceiling need not have been known at design time. Nevertheless, the absence of a one-point improvement is almost automatic conditional on these realized fields and baseline performances.

This materially qualifies the emphasis in lines 81–84 and 445–454. The more informative finding is that Early SH underperforms Pair SH on average in three settings where Pair SH already captures much of the attainable utility. I would report the available headroom prominently alongside Table 3 and distinguish evidence against substantial improvement from evidence about the relative efficiency of the two estimators.

### 2. Moderate: The explanation for the policy differences is plausible but incompletely isolated

Section 5.2 attributes much of Pair's advantage to coverage once the exhaustive proxy and deployment leader agree. The coverage differences are real: Table 7 reports 192 versus 88.3 completed informative questions on GSM.

However, Pair and Early also differ in which questions become informative, how grade composition affects their observations, the variance of their per-question credits, and the interaction of score-dependent stopping costs with elimination. Agreement of exhaustive leaders does not establish similar margins or similar elimination probabilities.

Appendix E includes useful controls, notably Mixed pair, Direct SH, and the crossing policies. Indeed, Mixed pair achieves 48.76 on College at the main budget, compared with 48.63 for ordinary Pair, suggesting that the sampling target itself matters. But these controls do not completely separate breadth from measurement quality under the primary halving procedure.

A focused matched-question analysis would help: compare pair and direct credit with identical informative slates and exogenously fixed stage sizes, then separately allow their different costs to determine coverage. This would test the proposed explanation rather than merely the overall policy contrast.

### 3. Moderate: The computational certificates are not independently auditable from this submission

The construction and verification criteria are described well. In particular, the zero-rectangle-contrast condition in Appendix B establishes the claimed invariance for all uniform-exposure assignments without enumerating them.

However, the enclosed material does not include the 33 kB GPQA witness, the Table 1 edit lists, the independent checker, or the manifests referenced in Appendix C. I therefore could not verify the claimed row supports, minimum ordered-pair capacity of 139, convolved probabilities, or achieved accuracy bands.

The headline College arithmetic is internally consistent: \(1,043\times64=66,752\), and \(102/66,752=0.153\%\). The paper appropriately notes that this can affect nearly 10% of questions. Nevertheless, these are substantive computational existence claims, not consequences of the general theorem alone. Supplying the compact witnesses and checker would considerably strengthen the submission.

### 4. Minor: The reporting recommendation could distinguish marginal and joint information more sharply

Section 6 correctly establishes that the mean grade profile and mean deployment curve determine each other for a common pool size. This is an excellent practical recommendation.

For joint comparisons, however, even aligned per-question ranked-grade vectors need not recover disagreement under shared subsets. Two judges can both have grade word \(F,P,F\) while reversing the identities of the two failures. Their marginal curves coincide, but they disagree on two of three size-two subsets; identical slot orderings would instead yield zero disagreement.

The reporting guidance should explicitly distinguish information needed for marginal accuracy, paired uncertainty of marginal accuracy, and shared-subset disagreement. The last requires additional slot-level alignment or equivalent joint summaries.

## Questions for the authors

1. Given the oracle headroom above, how frequently does the available improvement over Pair SH exceed one point under the joint selection/deployment resampling procedure?
2. What happens to the primary contrast when the two policies receive the same informative questions and fixed stage sizes? Is Early more informative per completed question?
3. Can the authors provide the complete computational witnesses, anonymous checker, split manifests, and timestamped prospective plans? In particular, how were the target bands in Table 1 selected?
4. On the six discordant two-judge restrictions of RB2, does direct evaluation improve expected utility? This would be an informative exploratory diagnostic, not six independent replications.

## Revision suggestions

- Add oracle headroom and expected regret relative to the finite best judge to the primary results.
- State the strict-order, common-composition, and aggregate-only observation assumptions more prominently in the abstract or introduction. The result is not a limitation of every possible publication of pairwise data.
- Promote the distinction between scoring calls and actual runtime from Appendix E. Fixed sequential evaluation is substantially slower than exhaustive batching in the reported timing experiment, despite using fewer calls.
- Give practitioners a concise reporting checklist specifying pool composition, sampling law, tie treatment, rank profiles, and information retained for paired analyses.

## Limitations and ethical considerations

The limitations section is unusually candid. In particular, arbitrary scalar perturbations are not demonstrated to arise through retraining, and the empirical witnesses are sufficient constructions rather than estimates of typical model instability. The finite judge rosters, partial label checks, possible training overlap, and RB2 reference-retrieval interpretation are appropriately disclosed.

The ethics discussion correctly recognizes the selective-reporting risk of score-aware assignment construction. Publishing verification procedures alongside prespecified inclusion and matching rules is a sensible mitigation. I see no additional major ethical concern.

## Reproducibility

The mathematical results are reproducible from the text. The empirical protocol is detailed, including archive revisions, preprocessing, budget accounting, bootstrap structure, and timing checks. Exact empirical reproduction is constrained by the missing artifacts, unspecified hash details, and unavailable private prospective records. I did not execute any code or independently reconstruct the datasets.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Convincing central proofs and careful experimental design; the practical threshold and causal interpretation of coverage need qualification. |
| Excitement | **4.5/5** | A surprising, memorable characterization with a concrete implication for reward-model evaluation. |
| Overall | **4/5** | Conference-level contribution on its present merits, particularly the identifiability and sharp-bound results. |
| Confidence | **4/5** | High confidence in the mathematical assessment and numerical consistency checks; computational witnesses and recent literature could not be independently verified. |
| Reproducibility | **3/5** | Strong textual specification, but important exact computational claims depend on unenclosed artifacts. |

**Current recommendation: Accept at the conference level.** The theoretical contribution is strong enough to support acceptance independently of a broader empirical claim about which evaluation policy practitioners should prefer.

**Potential after revision:** Borderline award consideration if the computational certificates are fully auditable and the practical analysis more decisively explains the relationship between coverage, available headroom, and selection quality.

**Oral presentation potential:** High. Figure 1 is an exceptionally effective opening, and the contrast between worst-case nonidentifiability and successful low-cost proxy selection provides a compelling narrative for a broad NLP evaluation audience.
