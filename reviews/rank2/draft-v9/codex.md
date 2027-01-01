# When Does a Leaderboard Prove Who Wins at Best-of-\(K\)?

**Core claim:** A short reward-model leaderboard can predict the best judge remarkably well while failing to logically establish that choice, and the distinction admits sharp mathematical characterization for finite candidate pools.

## Summary

The paper studies the information about best-of-\(K\) selection accuracy that survives different forms of leaderboard reporting. It considers uniform sampling without replacement from fixed candidate pools, with scalar judge scores and uniform tie resolution for selection.

There are three main results. First, even exhaustive balanced pairwise tests, when reported as pooled totals, identify only particular functions of the ranked grade sequences. Second, the authors construct alternative score assignments on archived GPQA answers that preserve extensive disclosures while reversing the best-of-32 winner. Third, they derive sharp recovery and decision-loss bounds from rounded accuracy tables, including optimal choices of reporting budgets.

The empirical component distinguishes these worst-case guarantees from observed behavior. Across 16 panels, interpolation reportedly selected the correct winner at every omitted budget, despite the short reports admitting alternative winners in 264 of 515 cases under the unrestricted-panel model.

**Assessment:** This is a strong evaluation-methodology paper. Its central distinction is useful, the theoretical contributions go beyond demonstrating isolated ranking reversals, and the authors are unusually candid about empirical results that weaken the practical motivation for some of their methods. I recommend conference acceptance.

## Strongest contributions

### 1. A substantive identification theorem

Theorem 1 (§2.2, Appendix C) is my favorite result. Rather than merely exhibiting two rankings with identical pairwise accuracy, it characterizes *all* row-averaged functions of binary grade orders identifiable from exhaustive indexed balanced matching totals.

The proof is convincing. Opponent exchanges recover rectangular differences of the comparison matrix, and summing these differences modulo \(N\) recovers relative failure counts between passing answers. This establishes the circular-order component. The converse exploits compensating rotations on separate rows to force the increment of any identifiable function to depend only on the grade moved. The full-rotation constraint then yields exactly the stated decomposition into a multiple of \(C\) and a rotation-invariant function.

I also checked the linear-weight corollary: exchanging opposite grades in the unmoved tail forces equality of successive weight differences. Equation (1) consequently leaves only \(F_1\) and \(F_2\) among the selection accuracies.

The strict-score assumption matters, and Appendix F appropriately supplies a counterexample with mixed-grade ties.

The closest precedents I know concern the distinction between pairwise evaluation and downstream selection, sampled recommendation metrics (Krichene and Rendle, 2020), and equivalence under source-to-sink moves. The paper's characterization of identifiable averages under this particular disclosure model appears substantially more specific and interesting. I cannot independently assess priority against all the very recent preprints cited in §7.

### 2. Sharpness is established rather than assumed

A common weakness of interval-based leaderboard analyses is that independently optimized bounds for different models need not be jointly attainable on common examples. Section 4.2 directly addresses this problem.

The shared-uniform construction (lines 321–334) is particularly elegant. For each judge, the rounded prefix differences have the desired binary marginal means, while their sum telescopes to the same \(\lfloor TF_1+u\rfloor\) for every judge. Rational breakpoints permit realization with finitely many equally weighted rows. This justifies the claimed decision-loss sharpness under the stated unrestricted-panel assumptions.

Appendix K also correctly distinguishes closed-interval optima from suprema under literal rounding. Appendix G's randomized decision result and Appendix H's noiseless ordering lemma are valuable further contributions. I found the common signed extremizer argument in Appendix H convincing, including the handling of vanishing minors. The paper correctly avoids transferring the noiseless ordering result directly to the noisy case.

### 3. Strong empirical discipline

The paper does not conflate adversarial feasibility with likely model behavior. Particularly good controls include:

- The random-rematching calculation alongside the adversarial GPQA construction (Appendix D).
- The comparison against ordinary linear and log-linear interpolation (§6.2).
- The failed translation replication (§5.2, Appendix E).
- The distinction between fixed-panel certification and prompt uncertainty (§6.2, Appendix K).
- Reporting that simple evenly spaced columns outperform the minimax design under one practically meaningful criterion (lines 571–579).
- The negative prespecified scoring-cost experiment in Appendix M.

These results make the positive findings more credible. The paper would be considerably weaker if it presented the worst-case constructions as evidence that existing leaderboards frequently select poor judges.

## Technical checks

**The most decisive check available from the supplied material is the positive GPQA certificate in §4.1.** Unlike the alternative score assignments, this guarantee can be recovered directly from the printed numbers and Equation (1).

The two-column estimates are \(48.15\%\) and \(47.46\%\). The maximum error per judge is \(100/496+0.015\) percentage points, yielding a guaranteed difference of

\[
0.69-2(100/496+0.015)=0.25677\ldots\text{ pp}.
\]

The supplied `verified_three.json` also allows checking the other eleven judges' estimates; the largest two-column estimate among them is \(45.91\%\). Using three columns yields

\[
0.69-2(100/4960+0.035)=0.57967\ldots\text{ pp},
\]

consistent with the reported conservative guarantee. These are genuine certificates, not extrapolation heuristics.

For the negative GPQA result, the disclosed totals give \(11.5/512=2.24609375\%\) in both directions. The supplied ordinal lists have the stated swap counts, and `verify_sixteen.py` checks disjointness, exact curve recomputation, rounding agreement and opposite winners. The underlying score data are absent, so I could not independently establish feasibility of those particular swaps. The reported gaps are internally consistent.

I also recover 589 judge pairs from Table 3 and \(11(26)+4(57)+1=515\) omitted budgets. The contingency table on p. 8 gives 264 unresolved and 251 certified cases, with 58 measured leads above the prompt band. These arithmetic checks do not independently verify the underlying empirical classifications.

## Priority-ordered weaknesses

### 1. Moderate: The headline ambiguity count uses a deliberately weak information model

The 264/515 result is mathematically meaningful, but its practical interpretation depends heavily on withholding the number of questions and the pass-count distribution. Many benchmark users know at least some of this information. The common-uniform construction can replace the actual distribution of question difficulty with a quite different one.

This is **not a false claim**: the abstract, lines 541–544, and Appendix K explicitly disclose the restriction. Nevertheless, the main empirical result would be more informative with an intermediate audit between unrestricted synthetic panels and the highly constrained individual GPQA example.

Appendix J already supplies much of the machinery. In particular, the histogram-dependent convex hull characterized there can constrain arbitrary rank profiles without imposing monotonicity. I would like to know how many of the 264 ambiguous decisions and 183 potentially costly decisions survive this additional disclosure. The existing monotonicity sensitivity analysis answers a different question using only \(F_1,F_2\).

This is the additional empirical analysis most likely to change my assessment of the paper's practical importance.

### 2. Moderate: The decision relevance of optimal column design is narrower than its mathematical appeal

The minimax designs are impressive, but the empirical evidence primarily supports improved **certification**, not improved selection. Table 3 shows predominantly stable orderings, and the four panels in Table 2 retain their leader at two throughout. Thus, the 515 successful interpolations should not be interpreted as 515 difficult predictions or independent demonstrations of generalization.

Moreover, only 58 measured leads exceed the simultaneous prompt band. The 20 such leads left unresolved by Powers come entirely from two related MATH panels. In the three-way comparison, Even achieves 34 certificates with \(l>b\), versus 15 for Design. The most plausible alternative explanation for the practical success of the methods is therefore that these archives largely contain stable winners, with uncertainty about small gaps or new prompts dominating the reporting problem.

The authors acknowledge nearly all of this. I would promote it into the abstract or introduction and make the design recommendation explicitly conditional on the publisher's objective.

### 3. Minor to moderate: Some computational results cannot be independently checked from the supplied evidence

I inspected `ten.py`, `ten_exact.py`, and `grid_check.py`. Their verification strategy matches Appendix H: partition the ordered search space, establish lower bounds using noiseless witnesses and admissible perturbations, and compare them against exact rational predictor upper bounds. The aggregate grid receipts agree with Table 1, including the close threshold at \(T=64,m=10\).

However, the actual compressed certificate trees and predictor coefficients are not enclosed here. Likewise, `sharp.py` and `check_gaps.py` specify convincing checks, but the census arrays and endpoint witnesses needed to perform them are absent. I therefore regard the computational claims as well documented but not independently verified in this review. This is a limitation of the evidence available to me, not evidence of an incorrect calculation.

### 4. Minor: A few applications need clearer specification

Appendix E identifies the translation sources, metrics and split procedure, but I could not determine precisely how MQM segment scores were converted into the bounded grade or pass-rate quantity used by the auditor. This matters for interpreting percentage-point losses.

Also, lines 420–422 describe the rubric ambiguity as occurring “on these prompts.” Appendix I establishes compatibility through synthetic panels satisfying the published summaries, not alternative realizations of the original undisclosed candidate qualities. The main text should preserve that distinction.

## Questions for the authors

1. How much does conditioning on the observed pass-count histogram reduce the powers-of-two ambiguity counts without assuming monotonicity?
2. Among the 515 omissions, how often does the winner differ from a fixed choice based on the displayed \(F_2\), and how often must interpolation resolve a genuine change of leader between adjacent displayed budgets?
3. What exact transformation of MQM grades was used in Appendix E?
4. Can the complete release include a single offline verification entry point that explicitly checks the sharp census results as well as the design and masked-table certificates? The supplied `release_check.py` appears to leave the sharp census verification to separate scripts.

## Revision suggestions

- State prominently that the optimal designs minimize worst-case reconstruction error at fixed precision, not expected deployment regret or the number of statistically distinguishable winners.
- Add a compact comparison of information regimes: table only, table plus grade histogram, and fixed-slot completions.
- Move the paired-uncertainty comparison closer to the reporting recommendations.
- Clarify that the universal minimax radius in Appendix G takes the worst case over reports with \(F_1\) observed exactly, rather than conditioning on an arbitrary particular numerical value of \(F_1\).

## Limitations and ethical considerations

The limitations section is substantive and appropriately excludes fresh generations, context-dependent judges and distribution shift. The paper also avoids suggesting that the constructed score changes represent actual training dynamics.

The rematching constructions demonstrate a potential avenue for selective benchmark reporting. The recommendation to fix pairings before inspecting scores is appropriate. Releasing auditable evaluation protocols and aggregate certificates would further support responsible use. I see no substantial ethical objection to the work.

## Reproducibility

The supplied standard-library verifiers, exact arithmetic, pinned input revisions and separation of witness discovery from verification are unusually good. Appendix N explains which checks require external scores. Full reproduction remains dependent on the omitted certificates, public archives and, for some secondary experiments, model inference. I inspected the enclosed source and receipts but did not execute code or access external data.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Strong analytical arguments, careful sharpness claims and appropriate empirical controls; some computational evidence remains unchecked. |
| Excitement | **4.5/5** | The circular identification theorem and common-panel realization are surprising, elegant and relevant to evaluation research. |
| Overall | **4/5** | Conference-quality contribution with clear technical advances; practical significance is more conditional than the mathematical results. |
| Confidence | **4/5** | High confidence in the central reasoning and interpretation, lower confidence in computational results requiring omitted inputs and recent-work priority. |
| Reproducibility | **4/5** | Excellent verification design, subject to availability of the complete evidence package and source archives. |

**Current recommendation: Accept at conference level.** The unresolved issues do not undermine the main theoretical contributions. A convincing histogram-conditioned empirical audit and complete independently checkable certificates could move this toward borderline award consideration.

**Oral presentation potential:** High. The contrast between sixteen inconclusive early columns and two decisive late columns provides an unusually effective opening. The circular-order result and the distinction between successful prediction and logical certification would make a memorable presentation for a broad ACL audience.
