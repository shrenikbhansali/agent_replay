# Which Reward Model Wins at 32? What Leaderboards Can Certify

The paper claims that pairwise reward-model leaderboards can leave best-of-\(K\) decisions fundamentally unidentified, but that carefully chosen, rounded selection accuracies can certify those decisions on fixed candidate pools.

## Summary

This paper studies what a reader can infer about reward-model selection from incomplete evaluation reports. It separates three questions: whether changing pairwise opponents can change a leaderboard, whether pooled comparison results determine selection performance, and whether a short table of selection accuracies suffices to choose a judge at an unreported budget.

The authors construct striking counterexamples on GPQA, characterize the information preserved by exhaustive balanced pairwise testing (Theorem 1), and formulate recovery of missing best-of-\(K\) accuracies as a linear optimization problem. They derive minimax decision guarantees and report computer-assisted optimal reporting grids. They then investigate practical consequences using archived evaluations, two published numerical tables, masked reporting experiments, and held-out judge-selection studies.

My overall assessment is positive. The paper makes a substantive theoretical contribution and, unusually for a paper centered on impossibility results, investigates whether its worst cases actually matter. The most important remaining issues concern verification of computer-assisted claims and the relationship between certification improvements and practical decision quality.

## Strongest contributions

**1. A genuinely informative identification theorem.** Theorem 1 (pp. 3–4; Appendix C) goes considerably beyond demonstrating that pair accuracy and reranking accuracy can disagree. The characterization
\[
f(y)=aC(y)+b([y])
\]
identifies *all* recoverable averages of functions of the binary grade order under the specified observation model.

I checked both directions. Exchanging opponents recovers differences of pass-row sums modulo the number of failures, which suffices to locate passes in cyclic gaps. Averaging assignments recovers the aggregate complete-grid win count. Conversely, compensating rotations on two rows force constant increments for rotations beginning with the same grade. The full-cycle constraint then gives the claimed decomposition. The argument for affine rank weights also follows. The strict-order and pooled-total assumptions are essential and appropriately acknowledged.

The closest precedents I know are Krichene and Rendle's analysis of sampled recommendation metrics and work on the relationship between pairwise reward-model evaluation and reranking. The finite-pool selection formula itself is established prior work, as the authors acknowledge. I do not recall an equivalent characterization of recoverable nonlinear statistics from indexed balanced matching totals. My novelty assessment is necessarily less certain concerning the recent 2026 manuscripts cited in §7.

**2. Constructive, rather than merely qualitative, ambiguity.** Result 1 is impressive. It preserves substantially more information than a conventional counterexample involving two judges with identical AUC. The independence of the two permutations follows because the score edits avoid every slot involved in the rematching construction. Appendix B also addresses the natural objection that incomplete answer coverage alone explains the phenomenon.

The numerical receipts are internally consistent: a base advantage of 139 decisions, with eleven allocated to the runner-up, gives \(128/2560=5\%\). The fractional parts in `verify_joint.json` imply a minimum winning gap of \(27-5/6=157/6\) rows, or approximately 5.11 pp. The two sixteen-column completions each yield an 11.5-row advantage, or 2.2461 pp. The supplied verification code checks meaningful invariants rather than merely comparing the claimed final scores.

**3. A useful positive result with an independently checkable example.** My most decisive check was reconstructing the GPQA certificate in §4.1. Equation (1) gives exactly
\[
F_{29}-3F_{30}+3F_{31}-F_{32}=(x_4-x_3)/4960.
\]
The residual and rounding allowances therefore total \(100/4960+0.035=0.0551613\) pp per judge. The printed values yield 48.14 and 47.45, establishing a lead of at least \(0.579677\) pp. The other supplied centers are indeed lower.

In fact, **two late columns already suffice** on this example:
\[
2F_{31}-F_{30}=F_{32}+(x_2-x_3)/496.
\]
The corresponding centers are 48.15 and 47.46, and the per-judge error is at most \(100/496+0.015\) pp. The certified lead remains above 0.256 pp, including consideration of the other judges in `verified_three.json`. This strengthens the paper's illustration; it does not contradict the stated sufficiency of three columns.

**4. Unusually candid empirical evaluation.** The paper reports the near absence of random GPQA reversals, failed prospective tests, successful simple interpolation, and negative matched-cost experiments. These are important checks against interpreting adversarial constructions as evidence of widespread practical failure.

## Priority-ordered weaknesses

### 1. The strongest computational claims are only partially verifiable from the supplied material — moderate

The analytic argument in Appendix H is sophisticated and appears sound. In particular, the common signed extremizer follows from total nonnegativity, coordinatewise sign agreement of interpolation residuals, and equality in the summed dual bounds. The perturbation used to extend noiseless lower bounds to rounded reports also appears valid.

However, Theorem 3 additionally requires exhaustive coverage of the discrete design space, valid rational witnesses on every terminal region, and matching upper certificates. The supplied `release_check.py` delegates these tasks to an unavailable module and certificate files. I therefore cannot independently establish the reported optima, uniqueness, or precise column thresholds. This matters especially because the 64-slot ten-column error of 0.050428 pp is quite close to the proposed 0.05 pp cutoff.

Similarly, the GPQA rematching receipt is not itself the base-and-switch certificate consumed by `verify_gpqa.py`. The sixteen-column ordinals are supplied, but reconstructing their meaning requires the pinned archive. The numerical inputs and synthetic panels for the published rubric audit are not enclosed either.

Appendix N clearly distinguishes these verification layers, which is good practice. This is an evidentiary limitation of the material available for this review, not evidence that the computations are incorrect.

### 2. The practical value of better grids is principally certification, not improved selection — moderate

Table 2 demonstrates a real improvement in the number of certified decisions. Indeed, removing the five displayed budgets gives 15 versus 23 certified omitted decisions on M1 and 15 versus 24 on M7. Even accounting for the different displayed sets, there must be a net improvement of at least four and five decisions respectively on the 22 budgets omitted by both grids.

But the masked evaluations provide little evidence that the additional certainty translates into better choices. Table 3 reports zero worst loss from choosing the \(F_2\) leader on all four corresponding panels, to displayed precision. Appendix E reports stable assessment leaders throughout the translation budgets. These are particularly favorable circumstances for carrying forward an early winner. The success of interpolation is therefore less informative about extrapolation through genuine leader changes than it might initially appear.

The failed WMT22 replication (§6.2) further limits the empirical case for recommending designed grids over conventional ones. The paper appropriately reports this failure, and I would not require a positive result. I would, however, separate the evidence for **smaller certified uncertainty** from evidence for **better realized decisions** more prominently.

### 3. The comparison with prompt uncertainty does not directly establish which uncertainty dominates judge choice — moderate to minor

The eight-of-120 finding (lines 579–585) compares individual profile recovery radii against a bootstrap maximum over judges and budgets within each panel. Appendix K explicitly distinguishes this from the paired-gap bootstrap, so the calculation is not presented as a formal winner-change test.

Nevertheless, the broader conclusion that prompt uncertainty usually dominates deserves qualification. A common prompt-difficulty component can substantially change every judge's accuracy while barely changing their differences. Conversely, the independent-profile reporting bounds can admit competing endpoints that are not jointly feasible. These effects need not operate in the same direction.

The more decision-relevant analysis would compare reporting uncertainty in leading-judge contrasts or regret against simultaneous *paired* prompt uncertainty on those contrasts. This would better connect §4.2's population-regret discussion to the empirical recommendation in §8.

### 4. The paper is somewhat overextended — minor

The matched-cost policy experiments, directional forecasts, sparse edits, monotonicity envelopes, and optimal design search could each support a substantial separate discussion. Their accumulation obscures the particularly clean connection between Theorem 1, the GPQA ambiguity, and the reporting certificates. The empirical conclusions would be easier to retain if the main text more clearly distinguished primary evidence from exploratory extensions.

## Questions for the authors

1. Can the complete rational design certificates and their independent verifier be made available for review, especially the binding lower bounds for \((64,10)\) and \((32,9)\)?
2. How often does reporting uncertainty exceed paired prompt uncertainty for the leading competitors, rather than for individual accuracies?
3. On the masked panels, how many certified decisions specifically validate the interpolation choice? What are the corresponding worst-case losses for interpolation rather than the minimax selector?
4. For the published rubric audit, can readers inspect the complete synthetic witnesses for the \(K=3\) reversal? The supplied publication-check driver directly checks abstention there, which alone does not establish actual ambiguity.

## Specific revision suggestions

- Include the two-column GPQA calculation, or explain the pedagogical preference for three.
- Report performance on the common omitted budgets alongside Table 2 and distinguish certification coverage, reconstruction error, and realized selection regret.
- State the arbitrary-mixture and exact-\(F_1\) assumptions adjacent to the principal grid thresholds. The optimality claim is for a particular information and precision model, not a universal reporting-cost optimum.
- Make the distinction between the actual PPE comparison rule, average within-row AUC, and \(F_2\) especially prominent when introducing §5. Their different row weightings explain some apparently conflicting outcomes.

## Limitations and ethical considerations

The limitations section is unusually effective. In particular, the paper does not imply that trained reward models commonly undergo the constructed extreme score exchanges or that benchmark organizers deliberately manipulate opponents. The reported random-rematching probability is conditional on a specified sensitivity distribution, not an estimate of misconduct.

The main foreseeable risk is misuse of the constructions to discredit otherwise informative evaluations or to engineer favorable comparisons. Publishing the exposure constraints, scoring conventions, and auditable reporting recommendations substantially mitigates this concern. The proposed certificates also should not be interpreted as validating the underlying grades or guaranteeing deployment safety.

## Reproducibility

The pinned inputs, exact arithmetic, explicit tie handling, prompt clustering, and separation of witness discovery from verification are strong features. Static inspection of the supplied GPQA checkers and table auditor supports the claimed verification strategy. I also independently recover 589 judge pairs and 64 crossings from Table 3.

I could not execute the checks, reconstruct the external scored panels, inspect the complete optimality certificates, verify the publication transcripts against their sources, or replicate the bootstrap estimates. The reproducibility assessment reflects both the unusually detailed design and these outstanding dependencies.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | 4/5 | Strong analytic arguments and appropriate distinctions between guarantees and observations; important computational claims remain independently unchecked. |
| Excitement | 4.5/5 | The circular identification result and simultaneous real-panel constructions are surprising, technically elegant contributions. |
| Overall | 4/5 | Conference-quality contribution with a meaningful positive methodology and appropriately tempered empirical conclusions. |
| Confidence | 4/5 | High confidence in the central mathematical assessment; lower confidence in computational optimality and the most recent prior work. |
| Reproducibility | 4/5 | Excellent verification architecture and documentation, conditional on access to the complete referenced artifacts. |

**Current recommendation: Accept at conference level.** The theoretical contribution is sufficiently valuable even if better reporting grids rarely change the empirical winner. I would reconsider this recommendation if independent verification invalidated the central GPQA witnesses or design certificates.

**Potential after revision:** Borderline award-level if the computational claims are fully verified and the decision-level uncertainty comparison sharpens the practical conclusions.

**Oral presentation potential:** High. The contrast between sixteen apparently informative columns that leave opposite winners possible and a tiny late-budget report that proves the correct choice is memorable, accessible, and supported by substantial mathematics.
