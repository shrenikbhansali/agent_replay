# When Does a Best-of-\(K\) Leaderboard Determine the Winner?

The paper claims that one can sharply determine which reward-model comparisons follow logically from a partially disclosed finite-pool leaderboard, and that surprisingly little additional information about the graded answers can substantially improve identification.

## Summary

The paper studies selection from a fixed pool of \(T\) graded answers to each question. A judge assigns scalar scores, \(K\) answers are sampled uniformly without replacement, and the highest-scoring answer is selected. The expected accuracy \(F_K\) is a known linear functional of the mean grades at each score rank.

The central contribution is a characterization of the rank-grade profiles that multiple judges can simultaneously realize on common binary-graded answers. This turns identification of a leaderboard winner into a collection of linear programs, with both certificates of superiority and witnesses of ambiguity. Knowing the fraction of questions with at least one passing answer produces a particularly simple constraint.

The authors apply these results to 16 archived panels, construct contrasting completions of an actual GPQA evaluation, audit two published tables, and investigate the design of reporting grids. The empirical finding is nuanced: interpolation selects every archived winner at the 515 omitted budgets, but the short reports logically establish only 251 of those choices. Coverage increases that number to 316, and the full pass-count histogram to 377.

I consider this a strong theoretical evaluation paper with unusually careful distinctions between prediction, identification, and sampling uncertainty. Its main limitation is the distance between unrestricted mathematical compatibility and uncertainty that a practitioner actually needs to resolve.

## Strongest contributions

**1. The common-answer realization result is the right theorem for the problem.** Theorem 1 (pp. 3–4) addresses a genuine obstacle to interpreting separately optimized accuracy intervals. Without simultaneous realizability, overlapping intervals need not imply a possible reversal.

I checked the flow argument. For \(N\) rows, rank degrees \(Nx_i\) and row degrees \(m\), the minimum contribution of each row to the relevant cut is indeed \(\min(m,r)\). The sorted-prefix inequalities therefore suffice by integral flow. Repeating the construction for each judge on the same labeled passing slots establishes joint feasibility without requiring common score orders. The adjacent-integer construction then correctly maximizes every capacity constraint simultaneously. Conditioning on positive pass counts yields precisely the ceiling \(x_i\le C\), not merely a necessary relaxation.

This is an elegant application of classical Gale–Ryser realization and majorization rather than a new general matrix theorem. The contribution is recognizing the exact implication for leaderboard comparisons, including the sharp regret formula (5).

**2. The paper provides unusually interpretable certificates.** Sections 2.1 and 4.1 show that useful conclusions need not depend on trusting an optimizer.

My most decisive independent check was the GPQA extrapolation. Equation (1) gives

\[
F_{31}=\frac{31x_1+x_2}{32},\qquad
F_{30}=\frac{465x_1+30x_2+x_3}{496}.
\]

Consequently the stated residual \((x_2-x_3)/496\) is correct. From the printed columns, the guaranteed lead is

\[
0.69-2(100/496+0.015)=0.25677\ldots\text{ pp}.
\]

The third-column calculation likewise gives \(0.57967\ldots\) pp, consistent with `verified_three.json`.

For M7, subtracting the two reported bounds gives a guaranteed lead, in percentage points, of

\[
19.52890625-\frac{7}{32}C_{\%}.
\]

At \(C_{\%}=61000/733\), this is approximately \(1.3246\) pp; even at 84% it remains \(1.1539\) pp. This establishes the claimed positive result directly from the disclosed numbers and illustrates why coverage matters.

**3. The empirical presentation is admirably candid.** The paper does not conceal the perfect performance of interpolation, the absence of changed choices, the concentration of the 20 newly resolved above-band cases on two related panels, or the failed WMT transfer. The distinction between 58 measured leads exceeding the band and only 15 histogram-based guaranteed leads exceeding it is especially important.

**4. Several appendices contain substantial additional results.** The circular-order characterization in Appendix D and the optimal-recovery and grid-placement arguments in Appendices H–I are technically interesting. I found the signed-extremizer argument in Appendix I convincing on inspection. The numerical grid optimality claims additionally require the finite certificates, which I could not inspect.

Relative to the closest precedents I know, the finite-pool expectation formula, binary matrix realization, and noisy linear optimal recovery are established techniques. The paper's advance over work relating evaluator agreement or ROC behavior to best-of-\(K\) selection is the report-specific, finite-budget identification problem with common answers and explicit rounding. I cannot independently establish priority against all the recent 2026 references.

## Priority-ordered weaknesses

### 1. Moderate: The prevalence of ambiguity at the original evaluation size remains unknown

The paper correctly states that its negative results generally allow replication (lines 267–271, 395–399; Appendix L). This is not a flaw in Theorem 1. It is, however, a consequential limitation of the empirical interpretation.

A benchmark reader often knows the number of questions, and sometimes the actual answer pool. The supplied counterprofiles can require a much larger number of rows. Thus 264 and 138 are not established counts of reversals available on the original evaluations. Figure 1 provides an excellent stronger witness, but for a different disclosure pattern: the first sixteen columns, rather than the powers-of-two table including \(T\).

The fixed-size issue is substantive rather than merely technical. For example, on M7 the printed Skywork \(F_{32}=73.56\%\) and 733 questions imply between approximately 539.158 and 539.231 top successes under the specified rounding. No integer lies in that interval. A fixed-size investigation cannot simply require integral rank degrees and disregard ties; that would exclude even the observed evaluation.

The evidence that would most improve my assessment is a targeted fixed-row analysis of the consequential ambiguities, particularly the M1/M7 omissions at 20–29 or the large-loss IFEval example. Feasible score assignments preserving actual row grades, or informative bounds incorporating the observed tie structure, would establish how much of the unrestricted ambiguity survives realistic side information.

### 2. Moderate: The practical value of certification is narrower than the magnitude of the counts suggests

The 515 omissions are highly dependent decisions, not 515 independent opportunities to discover a poor judge choice. The denominator checks out: \(11(26)+4(57)+1=515\). But only seven omissions have disjoint neighboring leader sets (lines 352–354). At the others, a common endpoint leader necessarily remains a leader under either positive-weight interpolation rule. Table 3 and Appendix L further report that 517 of 525 stable judge pairs satisfy a simple cumulative-sign condition.

The strongest alternative explanation for the empirical results is therefore that the archived judges have unusually stable realized orderings, while the unrestricted feasible sets admit highly irregular alternatives. Appendix K reinforces this interpretation: disclosing judge-specific upward-variation bounds raises certification to 461.

The authors acknowledge this and appropriately avoid claiming improved deployment. Nevertheless, the paper would benefit from making the practical objective more explicit: **certification is valuable here as an audit of what a publication establishes, not as an empirically superior selection policy.** The exploratory call-cap results in Appendix N concern a different decision problem and should not be interpreted as evidence for the latter.

### 3. Moderate-to-minor: The uncertainty comparison needs a sensitivity assessment

The paired, within-panel maximum-deviation bootstrap is a sensible way to avoid treating neighboring budgets or judge comparisons as independent. I also agree with the conditional implication that the population lead is at least \(\ell-b\) on the stated simultaneous-coverage event.

However, the particularly memorable result that coverage resolves all 58 above-band signs depends on estimated thresholds, retrospective selection of summaries, and only three panels contributing those signs. The saved classifications are not evidence that the threshold membership is stable under bootstrap Monte Carlo variation or modest changes in resampling specification.

I would report the distances \(g-b\) and \(\ell-b\) around the relevant boundaries, particularly for the 20 newly certified cases, and the sensitivity of the counts to the estimated band. This is more informative than adding unrelated benchmarks. The identification guarantees themselves would remain unchanged.

### 4. Minor: Clarify strict identification at rounding boundaries

The main definition requires winning strictly in every compatible evaluation. The closed-interval LP handles ordinary positive and negative margins correctly, and Appendix L explains the supremum argument for literal rounding. At a zero margin, however, the two conventions can differ.

For example, take \(T=3\), exact \(F_1=0.500025\), and reported \(F_2\) values of 70.01% and 40.00%. Under ties-to-even rounding, the first judge has \(F_2>0.70005\), hence \(x_1\ge3F_2-1.500075>0.600075\). The second has \(x_1\le1.5F_2\le0.600075\). The winner is strict despite equality of the closed limiting endpoints.

The supplied `joint_audit.py` appropriately labels equality as `boundary`, and Appendix L states that no census case encounters it. This is therefore a qualification to the general “exact test” language, not a challenge to Table 1.

## Questions for the authors

1. For the 20 M1/M7 cases resolved by coverage, how many table-only reversals can you construct at the actual row counts with common archived grades?
2. How much do the 316 and 377 counts depend on knowing \(F_1\) exactly rather than at the same display precision as the other columns?
3. How close are the above-band classifications to their bootstrap thresholds? What strata and cluster weights were used for the PPE resampling?
4. Does the general reader intend to resolve literal-rounding boundary cases or deliberately return an inconclusive result there?

## Reproducibility

The supplied code is encouraging. In particular, `shape.py` verifies primal profiles and dual values separately, and `crosscheck.py` independently reconstructs the histogram support bounds. The exact arithmetic treatment of interpolation in `decisions.py` is sound. The GPQA receipt gives the expected \(11.5/512=2.24609375\) pp opposing leads and is consistent with Figure 1.

I could inspect but not execute these checks. The supplied material does not contain the underlying census arrays, compressed endpoint and histogram witnesses, GPQA swap ordinals and public score files, complete grid-search certificates, or all published-table inputs. Consequently I could not independently regenerate Table 1, verify the individual GPQA exchanges, reproduce the bootstrap, or establish numerical optimality in Table 2. The aggregate receipts support internal consistency but do not replace those checks. Appendix O clearly distinguishes several of these dependencies.

## Limitations and ethical considerations

The limitations section is unusually good. The results concern fixed scalar scoring and uniform sampling without replacement, not fresh generation, changing candidate distributions, or joint reranking. The authors appropriately avoid attributing errors to the audited publications.

The principal ethical risk is overinterpreting a mathematically certified advantage as evidence of better real-world performance, especially in the wording comparison involving language varieties. The text largely avoids this. Reporting paired uncertainty alongside full curves or rank profiles is a sound recommendation.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Strong central proofs and independently checkable examples; remaining qualifications concern scope and computational verification. |
| Excitement | **4/5** | Elegant and useful connection between combinatorial realization and NLP evaluation, with a memorable disclosure result. |
| Overall | **4/5** | Conference-quality contribution despite limited demonstrated decision impact. |
| Confidence | **4/5** | High confidence in the central reasoning; less certainty about unavailable computational evidence and recent novelty. |
| Reproducibility | **4/5** | Detailed protocols and credible exact verifiers, although the complete evidence package was not available for this review. |

**Current recommendation: Accept at conference level.** The identification theorem and concrete reporting certificates justify publication independently of any improvement in model selection.

**Potential after revision:** Stronger evidence about fixed-size ambiguity and uncertainty-threshold sensitivity would make the empirical contribution substantially more compelling.

**Oral presentation potential:** Good. The contrast between sixteen insufficient early columns and two sufficient late columns is an excellent opening, and the coverage result is accessible to a broad evaluation audience. I would center the presentation on those examples and the common-answer theorem rather than the many secondary analyses.
