# Which Reward Model Wins at 32? What Pairwise Scores and Short Tables Can Certify

**Core claim:** On fixed candidate pools, even exceptionally detailed pairwise evaluations can leave the best reward model at a larger selection budget unidentified, whereas appropriately placed, rounded selection-accuracy measurements can certify the winner.

## Summary

The paper studies what a reader can infer about best-of-\(K\) selection accuracy from incomplete reward-model evaluation reports. Its starting point is a striking GPQA construction: two assignments of reward scores preserve the originally evaluated pairs, additional distributional and comparison summaries, and all 208 rounded accuracies through \(K=16\), yet produce opposite winners at \(K=32\).

The paper then characterizes precisely which averages are identifiable from pooled totals of all balanced pairings under strict rankings. It develops an optimal-recovery framework for estimating missing selection accuracies, bounding decision regret, and choosing where to place a limited number of reported columns. Finally, it investigates actual ranking changes across public evaluation panels, audits two published tables, and tests alternative reporting designs on masked mathematics and translation evaluations.

I find this a strong and unusually careful contribution. Its principal achievement is distinguishing **what an evaluation report logically establishes from what it happens to predict correctly**. The theoretical results are more compelling than the evidence for changing practical model-selection behavior, a distinction the authors generally handle well.

## Strongest contributions

**1. The identification theorem is genuinely interesting.** Theorem 1 goes substantially beyond demonstrating that pairwise accuracy and reranking accuracy can disagree. It characterizes all identifiable averages of functions of binary grade orders, even when the reader knows which balanced matching produced each pooled total. The circular-order invariant gives a memorable explanation of the remaining information loss.

The closest precedents I know include work on sampled ranking metrics, particularly Krichene and Rendle (2020), and classical optimal recovery from noisy linear information. The finite-population rank-weight formula itself is appropriately credited. The characterization under exhaustive indexed matching totals appears distinctly new relative to these precedents. I am less certain about novelty relative to the very recent 2026 preprints discussed in §7, which I could not independently inspect.

**2. The GPQA example connects an abstract impossibility to an unusually strong observation model.** Preserving the scores involved in the original comparisons, rather than merely their aggregate accuracy, matters. The additional preservation of conditional score multisets and every balanced pooled comparison total makes several obvious objections ineffective. Appendix A also gives a meaningful same-generator sensitivity analysis.

**3. The positive results are actionable and mathematically connected to the negative ones.** The paper does not stop at nonidentification. Equation (1) provides a common representation for the recovery problem, reporting recommendations, and empirical audits. The distinction between an attainable ambiguity and overlapping conservative intervals (§4.2) is particularly important.

**4. The empirical reporting is refreshingly candid.** The paper reports that all five released PPE winners transfer, that interpolation succeeds on the masked panels, that the translation replication fails, and that an earlier prospective evaluation strategy produced null or negative results (Appendix M). These observations materially improve the credibility of the paper.

## Technical assessment and checks

**The most decisive check I could perform from the supplied material was the positive GPQA certificate.** From Equation (1), the relevant weights give

\[
2F_{31}-F_{30}-F_{32}=\frac{x_2-x_3}{496}.
\]

Thus the maximum error per judge, in percentage points, is \(100/496+0.015\), including rounding. The supplied `verified_three.json` gives extrapolated values of 48.15 and 47.46 for the two leading judges using columns 30 and 31, with the other judges below them. Consequently the guaranteed margin is

\[
0.69-2(100/496+0.015)=0.25677\ldots\text{ pp}.
\]

The three-column calculation likewise gives \(0.69-2(100/4960+0.035)=0.57968\ldots\) pp, consistent with the exact receipt. These are valid finite-panel guarantees, not statistical predictions.

I also checked the main steps of Appendix C. The four-edge matching differences recover differences of pass win counts modulo \(N\), sufficient to reconstruct the circular grade arrangement. Comparing compensating rotations on two independently chosen rows establishes the constant-increment condition. The linear-weight corollary follows by exchanging grades in the tail. I found no substantive gap in this proof.

Appendix G's centered-box duality and balanced binary realizability argument are convincing. The randomized regret bound correctly accounts for the selected judge's own estimation error. Appendix H's common signed extremizer and parity argument provide a credible analytic basis for the grid-search pruning rule, including the important qualification that its direct monotonicity conclusion is noiseless.

The supplied GPQA receipts are internally consistent: the two endpoint margins equal \(11.5/512=2.24609375\) pp, and the rematching guarantee is \((139-11)/2560=5\%\). Table 3 also sums to 589 judge pairs and 64 crossings. These checks do not independently establish the underlying data-dependent certificates.

## Priority-ordered weaknesses

### 1. Several central computational claims remain incompletely verifiable from the supplied evidence — moderate evidentiary concern

Theorem 3 is partly a computer-assisted proof, not merely an illustration of the analytic theory. Appendix H explains a sensible certificate structure, but the supplied excerpts omit the actual search partitions, rational witnesses, and `ten_exact` verifier. I therefore could not establish the claimed global optima or uniqueness. This matters particularly at \(T=64\), where the ten-column error of 0.050428 pp narrowly misses the specified threshold.

Similarly, the supplied GPQA checkers and ordinals clarify how to reproduce the construction, but the pinned public inputs are unavailable here. The two synthetic rubric panels, publication-table inputs, and associated endpoint certificates are also outside the enclosed material. I could assess the methods, not verify the 246-of-247 result independently.

This is a limitation of the evidence available for this review, **not a finding that the certificates are invalid**. Successful independent replay of these checks would substantially strengthen my confidence.

### 2. Improved certification has not yet demonstrated improved selection — moderate scope limitation

The mathematics results in Table 2 establish that column placement can increase the number of decisions certified within a specified tolerance. They do not establish that the resulting recommendations are better. All four mathematics/reasoning panels retain the same leader from two onward; Appendix E establishes the analogous persistence on the translation assessment panels. Consequently, success of interpolation in these experiments is largely explained by stable underlying rankings.

The strongest alternative explanation for the empirical results is therefore that the proposed grids tighten worst-case bounds around decisions that are already easy, while potentially remaining inconclusive precisely where choosing a judge is difficult. The IFEval example, where the leader actually changes, makes this concern concrete.

The conclusion acknowledges this limitation. Nevertheless, the practitioner-facing contribution would be considerably stronger with a direct evaluation of certification and abstention on the existing crossing cases, clearly labeled retrospective. This does not require more benchmarks.

### 3. The role of printing precision deserves clearer separation from column placement — moderate

The GPQA example establishes ambiguity at the chosen precision, not under exact agreement of the first sixteen accuracies. The supplied `verified_sixteen.json` illustrates how consequential this distinction is: at \(K=16\), the two unrounded judge differences are approximately 1.96906 and 1.95018 pp. Their separation is close to the maximum 0.02 pp compatible with identical two-decimal reports for both judges.

Indeed, these particular witnesses would be distinguished by reporting three decimal places in percent, even at \(K=3\). This does not invalidate the construction or establish that higher precision generally resolves the problem. It does suggest that reporting precision is an important competing intervention.

The paper correctly fixes precision in its design objective. I would nevertheless like to see whether the qualitative advantage of late columns survives a modest precision change, and a clearer distinction between the precision-dependent GPQA example and the structural nonidentification theorem.

### 4. Some practical interpretations could be sharpened — minor

Theorem 3 optimizes worst-case absolute reconstruction error, not the number of certified winners for a given collection of judges. The empirical difference between these objectives deserves more emphasis. Likewise, Figure 3's “largest compatible loss bound” could be read as an attainable loss on the actual panel, although the separate-profile relaxation need not be jointly sharp. The qualifications in §4.2 and Appendix N should be carried into that caption.

The signed-difference audit should also explicitly state its subtraction convention: Appendix I reports 22 positive and zero negative certified signs, while §6.1 describes examples as losses.

## Questions for the authors

1. Can the complete grid certificates and both synthetic rubric panels be verified through a documented, standalone offline command? In particular, where is the \(K=3\) two-panel realization checked?
2. On the existing IFEval panel, how do the designed and powers-of-two grids compare in certified decisions and abstentions around the actual leadership changes?
3. Does increasing printed precision materially change the GPQA ambiguity or the optimal column-count thresholds? A sensitivity calculation would suffice; a new global search is not necessary.
4. For readers who additionally know the pass-count histogram, how much would the unrestricted masked-table bounds tighten using the majorization constraints from Appendix J, without imposing monotonicity?

## Revision suggestions

- Include a compact evidence map linking each headline numerical claim to its inputs, certificate, verifier, and required external resources.
- Report certification coverage alongside actual losses and the cost of resolving abstentions, especially on panels with changing leaders.
- Quantify the benefit of the recommended rank-profile release: because the weights in Equation (1) are nonnegative and sum to one, rounding every rank mean to within \(\epsilon\) guarantees error at most \(\epsilon\) simultaneously at every budget. This is a particularly simple practical takeaway.

## Limitations and ethical considerations

The limitations section is unusually substantive. Fixed scores, uniform sampling without replacement, arbitrary hypothetical score orders, and the distinction between finite-panel and population conclusions are all explicitly addressed. The paired prompt-cluster bootstrap and disclosure of overlapping panels are appropriate safeguards.

The constructions could potentially inform leaderboard manipulation, but the paper responsibly distinguishes adversarial existence from realistic frequency. The GPQA uniform-rematching calculation is a useful counterweight. I see no overriding ethical concern.

## Reproducibility

The pinned revisions, exact-arithmetic checkers, explicit tie conventions, and separation of arithmetic verification from source reconstruction are strengths. The supplied `shape.py` and `table_audit.py` also make the distinction between feasible primal profiles and dual bounds concrete. I inspected these excerpts but did not execute them. Full replication of the computational proofs and empirical analyses requires the omitted package components and public inputs.

## Scores and recommendation

| Criterion | Score | Rationale |
|---|---:|---|
| Soundness | **4/5** | Strong analytic arguments and careful empirical qualifications; significant computational certificates remain unchecked here. |
| Excitement | **4.5/5** | A surprising identification theorem, memorable construction, and useful positive recovery results. |
| Overall | **4/5** | Conference-level contribution with clear theoretical and methodological value. |
| Confidence | **4/5** | High confidence in the central reasoning; less certainty about computational optimality and recent competing work. |
| Reproducibility | **4/5** | Excellent verification design and documentation, conditional on availability of the complete artifacts. |

**Current recommendation: Accept at conference level.** The paper establishes a worthwhile result even if its reporting designs never outperform interpolation in realized selection accuracy. Its contribution is the ability to distinguish a justified decision from a successful guess.

**Potential after revision:** Stronger evidence on genuinely changing leaderboards and independent verification of the computational certificates could elevate this toward borderline award consideration.

**Oral presentation potential:** High. The contrast between sixteen inconclusive early columns and two decisive late columns is an excellent opening, and the circular-order characterization provides an unusually accessible explanation of a technically substantial result.
