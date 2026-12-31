# What Can a Reward Model Leaderboard Certify About Best-of-\(K\)?

The paper claims that even remarkably rich pairwise evaluation summaries can leave best-of-\(K\) performance unidentified, but that carefully chosen finite-pool accuracy measurements permit surprisingly precise, checkable guarantees.

## Summary

This paper studies an inverse problem in reward-model evaluation. Given a fixed set of scored candidates per question, what can a reader infer about selection accuracy at candidate budgets omitted from a leaderboard?

The authors characterize the information preserved by an idealized collection of aggregate pairwise evaluations, derive minimax recovery and decision guarantees from rounded best-of-\(K\) measurements, and develop a computational proof technique for optimal measurement placement. They apply these results to published tables and archived reward-model scores. The empirical analysis also investigates whether ambiguities actually translate into different model choices or meaningful deployment losses.

I find this a strong submission. Its most interesting contribution is not another demonstration that pairwise accuracy can be misleading, but a precise account of what different disclosures establish, together with constructive methods for improving them. The distinction between uncertainty about a leaderboard and uncertainty about future performance is particularly valuable.

## Strongest contributions

**1. The identification theorem is elegant and substantially stronger than an ordinary counterexample.** Theorem 1 (pp. 2–3) characterizes *all* identifiable averages of functions of binary grade orders under the specified disclosure. The proof convincingly connects rectangle differences, circular grade orders, and the pooled number of mixed-grade wins.

I checked the main argument. Summing rectangle differences recovers differences in row sums modulo \(N\), sufficient to locate passes relative to failures on the circle. Moving a leading pass changes the file total by \(-L/P\) and the grid count by \(-N\), giving the claimed proportionality. The compensating-rotation argument across two questions then establishes necessity, rather than merely exhibiting an ambiguity. The restriction to affine rank weights follows naturally. Appendix A appropriately explains why mixed-grade ties invalidate the converse characterization.

**2. The optimal reporting problem has unusually satisfying technical depth.** Equation (2) gives both a predictor and an adversarial witness. The centered indistinguishable profiles justify the lower bound, including for literal rounding by taking a supremum. The fixed-sum binary realization argument addresses an important potential objection: these profiles need not be artifacts of allowing arbitrary continuous rank grades.

The most original mathematical step, in my assessment, is Appendix C. The common signed extremizer obtained from total nonnegativity makes the noiseless movement argument work simultaneously across targets. The authors correctly avoid extending this monotonicity to noisy observations without proof; indeed, they provide a counterexample. The perturbation argument at lines 305–317 then supplies a credible route to an exact search over noisy designs.

This is a meaningful advance over simply invoking existing optimal-recovery duality. Relative to the closest precedents I know—work questioning pairwise reward-model evaluation, sampled ranking metrics, and classical optimal recovery—the particular finite-pool identification and certified placement results appear novel. I cannot independently establish priority against all the recent 2026 preprints cited.

**3. The empirical work actively tests the limits of the motivating story.** The negative findings are informative: 525 of 589 judge pairs maintain a weak ordering; interpolation already chooses correctly on the masked panels; and the earlier prospective scoring-policy experiment did not favor direct evaluation. These results substantially improve the paper over one presenting only adversarial constructions and favorable examples.

## Most decisive checks from the supplied material

The strongest independently checkable application is the genuine ambiguity at \(K=3\) in Appendix D and `practice2.md`. Using the supplied block sizes and aggregate quality totals, I reconstructed the Moderate and two Strict scores directly. For a block covering ranks \(a+1,\ldots,b\), the contribution of its aggregate quality total \(q\), over the 20 prompts, is

\[
\frac{q}{20(b-a)}
\frac{\binom{256-a}{3}-\binom{256-b}{3}}
{\binom{256}{3}}.
\]

Summing gives approximately **28.57794 for Moderate, 28.52526 for Strict A, and 28.59156 for Strict B**. Thus the claimed reversal is real in the supplied construction, not just an overlap of independently optimized intervals. The common-grade construction is also convincing: the proposed inventory contains \(52+171+1+32=256\) entries totaling \(5200+61+1600=6861\). I did not independently recompute every printed-cell constraint.

Other checks agree with the manuscript:

- Table 3 gives \(5\binom{13}{2}+4\binom42+2\binom62+\binom{17}{2}+\binom42+3=589\) pairs, and the crossing column sums to 64.
- The eleven-column bound in Table 1 implies deterministic regret at most \(2(0.030805)=0.06161\) pp, consistent with line 291.
- The M1 comparison in Table 5 gives \(63.88-60.66=3.22\) pp. M7's displayed values give 0.28 rather than 0.27 pp, a discrepancy consistent with rounding the underlying means separately.

I inspected the supplied design-checker logic, but the compressed certificate trees and coefficient records were not supplied. Consequently I could assess the proof architecture, not independently verify the global optima or uniqueness claims.

## Weaknesses, in priority order

### 1. The sharp numerical design theorem depends on unavailable proof records  
**Severity: moderate; verification limitation rather than an identified mathematical error.**

Theorem 3 is a headline result, and the distinction between ten and eleven measurements at \(T=64\) is numerically close: 0.050428 versus the requested 0.05 pp. Exact arithmetic is consequential here.

The excerpts from `ten.py` and `ten_exact.py` are encouraging. The box splits preserve the ordered-grid constraints, the kernel is explicitly checked, and the upper certificate accounts for both residual and measurement error. However, the actual 497- and 1,582-leaf records, the alternate verifier, and their outputs are unavailable in this review. Appendix I explains their intended availability, so this is not a claim that the authors failed to construct them.

One additional safeguard would be to have the release checker explicitly assert the expected \((T,m,e)\) collection and published placements, rather than relying principally on consistency between supplied records, hashes, and their internally computed radii. In the excerpt, `verify_optimum` reads the tolerance from each record.

Successful independent replay at the stated parameters would largely resolve this concern.

### 2. The practical advantage of optimal placement is narrower than its mathematical advantage  
**Severity: moderate; limited empirical scope.**

The primary masked experiment demonstrates better certification, not better realized decisions. This distinction is correctly acknowledged at lines 439–453. Nevertheless, the practical recommendation needs to remain calibrated to that outcome.

The near-uniform grid improves coverage from 20 to 25 on both principal panels before the optimal grid improves it to 28 and 29. Moreover, the optimum minimizes worst-case curve error, not the number of decisions certified at a particular tolerance. Table 4 also shows cases where ordinary log interpolation reconstructs more accurately on average.

A strong alternative interpretation is that these panels have stable leaders and sufficiently smooth realized curves that several sensible grids work well, while the unrestricted adversarial profile class determines most of the remaining differences in assurance. The study does not establish that practitioners choosing models from existing tables frequently incur losses preventable by optimal placement.

I would report coverage separately on budgets omitted by **both** compared grids, and show the coverage-versus-tolerance curve for the already evaluated panels. This would clarify whether the empirical advantage is robust to the selected decision threshold and differences in directly reported locations.

### 3. The matched-score experiment does not isolate a single mechanism behind pairwise selection loss  
**Severity: minor to moderate.**

The 3.22-point M1 contrast is interesting, but two things change between mean within-question AUC and \(F_{32}\): weighting questions by mixed-pair incidence and emphasizing high ranks. Equation (1) and lines 173–181 explain the first distinction particularly well.

Table 5 already provides a useful intermediate control. At the M1 cap of 1,536, changing AUC to \(F_2\) gains 1.21 pp, and changing \(F_2\) to \(F_{32}\) gains another 2.01 pp. Meanwhile \(F_8\) is only 0.43 pp behind \(F_{32}\). These comparisons deserve more prominence in the main text.

The experiment was selected after observing the contrast, and the bootstrap does not account for that selection. The authors disclose both facts. I therefore interpret it as a useful mechanism demonstration, not confirmatory evidence of a general advantage.

### 4. Some guarantee language could be more precise  
**Severity: minor.**

The minimax theorem is uniform over admissible profiles with \(F_1\) supplied to the reader; it is not an assertion that the same lower bound holds conditional on every particular pass rate. For example, a zero pass rate trivially determines the entire binary curve. Similarly, the adaptive lower-bound argument explicitly concerns deterministic requests (lines 266–271). The abstract should preserve that qualification.

The College Math result should also retain its explicit interpretation as compatibility with modified scalar arrays, not ambiguity among nearby realizable model checkpoints. The main text handles this correctly at lines 211–213.

## Questions for the authors

1. Can the complete exact certificates be independently replayed with an externally fixed tolerance of \(1/20000\), and what are the exact margins separating the optimal grids from the best excluded alternatives?
2. How much of the Table 2 improvement remains when restricting evaluation to the common omitted budgets and varying the regret tolerance?
3. In the College Math construction, what precisely constitutes the source stratum given the absence of a verified slot-to-generator mapping in Appendix F?
4. Can the matched-score bootstrap report paired contrasts for AUC versus \(F_2\) and \(F_2\) versus \(F_{32}\), separating the two mechanisms discussed above?

## Limitations and ethical considerations

The limitations section is unusually effective. It distinguishes fixed-pool inference from generalization, exact expectations from Monte Carlo estimates, and arbitrary compatible rankings from realizable model changes. The comparison with prompt uncertainty in §5.1 is especially important: publishing every budget cannot eliminate sampling uncertainty.

The construction of adversarial rematchings presents some potential for benchmark manipulation. Appendix A responsibly distinguishes deliberate score-dependent choices from random rematching, and the proposed safeguards are appropriate. I see no substantial unaddressed ethical concern.

## Reproducibility

The manuscript provides strong mathematical detail, pinned sources, computational protocols, and unusually useful verification-oriented supplementary excerpts. I could not execute the checkers, inspect the full certificates, validate the prospective analysis locks, reproduce the source-level score joins, or rerun the bootstrap analyses. The distinction in Appendix I between aggregate arithmetic verification and source-level verification is important and should be retained.

## Scores and recommendation

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Convincing analytical arguments, appropriate qualifications, and a credible exact verification strategy. Numerical proof records remain unchecked here. |
| Excitement | **4.5/5** | An unusually clean connection between evaluation methodology, combinatorial identification, and optimal recovery, with actionable consequences. |
| Overall | **4/5** | Conference-quality contribution as submitted. The practical benefit is narrower than the theoretical result, but the latter is independently substantial. |
| Confidence | **4/5** | High confidence in the central analytic reasoning and interpretation; lower confidence in computational claims requiring unavailable artifacts. |
| Reproducibility | **4/5** | Detailed reconstruction and verification procedures, with meaningful dependencies on external data, scoring runs, and the complete proof package. |

**Current recommendation: Accept to the conference.**

**Potential after revision:** Independent verification of the numerical certificates and a clearer presentation of the incremental practical benefit could make this a particularly distinguished evaluation-methodology paper.

**Oral presentation potential:** High. Figure 1 provides a memorable opening, the identification result rewards technical explanation, and the empirical finding that improved guarantees need not improve actual choices gives the paper an unusually balanced and useful conclusion.
