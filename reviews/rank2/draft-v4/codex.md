# Every Reward Model Ranking from the Same Answers, Twice

The paper claims that, on a fixed public reward-model benchmark, every pairwise leaderboard can coexist with every best-of-32 leaderboard under remarkably strong disclosure constraints, and develops methods for determining when incomplete evaluation reports nevertheless certify a deployment decision.

## Summary

The paper separates two sources of ambiguity in reward-model evaluation: the choice of opponents in a pairwise test and the information about within-question rankings lost by aggregating comparisons. On PPE's GPQA panel, it constructs arbitrary rankings of 13 judges by rematching existing comparisons, and independently by exchanging undisclosed scores between equally graded answers. It then characterizes what exhaustive balanced pairing identifies, derives minimax recovery and decision guarantees for partially reported best-of-\(K\) curves, and proposes optimal reporting grids.

The empirical sections examine how often these possibilities matter on existing benchmarks, whether alternative evaluation objectives improve held-out selection, and what readers can certify from published and deliberately masked tables.

**Overall assessment:** This is an unusually substantive evaluation paper. Its most compelling contribution is not that pairwise and best-of-\(K\) rankings can disagree, but that it characterizes exactly what very strong comparison disclosures fail to determine and turns that negative result into constructive reporting guidance. I recommend conference acceptance, subject to some important qualifications about verification and empirical interpretation.

## Strongest contributions

### 1. A striking, carefully delimited nonidentification result

Result 1 (pp. 2–3) is substantially stronger than an example of ranking reversal. The same opponent assignment applies to every judge, and the second construction preserves the displayed scores, empirical score distributions by grade, and indexed pooled totals under every balanced pairing. The independence of the two constructions is essential and convincingly explained.

The authors also distinguish existence from likelihood unusually well. The approximately 1.4-per-million random overtake probability on GPQA (§5.1) is an important counterweight to the adversarial construction. Lines 211–216 explicitly disclaim both checkpoint realizability and evidence of manipulation.

### 2. The identification theorem is elegant and convincing

Theorem 1 (§3.2) is my favorite result. The indexed pairing totals carry considerably more information than aggregate AUC, yet their precise limitation has a simple characterization: an identifiable additive statistic must be a linear function of the complete comparison count plus a function of the circular grade sequence.

The proof appears sound. In particular, the modular recovery of relative pass locations does not require identifying the individual comparison matrix. The necessity argument using compensating rotations on two rows is equally clean. Appendix E appropriately demonstrates why the strict-score assumption matters.

Relative to Krichene and Rendle (2020), which established serious inconsistencies of sampled recommendation metrics, this goes beyond showing that rankings may change: it characterizes the information retained under an entire family of indexed observations. The optimal-recovery framework itself is established machinery, acknowledged in Appendix F. The specialization to finite reward-model rankings and the placement problem seem genuinely interesting. I am less certain about priority relative to the very recent 2026 preprints cited in §7, which I could not independently inspect.

### 3. The positive results make the paper useful

Equation (1), the interval certificates, and the distinction between a conservative bound and an attainable ambiguity form a coherent practical contribution. The published rubric audit (§6.1, Appendix H) is particularly persuasive in design: it combines a generic relaxation, protocol-specific information, and purported matching examples where the ambiguity remains.

The paper deserves credit for reporting that interpolation already selected correctly on the masked panels, that the translation replication failed, and that an earlier evaluation-budget experiment produced null or negative results. These materially improve the credibility of the empirical discussion.

## Technical checks

**The most decisive check I could perform was reconstructing the logic connecting the two GPQA certificates**, including inspection of the three supplied verification programs.

- For the pair ranking, 12 rivals receiving increments \(0,\ldots,11\) leave a first-place gap of \(139-11=128\), or exactly \(128/2560=5\%\). The sharpness argument is valid conditional on the reported minimum attainable ordered-pair bound of 139.
- For best-of-32, the proposed floor ladder requires at most \(\max(241-198,246-203)=43\) swaps. Distinct consecutive integer parts guarantee strict order despite fractional tie credits. The reported minimum lead of \(157/6\) rows corresponds to approximately 5.11 pp.
- A same-grade extreme-score exchange between rows with equal pass counts changes the balanced comparison totals by equal and opposite amounts. `verify_joint.py` checks both display-side conventions, frozen slots, strict endpoint crossings and exact tie-averaged changes. The independence of judge columns justifies combining the separately verified placements.
- Figure 1's two endpoint differences are both 11.5 rows, giving \(100(11.5/512)=2.2461\) pp deterministic regret and half that as a randomized lower bound.

I also checked the logic of the centered LP dual in Appendix F, the balanced binary realization argument, and the sign argument for moving noiseless observations in Appendix G. I found no substantive mathematical error in these arguments. The census arithmetic is consistent: Table 3 contains 589 within-panel pairs and 64 crossings.

These checks establish that the proposed certificates would suffice. They do **not** establish that the missing numerical witnesses actually satisfy them.

## Priority-ordered weaknesses

### 1. Important verification gap for several headline numerical results — moderate

The supplied material contains verification algorithms but not the GPQA ordinal certificates, pinned source data, optimal-grid search certificates, or published-table witnesses. Appendix M clearly distinguishes these dependencies; I am not claiming the authors failed to prepare them.

Nevertheless, I could not independently establish the existence of the 13 GPQA bases, the swap capacities, the 208-cell agreement in Figure 1, the global optimality and uniqueness claims in Table 1, or the 246-of-247 audit result. The latter also depends on the precise interpretation of an external paper's printed quantities.

This matters especially for Theorem 3: at width 64, the reported ten-column optimum exceeds the target by only **0.000428 pp**. The analytic ordering lemma and certificate format are credible, but the numerical threshold is genuinely computational.

There is also a small discrepancy between the proof description and checker. Lines 134–136 say each switch changes no other count. `verify_gpqa.owner()` accepts a common shift of all judges plus one additional win for the beneficiary. This weaker condition is sufficient for the ranking proof, but the stronger textual assertion should be checked or revised.

### 2. The empirical bridge between the two ranking problems could be more direct — moderate

The paper moves among three different pair summaries: the actual PPE five-pair protocol, equally weighted within-question AUC, and \(F_2\). These are correctly distinguished mathematically (lines 313–320), but the empirical headline about transfer in §5.2 primarily concerns the latter two, not the released pair leaderboard that motivates Result 1.

For example, for mixed rows, the judge-dependent contribution to \(F_2\) is proportional to \(P_rN_r\) times within-row AUC. At full budget, every mixed row receives equal weight. Consequently, the M1 comparison changes both the decision criterion and, depending on the comparison, the weighting of questions. The 1.21 pp improvement from AUC to \(F_2\) is a valid alternative-rule comparison, but not a decomposition of the causal mechanisms behind the 3.22 pp gain.

The strongest alternative explanation for the practical findings is that a handful of near-tied judges, heterogeneous question difficulty, and the particular field of competitors drive the observed changes. The IFEval result disappearing after adding three competitors (lines 459–460) supports this concern. The paper acknowledges much of this, but a direct comparison of the actual PPE winner, expected rematched winner, AUC winner, and \(F_2\) winner against \(F_{32}\) would connect the empirical sections more tightly.

### 3. The reporting-grid results establish assurance, not improved decisions — moderate scope limitation

The distinction is stated honestly, but it deserves greater prominence in interpreting Table 2. On M1 the designed grid certifies 28 rather than 20 decisions; on M7, 29 rather than 20. Yet interpolation already chooses correctly, and the WMT22 designs certify no omitted decisions. Table 4 also shows that the reconstruction-error advantage is not uniform.

Moreover, the minimax designs optimize over arbitrary mixtures, potentially requiring many more questions than an actual benchmark contains. Appendix I correctly distinguishes convexified feasibility from finite-sample realizability.

I therefore see strong evidence for the value of **certification conditional on a report**, but much less evidence that adopting these particular grids improves practical model selection. The recommendation to publish the entire rank profile when feasible is better supported than any specific compact layout.

### 4. The table verifier does not itself establish input feasibility — minor but actionable

Lines 365–367 say the tool suppresses decisions for inconsistent inputs. In the supplied `reader.py`, `fit()` invokes a numerical feasibility-sensitive optimization, but `verify()` checks only dual inequalities and ordered endpoints.

For example, at \(T=2\), an exact \(F_1=0\) and printed \(F_2=100\%\) are impossible together. Nevertheless, the direct coefficients \(+1\) and \(-1\) on the second observation yield an ordered interval that passes the displayed dual checks. Thus a supplied proof can pass this verification stage without demonstrating feasibility.

This does not invalidate the conditional bounds on valid inputs. It does mean that independent verification of consistency needs a primal witness or an additional check. The enclosing command-line implementation was not supplied.

## Questions for the authors

1. How many GPQA switches have nonzero common shifts, as reported by `common_shift_switches`? Does the stronger statement in §2.1 actually hold?
2. On each PPE task, what is the realized full-budget loss of choosing by the original released pairing, compared with its conditional randomization expectation and the two exhaustive summaries?
3. Appendix J mentions 8,192 resamples for exploratory AUC and \(F_{32}\) contrasts, whereas Appendix L specifies 1,024 bootstrap draws with 32 laboratories per direction. Which procedure produced the reported confidence intervals?
4. Does the complete offline table checker establish primal feasibility independently of the solver that proposed the dual coefficients?

## Specific revision suggestions

- Include a compact verification manifest listing certificate filenames, expected diagnostics, and which numerical claims each check establishes.
- State explicitly in Theorem 3 that \(F_1\) is exact and free, as specified in Appendix F, and distinguish absolute reconstruction error from decision regret in the theorem statement.
- Add the direct PPE comparison above and emphasize that the grid experiments measure certified coverage rather than observed reductions in regret.
- Provide a rational feasible profile alongside each dual certificate when claiming independently verified input consistency.

## Limitations and ethical considerations

The limitations section is unusually good. It addresses arbitrary scalar completions, fixed candidate sets, prompt variation, related model families, contamination, and approximate bootstrap inference. The masked experiments are prospective analyses of existing archives, not independent prospective data collection.

The constructions could in principle facilitate selective benchmark design. The paper responsibly avoids accusations of manipulation and provides a constructive mitigation through transparent reporting. I see no substantial additional ethical concern.

## Reproducibility

The pinned revisions, explicit tie conventions, cluster definitions, arithmetic checks, and separation of search from verification are strengths. The supplied checkers are sufficiently detailed to scrutinize the logical reduction without running an optimizer. However, the missing certificate records and public inputs prevent end-to-end verification in this review. The empirical analyses additionally require reconstruction and, in some cases, fresh scoring.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strong analytic arguments and thoughtful empirical controls; several consequential computational claims remain unverified here. |
| Excitement | **4.5/5** | A surprising and memorable result, with an unusually elegant identification theorem and useful constructive consequences. |
| Overall | **4/5** | Conference-level contribution combining theory, benchmark analysis, and actionable evaluation methodology. |
| Confidence | **4/5** | High confidence in the mathematical assessment; more limited confidence in numerical certificates and recent-work positioning. |
| Reproducibility | **4/5** | Excellent verification design and documentation, conditional on availability and correctness of the complete supplementary package. |

**Current recommendation: Accept at conference level.** The verification and interpretation issues warrant attention, but I do not find a fundamental flaw in the central contribution.

**Potential after revision:** Successful independent verification of the headline certificates and a tighter connection to actual leaderboard decisions could make this a borderline award-level paper.

**Oral presentation potential:** High. The contrast between arbitrary rankings under adversarial reassignment and exceptionally stable rankings under random reassignment is an excellent presentation hook. The four-answer construction and circular identification result could communicate a substantial theoretical insight to a broad NLP audience without requiring the full machinery of the optimal-grid proof.
