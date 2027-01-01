# When Does a Best-of-\(K\) Leaderboard Determine the Winner?

The paper claims that predicting a leaderboard winner, logically identifying it from disclosed evaluation statistics, and establishing its advantage on new prompts are distinct problems, and develops sharp solutions to the second problem for binary finite-pool evaluations.

## Summary

The paper studies reward models that select the highest-scoring answer from a uniformly sampled subset of an existing candidate pool. Expected selection accuracy at budget \(K\) is a linear functional of the mean grades at each score rank. Given only selected, rounded columns of this accuracy curve, the authors characterize the possible values of omitted columns, incorporating progressively more information about the distribution of passing answers across questions.

The central result establishes that independently optimized rank profiles for competing judges can be realized jointly on common binary answers, allowing replication of rows. This makes the resulting worst-case decision losses sharp rather than merely conservative. The paper also constructs counterexamples on original benchmark answers, studies optimal reporting locations, and audits published tables.

The empirical distinction is striking: interpolation reportedly selects all 515 archived winners, whereas the short reports certify only 251. Coverage and the full pass-count distribution increase this to 316 and 377, respectively. Only 15 guaranteed margins exceed the estimated simultaneous prompt uncertainty allowance.

## Strongest contributions

**1. The common-answer realization result is clean and consequential.** Theorem 1 (pp. 3–4) addresses an important potential objection to optimizing judges independently. Its proof correctly reduces realization to a binary matrix with prescribed degrees. The cut constraints are exactly the sorted partial-sum inequalities in (3), and the independent assignments can use the same labeled passing slots. Clearing rational denominators is sufficient under the stated replication allowance.

The coverage corollary is particularly elegant. Concentrating the positive row counts on the integers adjacent to \(\mu/C\) simultaneously maximizes every capacity bound, yielding precisely \(x_i\le C\) and the sum constraint. This is a useful, easily communicated consequence of the general theorem.

**2. The counterexamples go beyond generic underdetermination.** The IFEval construction (§4.3 and Appendix N) preserves considerably more information than an abstract dimension-counting argument would require. It changes neither tested scores nor top answers nor tied scores, while changing eight intermediate winners. Together with the GPQA example, this makes a compelling case that reporting locations and precision matter.

**3. The paper distinguishes certification from prediction unusually well.** The authors report perfect interpolation, zero changed choices, the failure of their WMT transfer test, and the limited number of guarantees exceeding sampling uncertainty. These results materially constrain the interpretation of their method. I particularly appreciate the distinction between unsuccessful certificate searches and actual counterexamples in Appendix A.

**4. The contribution extends beyond applying a standard LP.** The finite-pool formula, Gale–Ryser criterion, majorization, and noisy optimal recovery are established tools. The novelty lies in their combination into an identification problem for competing judges, including joint attainability, disclosure-specific witnesses, and reporting design. Relative to the familiar pass@\(K\) counting argument of Chen et al. and reward-model evaluation work such as Frick et al., the object of inference is genuinely different. The closest recent results described in §7 concern agreement, ROC curves, or generator extrapolation rather than this particular finite-report identification problem. I cannot independently establish priority against all the cited 2026 preprints.

## Technical checks

The following checks support the central reasoning.

- **GPQA:** From the printed entries on p. 2, the extrapolated difference is \(0.69\) pp. The guaranteed difference is
  \[
  0.69-2(100/496+0.015)=0.25677\ldots\ \mathrm{pp}.
  \]
  The three-column calculation similarly gives \(0.57968\) pp, consistent with `verified_three.json`. The archived and constructed full-budget differences are also consistent with \(3.5/512\) and \(11.5/512\).
- **M7:** Substituting the adverse rounding endpoints and \(100C=61000/733\) into the inequalities on p. 4 gives approximately \(76.0964\%\) and \(74.7718\%\), establishing the advertised \(1.324\) pp lower bound. The residual argument is sound and does not require a fitted relationship between score and correctness.
- **Census:** \(11(26)+4(57)+1=515\). The four short-report categories in Appendix L sum to 515 and reproduce both 251 certificates and 58 measured above-band leads. The supplied verification routines distinguish feasible adverse profiles from upper bounds and check both sides of the classification thresholds.

**The most decisive check available from the text** is the signed IFEval perturbation in Appendix N. Its positive and negative masses are both 185, its first rank is unchanged, and its first moment vanishes, preserving \(F_1,F_2,F_{32}\). At \(K=25\), direct substitution of the displayed vector gives
\[
100\,\frac{10{,}162{,}788}{510\binom{32}{25}}
 \simeq 0.592\ \mathrm{pp}.
\]
Applying opposite changes to the two judges moves the reported \(0.877\) pp gap to approximately \(-0.307\) pp. Thus the proposed mechanism quantitatively explains the reversal. This check does **not** establish that the required exchanges exist on the original rows; that requires the underlying records and flow computation.

I also find the optimal-recovery argument in Appendix H convincing, including the balanced-pool lower construction and randomized decision bound. The sign argument for noiseless observation movement in Appendix I appears sound. I could not verify the exhaustive numerical grid-optimality certificates.

## Priority-ordered weaknesses

### 1. Moderate — The gap between replicated and actual-panel ambiguity remains substantial

The sharpness result is correctly scoped, but much of the empirical importance depends on this distinction. Even with the complete histogram, the paper establishes only that between 8 and 138 winners can change on the original graded answers (lines 420–425). This is a wide range. In particular, the reported 80 large-loss cases under that disclosure are not established large-loss possibilities on the original panels.

The fixed-row IFEval witness helps considerably, but its observed reversal is much smaller than the unrestricted 7.139 pp worst-case loss at the same budget. This illustrates why the distinction matters rather than eliminating it.

A particularly informative extension would test whether the high-loss histogram witnesses survive integer rank-count restrictions at the archived row count. For strict orders, imposing integral \(Nx_i\) alongside the histogram inequalities already gives a constructive route through Theorem 1. A feasible reversal there would strengthen the empirical result; infeasibility under strict orders would not by itself exclude tied realizations. I would prioritize this over collecting additional benchmarks.

### 2. Moderate — Perfect interpolation is less surprising than the headline suggests

The 515 decisions are highly dependent evaluations of a small number of smooth curves. Only seven omissions have disjoint neighboring leader sets (lines 358–359), and nearest-column selection misses only three. The supplied `widths.json` also indicates that the omitted-budget winner is constant within most panels; the conspicuous changes occur on GaoKao and IFEval.

Where the same judge leads both bracketing columns, both interpolation rules necessarily preserve that ordering against each rival. The substantive empirical question is therefore whether the intervening curve departs from that prediction, particularly near transitions.

The authors acknowledge the dependence and convenience sampling, so I do not regard the reported accuracy as false. However, the main presentation should separate persistent-leader stretches, transitions, and cases where interpolation improves upon nearest-column selection. This would better communicate what has actually been learned about prediction.

### 3. Moderate — The practitioner benefit is principally evidentiary, not demonstrated decision improvement

The strongest reporting recommendation is to release the full curve or rank means. Given existing per-answer scores, that is inexpensive and resolves the finite-pool problem directly. The additional value of a specially designed short table arises under a more restrictive communication constraint.

Moreover, the 80-way comparison in §6 illustrates that minimizing uniform reconstruction error and maximizing practically meaningful certificates can favor different designs: Design establishes 75 strict winners versus Even's 70, but only 15 versus 34 leads above the band. Appendix L correctly notes that the Even counts use sufficient outward bounds rather than established sharpness.

The method is valuable as an audit of claims. It is not yet evidence that an evaluator choosing judges should generally prefer minimax reporting or robust selection to simpler prediction. The conclusion mostly respects this distinction. I would make it equally prominent in the reporting recommendations, including the negative masked transfer result.

### 4. Minor — Some observation-model qualifications should be closer to the claims

- Lines 151–158 should explicitly say that the pooled-pair identification theorem assumes common pass and failure counts across rows, or separate totals by count group. Appendix D is precise, but without that qualification pooled mixed-pair wins need not identify \(F_2\), since the conversion weights depend on \(P N\).
- Coverage is a fraction of **rows**, not necessarily distinct prompts. PPE can have several generator rows per prompt (Appendix L). The abstract's wording could lead a practitioner to compute a different statistic.
- The \(1.659\) pp sharp M7 bound at lines 578–579 should explicitly repeat that coverage is supplied. The five accuracy columns without coverage permit the opposite ordering.
- The 22 certified signs in §5.2 are results under a relaxation, not an exact count of all signs logically identified by the original protocol. The caveat is present, but “proves only” is unnecessarily strong.

## Questions for the authors

1. Among the 138 histogram ambiguities, how many admit adverse profiles with integral rank counts at the archived sample size? In particular, do any of the 80 large-loss cases admit such witnesses?
2. How sensitive are the 251/316 counts to reporting the shared \(F_1\) at ordinary percentage precision? Appendix A addresses rounded coverage but retains exact \(F_1\). A shared unknown mean should not simply be relaxed independently across judges.
3. For the seven conflicting-neighbor omissions, what are the actual margins and interpolation errors? Are the three nearest-column failures concentrated in one transition?
4. Can the authors clarify which fixed-grid comparisons have matching lower witnesses and which are only sufficient certificates? This matters when interpreting the advantage of Even for above-band decisions.

## Limitations and ethical considerations

The limitations section is candid and largely adequate. In particular, arbitrary score completions are logical possibilities, not predictions about retraining. The simultaneous bootstrap is a reasonable paired, within-panel sensitivity analysis; it is neither a property recoverable from the short report nor protection against distribution shift. The pointwise analysis appropriately acknowledges selection of the observed leading pair.

I see no major ethical concern. The principal risk is presenting a mathematically certified result on imperfect benchmark labels as evidence of superior performance for future users. The paper substantially mitigates this risk. The wording-effect audit should likewise remain distinct from claims about actual downstream disparities.

## Reproducibility

The supplied code is unusually helpful. The rational primal/dual verification in `shape.py`, histogram checks, and independent `crosscheck.py` provide a credible route to auditing the reported conclusions. The fixed-row verifier explicitly checks frozen slots, score multisets and rounded outcomes.

However, the enclosed material does not contain the complete census profiles, compressed witness collections, original PPE records, GPQA ordinal certificates, exhaustive grid certificates, or all published-table inputs. I could inspect the verification logic and selected receipts, but not execute or independently reproduce those results, the bootstrap, or the full published-table audit. Appendix O appropriately distinguishes aggregate verification from reconstruction requiring external data.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Strong central proofs, convincing arithmetic, and careful separation of identification and sampling; some computational claims remain independently unchecked. |
| Excitement | **4/5** | An elegant and useful characterization with memorable real-data counterexamples. Practical decision gains remain unestablished. |
| Overall | **4/5** | Conference-quality methodological contribution with meaningful empirical grounding and unusually transparent negative results. |
| Confidence | **4/5** | High confidence in the main mathematical assessment; less in exhaustive computational verification and recent-literature priority. |
| Reproducibility | **4/5** | Detailed protocols and substantial verification code, with important evidence dependencies outside the supplied material. |

**Current recommendation: Accept at conference level.** The common-answer theorem, coverage characterization, and fixed-answer counterexamples justify publication even without demonstrated deployment gains.

**Potential after revision:** Stronger fixed-row evidence and a more explicit account of the few genuinely difficult prediction transitions would elevate the paper further. I would reconsider the recommendation downward if independent verification failed to reproduce the fixed-row witnesses or the claimed sharp threshold classifications.

**Oral presentation potential:** Strong. The contrast between sixteen insufficient columns and two sufficient ones is an excellent opening, and the IFEval reversal and coverage certificate provide an accessible route into the deeper mathematics. The presentation should center on what a reader can legitimately conclude, rather than on the number of optimization results.
