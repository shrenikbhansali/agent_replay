# Which Reward Model Wins at 32? What Leaderboards Can Certify

The paper claims that even exceptionally informative pairwise leaderboards need not identify the best reward model at larger selection budgets, but that appropriately chosen columns of best-of-\(K\) accuracy can provide rigorous decision guarantees on fixed candidate pools.

## Summary

This paper studies an information problem in reward-model evaluation. Given a fixed collection of graded responses and incomplete reports of reward-model performance, what can a reader conclude about which model will select the best responses at another candidate budget?

The authors construct alternative pairings and score completions on GPQA, characterize which statistics are identifiable from exhaustive balanced pairwise tests, and develop an optimal-recovery framework for bounding unreported selection accuracies. They derive minimax reporting grids, audit two published tables, and evaluate the practical importance of the problem across several existing NLP benchmarks.

The central distinction is between **a decision that happens to be correct and one that follows from the disclosed information**. The paper is unusually careful about this distinction. Its empirical results are considerably less alarming than its worst-case constructions, and it reports that discrepancy rather than obscuring it.

## Strongest contributions

**1. The identification theorem is genuinely interesting.** Theorem 1 (pp. 3–4, Appendix C) goes substantially beyond another counterexample showing that pairwise accuracy does not determine reranking performance. It characterizes *all* identifiable averages of functions of the binary grade order under the specified observation model.

I find the proof convincing. Differences between indexed matching totals recover relative pass positions modulo the number of failures. Averaging the totals separately recovers aggregate complete-grid wins. Conversely, opposite rotations on two rows enforce a common increment for each leading grade; subtracting the corresponding multiple of \(C\) leaves a rotation-invariant function. The argument for affine rank weights then follows naturally. The strict-score and common-count assumptions matter, and Appendix F appropriately demonstrates the problem with extending the characterization to mixed-grade ties.

The closest precedent I know is the literature on inconsistency of sampled recommendation metrics, particularly Krichene and Rendle (2020), together with standard finite-pool order-statistic calculations. The characterization here appears substantially stronger than those familiar observations. The paper also distinguishes its contribution from the ROC and evaluator-agreement results discussed in §7. I cannot independently establish priority relative to the very recent preprints cited there.

**2. The GPQA constructions connect an abstract identification problem to a real evaluation protocol.** The joint construction is particularly compelling because the judges see a common rematching, exposed scores remain fixed, and additional calibration and balanced-pair summaries are preserved. The distinction between arbitrary rankings under these disclosures and the weaker two-completion result after disclosing sixteen rounded accuracies is stated correctly.

The supplied verification code supports the logic of the construction. In particular, `verify_joint.py` checks actual score exchanges, incident-edge changes under both display orientations, disjointness, and preservation of the conditional score multiset. This is stronger evidence than reporting an optimizer's objective value alone.

**3. The recovery results provide actionable guarantees.** Equation (1) is standard, and the scalar duality in Appendix G is appropriately attributed to optimal recovery. The application to rounded reporting grids, the matching decision lower bounds on common binary pools, and the exact-observation placement lemma in Appendix H are substantive contributions. The distinction between independent interval bounds and jointly attainable ambiguities (§4.2) is especially important.

**4. The empirical discussion is admirably candid.** The authors report extremely low random-rematching sensitivity on GPQA, successful interpolation, failed translation predictions, sensitivity to the judge roster, and negative results under a scoring-call budget. These substantially improve my assessment of the paper.

## Technical checks

**The most decisive check available from the supplied material is the late-column certificate in §4.1.** Expanding Equation (1) at \(K=30,31,32\) gives

\[
2F_{31}-F_{30}-F_{32}=(x_2-x_3)/496.
\]

The printed estimates are indeed \(48.15\%\) and \(47.46\%\). The supplied `verified_three.json` also permits checking the other eleven competitors. Accounting for rounding and the residual gives a guaranteed gap of

\[
0.69-2(100/496+0.015)=0.25677\ldots\text{ pp}.
\]

The three-column calculation similarly gives \(0.57968\ldots\) pp. Both claims check out. This is an unusually transparent demonstration that later measurements can be more informative than many earlier ones.

Other checks:

- The rematching construction gives \(139-11=128\) decisions, or exactly \(5\) pp over 2,560 comparisons. Its sharpness argument correctly reserves eleven integer increments between second and last.
- The completion totals in §2.2 give \(100(11.5/512)=2.24609375\) pp in either direction. The randomized lower bound is half this quantity. The supplied receipts agree.
- The four-answer example (§3.1) has \(F_2=1/2\) in both orders but \(F_3=3/4\) versus \(1/4\), already establishing a substantial discrepancy before the full budget.
- Table 3 sums to 120 judge–panel profiles, 589 unordered comparisons and 64 crossings, consistent with the main text.
- The centered-box duality and balanced-pool realization in Appendix G appear correct. In particular, shrinking the extremizer handles literal rounding boundaries. The parity argument for moving an exact observation in Appendix H also appears sound; the authors correctly avoid applying it directly to rounded observations.

These checks do not constitute independent regeneration of the data-dependent certificates.

## Priority-ordered weaknesses

### 1. Moderate: The empirical reporting-grid comparison exercises relatively easy decisions

The designed grids improve certification on M1 and M7 (Table 2), including the more meaningful comparison restricted to budgets omitted from both grids. However, the same model remains optimal throughout each of the four mathematics/reasoning panels, and Appendix E reports analogous stability on the WMT assessment panels.

This makes the interpolation result less informative than it initially appears: if a common model leads at both endpoints of every interpolation interval, linear interpolation preserves that ordering automatically, absent consequential rounding ties. The opportunity to demonstrate useful decision recovery near an actual change of leader is therefore limited.

The strongest alternative explanation for the practical improvement is that the designed grids constrain otherwise unnecessarily wide intervals around an already stable winner. That is a legitimate benefit, but different from helping users navigate a budget-dependent model choice.

A particularly informative check would be to apply the same masked-table policies to the existing IFEval panel in Figure 2A, where three models lead at different budgets and retaining the \(F_2\) winner can cost 4.71 pp. This need not be presented as prospective evidence. It would establish whether the proposed certificates become informative precisely where a reader most needs them.

### 2. Moderate: The uncertainty comparison stops short of the decision quantity

The abstract and §6.2 emphasize that reporting uncertainty exceeds prompt uncertainty for only eight of 120 profiles. The authors correctly acknowledge that this compares **individual accuracies**, not winner gaps (lines 584–590, 627–629). Nevertheless, this is an important limitation for a paper about selecting judges.

Prompt-level outcomes for competing judges may be highly correlated, substantially reducing uncertainty in their difference. Meanwhile, independent profile bounds can give conservative gap uncertainty. Consequently, the relative importance of reporting and sampling uncertainty for the actual decision could differ materially from the headline comparison.

Appendix K already describes paired, simultaneous gap bootstraps. Comparing those bands against conditional missing-column gap bounds for relevant competitors would make the empirical conclusion considerably stronger. I would not interpret the current eight-of-120 result as evidence that missing columns are generally secondary for model selection.

### 3. Minor-to-moderate: The practical recommendation needs a clearer hierarchy of objectives

Theorem 3 optimizes worst-case *absolute reconstruction error* over unrestricted mixtures, conditional on exact \(F_1\), fixed precision and a predetermined grid. Theorem 2 provides an excellent justification for this objective under worst-case decision loss. It does not establish that these grids maximize the number of certified decisions on realistic reports.

Indeed, Table 2 shows that the evenly spaced grid already captures a substantial part of the improvement; Table 4 shows that log interpolation can outperform midpoint reconstruction on M7. WMT gives an even clearer separation between reducing worst-case bounds and resolving decisions.

I would distinguish explicitly between:

- publishing the actual target or full machine-readable curve;
- minimizing worst-case uncertainty under a hard column constraint;
- making a forced, uncertified prediction from an existing table.

The last recommendation in lines 579–583 is reasonable as a heuristic, not yet a well-supported general policy.

### 4. Minor: Some empirical accounting is difficult to reconstruct

Appendix K reports a successful directional certificate for 29 of 33 judge pairs in a four-task exercise (lines 1669–1674). The four AceMath panels in Table 3 would provide 24 unordered pairs, not 33. This may concern a different subset, but I could not reconstruct the denominator. Please list the four tasks and eligible comparisons explicitly.

## Questions and requested revisions

1. On IFEval, which budgets around the observed leader changes can the five-column designs certify, and where does interpolation actually incur regret?
2. How does missing-column uncertainty compare with paired prompt uncertainty for the winner–runner-up gap, using the same panels and clustering conventions?
3. For the rubric audit, would the \(K=3\) ambiguity survive any additional constraints actually disclosed alongside the published expectations? Appendix I explicitly excludes replay outcomes and bootstrap intervals; clarify the resulting scope of “unavoidable” ambiguity.
4. Please make the exact input assumptions and the distinction between conditional bounds, attainable witnesses and population inference visible in a compact practitioner-facing summary.

## Limitations and ethical considerations

The limitations section is substantive and appropriately restricts the claims to fixed, independently scored candidates sampled uniformly without replacement. The paper does not establish that actual trained reward models plausibly undergo the constructed extreme score movements, nor that benchmark designers manipulate pairings.

The constructions could inform selective benchmark reporting, but their principal value is defensive transparency. The recommendations to disclose opponent selection, tie handling and reusable rank information are appropriate. No major ethical concern is apparent.

## Reproducibility

The pinned sources, rational-arithmetic verification strategy, explicit distinction between aggregate and source-level checks, and supplied code are unusually good. The table auditor checks both feasibility witnesses and dual bounds, rather than relying exclusively on floating-point solver output.

I could inspect but not execute the supplied programs. The original scored panels, complete rematching witness, optimal-grid proof trees, published-table endpoint certificates, synthetic rubric panels and several imported verification modules were not included in the review material. I therefore cannot independently confirm the exhaustive design optima, all rounded-cell invariants, publication-audit counts or bootstrap results. Appendix N provides a credible reproduction route; these are limits of the available verification, not evidence that the reported results are incorrect.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Strong analytic reasoning, internally consistent tractable checks and appropriately qualified empirical claims. Some major computational certificates remain unverified. |
| Excitement | **4.5/5** | The identification theorem and the contrast between sixteen early columns and two late ones are memorable, technically interesting results. |
| Overall | **4/5** | Conference-level contribution with a convincing theoretical core and a useful evaluation methodology. |
| Confidence | **4/5** | High confidence in the central mathematical arguments; less certainty about computational verification and the closest recent literature. |
| Reproducibility | **4/5** | Excellent verification design and source documentation, with substantial external evidence required for complete reproduction. |

**Current recommendation: Accept at the main conference.** The principal contribution remains valuable even if practical winner reversals are uncommon. I would consider a stronger recommendation after independent verification of the finite certificates and a decision-level uncertainty analysis on genuinely switching leaderboards.

**Oral presentation potential: High.** Figure 1, the elementary late-column certificate and the contrast between adversarial possibility and empirical stability provide a particularly effective narrative for a broad ACL audience.
