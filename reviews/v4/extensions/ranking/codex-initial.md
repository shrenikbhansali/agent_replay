# Every Ranking from the Same Answers: How Opponents Change Reward Model Evaluation

The paper claims that changing only which responses are compared can realize every ordering of 13 reward models on a real evaluation, even though random changes to those comparisons almost always preserve its winner.

## Summary

The paper studies the supplemental pair-accuracy metric of Preference Proxy Evaluations (PPE). It fixes the questions, response occurrences, correctness labels, presentation-side frequencies and pair-repetition profile, then varies the matching between correct and incorrect responses. On GPQA, the authors report that every one of the \(13!\) strict rankings is attainable with a five-percentage-point winning margin. They also construct evaluations that reproduce all 13 published model scores while realizing every ranking of six additional joint judges.

Crucially, the paper distinguishes these score-aware constructions from random reassignment. It calculates conditional reversal probabilities, analyzes estimators that average over opponents, derives a variance criterion for allocating a second judging pass, and investigates whether different evaluation winners select different correct responses on held-out prompts. A separate analysis examines the portability of retrospectively selected best-of-\(K\) budgets.

This is an unusually interesting evaluation paper. Its strongest result is not merely that rankings are sensitive, but that essentially unrestricted ranking flexibility and substantial randomization stability can coexist on the same finite data.

## Strongest contributions

**1. A genuinely strong simultaneous-ranking result.** The distinction between reversing individual comparisons and realizing an entire order with one common evaluation is important and handled exceptionally well (§3). The disjoint-switch construction turns an otherwise enormous collection of feasibility problems into 13 comparatively compact certificates. The sharpness argument is particularly elegant.

**2. The paper seriously investigates counterevidence.** The stronger difficulty controls, additional classifiers, reduced RM-Bench experiment, proxy-based selection, and rescoring experiments substantially improve the contribution. The finding that none of the original attainable winners survives the addition of the three newer classifiers on the frozen tests (Table 12) is particularly informative. So is the failure of the predicted variance improvement for joint judges (§7). These results prevent the paper from becoming a demonstration consisting exclusively of successful adversarial constructions.

**3. Clear separation of estimands.** Figure 4 is excellent. The distinction between attainable ranges and dispersion under a specified sampling law should become standard practice in sensitivity analyses of NLP evaluations. The distinction between pair accuracy and downstream selection utility in Tables 14 and 24 is similarly valuable.

**Relation to prior work.** The closest precedents I know are PPE itself, leaderboard sensitivity work such as Alzahrani et al. (2024), and position-balanced judging approaches such as Wang et al. (2023). The intervention here is importantly different: it changes the matching while retaining the response marginals, rather than changing item composition or merely reversing presentation. The statistical ingredients are familiar from two-sample U-statistics, permutation sums and variance reduction; the application of these ideas to simultaneous ranking certificates and comparison design is much more distinctive. I cannot establish priority relative to all recent benchmark-recomposition work from memory, particularly the newer papers cited in §10.

## Technical assessment and decisive checks

**The most decisive check available from the manuscript is the universal-margin argument.** Conditional on the reported switch certificates, it is correct. Twelve nonwinning models each have 11 independently usable unit increments on disjoint rows. Assigning increments \(0,\ldots,11\) in the requested order realizes all permutations below the winner. The remaining lead is

\[
\frac{139-11}{2560}=0.05.
\]

Conversely, if Eurus must be first and Athene last, the reported maximum difference of 139 decisions leaves at most 128 decisions for the first gap, because the remaining 11 strict gaps consume at least one decision each. Thus the lower and upper arguments prove exactly the same universal guarantee. Table 6 is arithmetically consistent with this construction.

I also checked the following:

- The GPQA integer totals recoverable from Table 5 sum to 18,454, agreeing with the target-score multiset in Appendix C. The orientation argument in Eq. 4 is sufficient by the stated capacitated matching construction; checking the smallest possible sum for each subset size correctly handles all permutations.
- The multiplier bounds in Appendices B and I have the appropriate inequality directions. In particular, the signed scalar-score adjustment in Appendix I vanishes on feasible tests. The reported \(458/10240=4.4727\%\) and \(88/10240=0.8594\%\) are consistent with the scoring units.
- Equation 3 follows from the conditional expectation under a uniform derangement. For \(A=B\), the predicted reduction is \(62.5\%\) for five occurrences and \(75\%\) for three, consistent with the approximate scalar-control results in Table 16. The sign reversal for joint judges is an empirical finding, not a contradiction of the theorem.
- Appendix J correctly accounts for common tie-breaking permutations and uses pairs of distinct Monte Carlo draws to estimate winner disagreement. The inequalities for peak, fixed and fresh budgets in §9 are also valid.

These checks establish the logic of the certificates and estimators, **not the existence of the reported numerical witnesses on the underlying arrays**. I did not have the data, score grids, solver outputs or verification programs needed to establish that independently.

## Priority-ordered weaknesses

### 1. The central computational certificates are not inspectable in this submission — moderate, potentially consequential

Appendix A describes a standalone proof program, manifest and extended audit, but these materials were not enclosed. Table 6 supplies aggregate scores, not the row choices or the 132 switch witnesses per winner. Similarly, Table 22 identifies limiting orders without supplying the actual integer multipliers and row maxima needed to verify their sharp bounds.

This matters more than ordinary missing implementation detail because the main contribution is an exact, instance-specific mathematical assertion. The paper gives a persuasive verification methodology, but the reader cannot complete the verification from the submitted evidence. The unrestricted impossibility of an IFEval reversal (lines 198–200) is another example where an explicit separating certificate would be valuable.

I regard this as a verification gap, not evidence that the constructions are incorrect. A compact, independently executable certificate bundle would substantially increase my confidence.

### 2. The practical model-selection result needs better characterization — moderate

The IFEval result in §8 is compelling, but its interpretation depends heavily on the candidate field and selection-fold margins. Table 24 implies that, conditional on selecting different winners, approximately \(6.91/25.59=27.0\%\) of held-out rows receive different grades. That is substantial. However, the two laboratories have identical expected accuracy by construction, as Appendix J correctly acknowledges.

The strongest alternative explanation is that a small number of nearly tied legacy models, coupled with particularly close selection folds, drives most of this disagreement. The additional classifiers already evaluated in Appendix E dramatically change the competition. Repeating the same selection experiment with that expanded field would directly test whether the practical effect survives this change, without requiring additional model inference.

I would also report the contributing winner pairs and distribution of selection-fold margins. The 1,024 simulated files are reused across partitions (Appendix J); consequently, the many pairs of files and repeated folds are not independent observations. A file-level jackknife or equivalent Monte Carlo uncertainty calculation would be helpful, explicitly conditional on the chosen partitions.

### 3. Some language implies necessity where only construction or limited transfer is established — minor to moderate

Lines 310–313 and 518–519 suggest that the extreme changes *require* access to the relevant model scores. The constructions use such access, and the frozen transfer experiments provide good evidence that the particular alternatives tested transfer poorly. They do not establish necessity. Indeed, every feasible assignment has positive probability under a full-support score-blind assignment law.

Appendix K makes the scope especially clear: all 720 complete orders survive numerical rescoring when protected by the larger minimum-gap construction, but only four survive the additional instruction change. This is important evidence about what the result does and does not establish. I would bring it into the main text and replace necessity language with a description of the information actually used.

### 4. Some robustness controls need more precise interpretation — minor

Table 1 counts possible **strict** winners. A count of one does not by itself establish that this model is uniquely first on every admissible test: ties could remain possible. The statement that the multiset condition “fixes the winner” (line 220) should be supported by minimum pairwise margins, as in Table 23, or qualified accordingly.

Also, multiple legal index assignments need not represent substantively different comparison sets. Repeated slots are common (Table 4), so some permutations can simply exchange indistinguishable occurrences. Reporting how many rows retain distinct score vectors under the stronger controls would clarify how much effective freedom remains.

## Questions for the authors

1. Can the exact GPQA switch witnesses and bottleneck upper bound be verified from a pinned public archive without rerunning the optimization? Which corresponding materials can be provided for the joint-judge grids?
2. How much of the IFEval disagreement comes from each winner pair, and what happens when selection includes the three additional classifiers?
3. Under the Set constraint, what is the smallest attainable lead of the released winner over any rival on each task? Are top ties possible?
4. What was the alternative judging instruction in Appendix K, and how many requested *winners*, rather than complete orders, survived that change?

## Specific revision suggestions

- Move the most informative rescoring results from Appendix K into §5. They are more central to interpreting the headline result than some of the best-of-\(K\) discussion.
- Explicitly connect the two sampling designs in §6. Under the fresh independent sampling scheme, conditioning on the correct positions, orientations, side-specific incorrect multisets and repetition profile yields the uniform legal-vector law. Clarify that the conditional averaging argument discards the original matching indices, rather than conditioning on ordered lists that determine them.
- Shorten §9 or move more of it to the appendix. The analysis is sound and its retrospective provenance is commendably transparent, but it addresses budget selection rather than opponent matching. The main paper would benefit from a tighter focus.

## Limitations, ethics and reproducibility

The limitations section is unusually candid about finite arrays, repeated prompts, archived grading, numerical dependence and the distinction between reshuffling and obtaining new responses. The paper appropriately avoids alleging manipulation of PPE. The ethical discussion recognizes the possibility of enabling misleading evaluations and proposes sensible safeguards. Providing independently checkable aggregate or anonymized certificates would help reconcile transparency with those safeguards.

Reimplementation of the core methods appears feasible given access to the correct archive. Exact reproduction of the joint-judge results is considerably harder: Appendix H reports 25 sign changes in 1,152 numerical replay checks, making preservation of the measured grids particularly important. The manuscript describes, but does not supply here, the relevant pinned artifacts.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strong mathematical reasoning, appropriate controls and careful estimand definitions; numerical certificates remain independently unverified. |
| Excitement | **4.5/5** | A memorable and genuinely surprising simultaneous-ranking result, complemented by useful negative findings. |
| Overall | **4/5** | Conference-quality contribution with a clear advance in evaluation methodology. |
| Confidence | **4/5** | High confidence in the mathematical assessment; less certainty about the computational witnesses and exhaustive novelty. |
| Reproducibility | **3/5** | Detailed methodological specification, but exact verification depends on artifacts absent from this review package. |

**Current recommendation: Accept at the main conference.** The central distinction between attainable and likely rankings is important, technically convincing in its formulation, and supported by an unusually thoughtful collection of controls. The weaknesses do not presently justify rejection.

**Potential after revision:** Borderline award consideration if the computational certificates are independently verifiable and the practical selection result is better characterized.

**Oral presentation potential:** High. Figures 1 and 4 provide a particularly effective narrative: a benchmark can permit every ranking while almost invariably retaining its winner under random reassignment. That contrast is accessible, technically substantive and relevant well beyond reward-model evaluation.
