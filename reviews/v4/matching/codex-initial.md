# Every Ranking from the Same Answers: How Opponents Change Reward Model Evaluation

The paper claims that changing only which correct and incorrect responses are compared can realize every ranking of 13 reward models on a real evaluation, even though the original winner is extremely stable under uniform reassignment.

## Summary

The paper studies a supplemental pair-accuracy metric in Preference Proxy Evaluations (PPE). It holds fixed the generated responses, correctness labels, occurrence frequencies, presentation sides and repeated-pair multiplicities, while permitting certain within-row permutations of incorrect responses.

The central result is a constructive, computationally certified claim: on the GPQA panel, every strict ranking of 13 reward models is attainable with a five-percentage-point winning margin, and this universal margin is sharp. A second result establishes that preserving all 13 original model totals still permits every ranking of six additional joint judges on GPQA and IFEval.

The paper then distinguishes adversarial attainability from random variation, examines transfer to other models, and derives a variance criterion for deciding whether a second evaluation pass should reverse the same pairs or introduce different opponents.

This is an unusually interesting evaluation paper. Its strongest contribution is the combination of a surprising finite-instance result with a serious investigation of when that result ceases to matter.

## Strongest contributions

**1. The simultaneous-ranking construction is substantially stronger than demonstrating rank instability.** The distinction in §3 between individually attainable pairwise reversals and a single assignment satisfying all requested inequalities is essential. The switch construction resolves that distinction elegantly. It is also considerably more informative than reporting successful optimization on a sample of requested rankings.

My most decisive check from the manuscript was to reconstruct the universal-margin argument independently. Given the reported base assignments and disjoint switches, the other twelve models can receive increments \(0,\ldots,11\) in any order. The resulting winning margin is

\[
\frac{139-11}{2560}=0.05.
\]

Conversely, placing Eurus first and Athene 70B last requires at least eleven integer steps between second and last. If their maximum attainable difference is indeed 139, the first gap cannot exceed 128. This proves sharpness, not merely feasibility. Table 5 is arithmetically consistent with the construction: for example, Starling 7B has 1,541 correct decisions against a final runner-up total of 1,413.

The argument checks out **conditional on the reported computational witnesses and endpoint**. Those premises cannot be fully verified from the submitted material.

**2. The paper develops several genuinely complementary certificates.** The orientation construction in Appendix C is particularly nice. The subset inequalities are sufficient by integral matching, and checking the smallest possible sum for each subset cardinality correctly extends the certificate to all permutations. I independently recovered 18,454 total GPQA successes from Table 4's rounded percentages and obtained the same sum from the proposed score vector at lines 902–906. The \(2^{13}-2=8,190\) subset count is also correct.

Likewise, the signed reference-score multipliers in Appendix I provide a valid upper bound because their contribution vanishes for any feasible assignment. The distinction between certifying a first-place gap and certifying every adjacent gap is handled correctly. The reported sharp winning margins, \(458/10,240=4.4727\%\) and \(67/10,240=0.6543\%\), agree with Table 21.

**3. The randomization and negative results materially improve the paper.** Figure 4 is arguably as important as Figure 1. The released GPQA first-place gap is 42 decisions, or 1.64 pp, consistent with Tables 4 and 9. A uniform-assignment mean of 2.19 pp and SD of 0.47 pp makes the reported very small reversal probability plausible, although I could not recompute the convolution. Summing marginal reversal probabilities to obtain an expected reversal count does not require independence between model contrasts.

The failed transfer to the three additional classifiers, the restricted winner sets on other tasks, and the direct-utility results in Appendix F all prevent an exaggerated interpretation of the headline.

**4. The two-pass variance result is correct and useful.** Equation 3 follows from the conditional expectation at line 450, and the double-centering derivation in Appendix G is sound. In particular,

\[
\operatorname{Var}(\mathrm{Mirror})-
\operatorname{Var}(\mathrm{Change})
=\frac{mC}{2(m-1)}.
\]

For identical orientation matrices this predicts a 62.5% reduction at \(m=5\), consistent with the near-ideal scalar results in Table 15. The opposite empirical finding for joint judges is interesting precisely because it is not forced by the mathematics.

Regarding novelty, the closest precedents I know are PPE's reward-model evaluation framework, work on leaderboard sensitivity to benchmark composition, and the position-bias literature cited in §8. The mathematical ingredients are classical, as the authors acknowledge. The fixed-exposure intervention, simultaneous attainable rankings, and sharp score-preserving guarantees appear meaningfully distinct from those precedents. I cannot independently establish priority over all recent leaderboard-manipulation work.

## Priority-ordered weaknesses

### 1. Important verification limitation: the central computational certificates are not inspectable in this submission

The distinction between a verified mathematical implication and a verified instance is especially important here. Table 5 supplies aggregate totals, not the 13 base assignments or their switch rows. Table 21 supplies tight orders and objective values, not the corresponding integer multipliers or assignment witnesses. Appendix B similarly gives the edit-cost verification procedure without the numerical certificates needed to reproduce its bounds.

Appendix A describes an encouraging independent verification pipeline, including a standalone program and pinned inputs. However, neither that program, the manifest, nor the machine-readable certificates accompany this review packet. I therefore cannot check whether the asserted feasible choices actually satisfy the exposure constraints, whether the Eurus–Athene maximum is 139, or whether all 2,880 constrained assignments pass verification.

This is **not evidence that the results are wrong**. The proof strategies are convincing and unusually amenable to independent checking. Nevertheless, most of the scientific surprise resides in the existence of these particular witnesses, rather than in the conditional combinatorial arguments.

### 2. Moderate: the strongest empirical conclusions are sensitive to the measured score arrays

The authors appropriately condition their guarantees on archived scores and recorded inference grids. The numerical diagnostics make this qualification consequential: 25 of 1,152 single-input replays change the decision sign, including transitions involving ties (Appendix H), with 12 changes in 192 checks for Granite alone. Appendix E reports substantial maximum scalar-score discrepancies as well.

A plausible alternative explanation for some of the flexibility is that optimization exploits a combination of closely matched models, weak discrimination, and numerically fragile decisions. The six judges' released GPQA accuracies range from only 50.93% to 55.98% (Table 20). The four-digit universal-margin precision should not be mistaken for comparable measurement precision.

The half-credit scalar construction and alternative joint-judge scoring analyses are valuable, but the latter test the variance conclusions, not the score-preserving ranking certificates. Replaying selected optimized assignments under a different batching configuration would materially strengthen the empirical interpretation. The existing diagnostics do not establish that the certificates fail under replay, either.

### 3. Moderate: the necessity of target-score access is overstated

Lines 329–333 say that the striking changes require information about the new judges. The actual evidence establishes that the reported constructions use that information and that fourteen earlier scalar-selected GPQA tests do not change the joint-judge winner.

Those fourteen tests are not a comprehensive test of score-blind selection, and most were constructed for a different objective that changes the original scalar leaderboard. They are therefore not closely matched controls for the experiment preserving all thirteen scalar totals. Appendix D also demonstrates some predictive transfer across tasks when related score information is available.

I would distinguish demonstrated failure of these particular transfer strategies from a general necessity result. A useful intermediate experiment would select high-edit assignments satisfying the thirteen equalities using objectives independent of the six judges, then evaluate the judges afterward.

### 4. Minor but logically important: a unique possible strict winner need not imply an invariant winner

Table 1 counts attainable **strict** winners. Section 4 subsequently says that the difficulty-multiset constraint fixes the winner on every task. The former statistic alone does not establish the latter: feasible totals could include both \((2,0)\) and \((1,1)\), with only one model ever winning strictly.

Table 8 reports aggregate pairwise flexibility, but does not resolve this question for the leader. Please report the minimum attainable advantage of the released winner over every rival under Set and Pos, analogous to the useful local-score bounds in Table 22. This may simply be a reporting omission.

### 5. Minor: the practical design recommendation is narrower than the theoretical criterion

The sign of \(C\) selects between the specified designs; it is not an optimality result over all fixed-budget comparison designs. Furthermore, the sign is contrast-specific and sometimes changes across domains (Table 18). The joint-judge effects on benchmark means are small in absolute units, with no observed winner changes. The authors acknowledge these facts, but the recommendation would benefit from a clearer distinction between an oracle calculation on available grids and a prospective budget-allocation policy.

## Questions for the authors

1. Can the independent verifier reconstruct the thirteen headline certificates from the public archive without relying on previously saved optimizer output? What runtime and solver settings does this require?
2. What are the worst-case leader gaps under the Set and Pos difficulty restrictions, including attainable ties?
3. Do the optimized joint-judge assignments retain their intended order and approximate margin when rescored under the alternative inference configuration used for the replay diagnostics?
4. How much flexibility remains under scalar-score-preserving assignments selected without access to the six joint judges?

## Specific revision suggestions

- Supply the compact verifier, input manifest, and independently checkable certificate representations. Including the integer multipliers for the four tight orders in Table 21 would make the sharpness claims particularly transparent.
- Consolidate the repeated introduction at lines 51–80. Use that space for a compact distinction between the legal reassignment population, fresh slot sampling, and unrestricted two-pass permutation grids. Appendix I already explains this distinction well.
- Qualify “every published score” as the thirteen reference reward-model accuracies, since Table 4 also contains a verbosity control and PPE publishes other metrics.
- Report paired Monte Carlo uncertainty for the small selection-utility difference on IFEval in Table 13. The observed increase is interesting, but its magnitude is only 0.062 pp.

## Limitations and ethical considerations

The limitations section is appropriately candid about repeated prompts, fixed numerical arrays, archived labels and the difference between pair accuracy and deployment utility. The paper does not establish that PPE was manipulated, that naturally sampled leaderboards are generally unreliable, or that arbitrary human preference labels can be recombined. These are important boundaries.

The analysis has a plausible misuse pathway through strategic test construction. Reporting the required access, negative transfer results, and mitigations is responsible. Verification through locally reconstructible witnesses rather than distributing optimized public test files is a reasonable compromise.

## Reproducibility and scores

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strong conditional proofs, careful estimands and substantial controls; computational premises remain independently unchecked, with some interpretive overreach. |
| Excitement | **4.5/5** | A memorable and surprisingly strong result, complemented by informative negative findings and a useful evaluation-design connection. |
| Overall | **4/5** | Conference-quality contribution with a clear methodological advance and manageable remaining concerns. |
| Confidence | **4/5** | High confidence in the mathematical assessment; less confidence in the unobserved computational certificates and exact numerical results. |
| Reproducibility | **3/5** | Detailed algorithms, scoring conventions, prompts and seeds, but the described artifacts and measured grids are unavailable in this packet. |

**Current recommendation: Accept at conference level.** I would not reduce this to a generic leaderboard-sensitivity observation. The simultaneous constructions and the separation between adversarial possibility and ordinary sampling variation are substantive contributions.

**Potential after revision:** Stronger advocacy would be warranted if the central certificates were independently inspectable and the numerical robustness of the joint-judge results better established. Conversely, failure of the headline witnesses under the stated constraints would fundamentally change my recommendation.

**Oral presentation potential:** High. Figures 1 and 4 provide an unusually compelling paired narrative: every ranking can be constructed, yet the original winner is remarkably difficult to dislodge by chance. Both findings should receive equal prominence.