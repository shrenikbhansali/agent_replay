# Strategy critique: When does a better reward-model evaluation choose a better model?

## Recommendation

**Make the paper about the information needed to select a reward model for a specified deployment decision, not the fragility of reward-model rankings.** The potentially outstanding contribution is a combination of sharp identification theory, a cheaper way to acquire the missing information, and prospective evidence that acquiring it changes consequential decisions.

I would not yet authorize the full proposed experimental program. It combines several individually interesting projects without identifying which result would establish its central claim. In particular, predicting leaderboard instability is not equivalent to improving model selection.

The existing construction is impressive evidence of worst-case freedom. The reported probability of a GPQA reversal is equally important evidence against interpreting that freedom as ordinary sampling instability. On IFEval, the exploratory improvement from averaging assignments is 0.32 percentage points, while direct selection performs worse. **The evidence currently supports a measurement question, not a recommendation to replace the evaluation.**

## 1. Mathematics: correct-looking, but pursue a stronger result

The proposed identification theorem appears sound under its stated assumptions. Cutting immediately before a pass corresponds to a downward step of the prefix walk, so the possible starting heights are precisely \([L+1,H]\); failures give \([L,H-1]\). For any designated set of \(c\) correct lists, the attainable aggregate shifts form the integer interval

\[
\left[\sum_r L_r+c,\quad \sum_r H_r-(R-c)\right].
\]

Requiring zero aggregate shift gives exactly the claimed bounds. The matching extrema follow from the deficiency characterization of maximum bipartite matching on nested neighborhoods. Explicitly prove these steps and distinguish indexed totals from an unordered distribution of totals.

A particularly effective counterexample requires no complicated construction. In descending score order, consider

\[
X=F\,P^m F^{m-1},\qquad Y=P\,F^m P^{m-1}.
\]

Every matching gives \(X\) exactly \(m-1\) wins and \(Y\) exactly one. For \(m>2\), the universally superior pairwise model always fails at top selection, while the inferior model always succeeds. The pairwise advantage approaches one. This defeats any general inference from robust pairwise superiority to deployment superiority.

It also threatens the novelty of the paper: the qualitative phenomenon is elementary. The sharp identified set is the substantive result.

### A stronger theorem worth attempting

**Characterize the entire compatible grade ordering up to cyclic rotation, then derive sharp bounds for every best-of-\(K\) target.** There is a promising route.

Write \(M_{ij}\) for whether pass \(i\) beats failure \(j\), and \(w_i=\sum_j M_{ij}\). Indexed matching totals reveal every rectangle contrast by exchanging two assignments. Summing such contrasts over columns \(\ell\) gives

\[
\sum_\ell (M_{ij}-M_{hj}-M_{i\ell}+M_{h\ell})
=m(M_{ij}-M_{hj})-(w_i-w_h).
\]

Thus all relative pass win counts are identified modulo \(m\). These residues locate passes in the circular gaps between consecutive failures, up to a common rotation. Consequently the circular **grade word** is identified; cutting it at different positions produces the candidate linear grade words. Conversely, rotations of a compatible labeled ordering preserve every matching contrast.

The remaining global constraint is the sum of row win counts, identified from the mean matching total. A dynamic program over cuts and this integer constraint should yield sharp extrema for any additive rank-based utility, including

\[
U_K=\frac{\sum_{r:\,\mathrm{grade}(r)=P}
                 \binom{T-r}{K-1}}{\binom TK}.
\]

Here \(r\) indexes descending overall rank and subsets are uniform without replacement. Prove the characterization carefully, including repeated residues, and exhaustively check small cases. This would turn a top-one curiosity into an information theorem covering a family of deployment budgets.

The limitation remains substantial: the observer is artificially restricted. Actual evaluators often possess individual scores or comparisons. Explain precisely which published summaries, access restrictions, or retrospective audits motivate this observer. Neither theorem automatically applies to PPE’s repeated slots, unequal grade counts, or joint judges.

## 2. The proposed economical evaluator deserves its own lower bound

The algorithm and expected cost appear correct for heterogeneous lists. Every losing-grade candidate must be queried, and the winning-grade queries stop at the first candidate exceeding the best loser. Its expected position is the stated negative-hypergeometric expectation.

More importantly, under unrestricted unknown scalar scores, **any always-correct grade-only algorithm must query every losing-grade candidate**: otherwise an unseen loser could be made the winner without changing the transcript. It must also encounter a winner beating the best loser. Under exchangeable hidden within-grade orders, this suggests a matching expected-query lower bound for adaptive algorithms without informative side information. Establish it formally, specifying score bounds, tie handling and the information model.

Do not oversell the savings. With balanced grades and one decisive winner, expected cost approaches three quarters of full scoring. With one reference, a successful reference requires scoring every candidate. Strong models on reference-retrieval tasks may therefore offer particularly little opportunity for savings. Sequential dependencies may erase even substantial call reductions on accelerators.

The scientifically interesting comparison is not just against full scoring. Exact per-list correctness may be wasteful when the objective is selecting one model with high confidence.

## 3. How I would try to defeat the empirical claim

| Alternative explanation | Required challenge |
|---|---|
| The apparent improvement comes from additional prompts, not target alignment. | Cross target and prompt coverage at matched cost; include equal-prompt comparisons. |
| Pairwise accuracy is a lower-variance proxy that wins at realistic budgets. | Estimate complete selection-regret curves, including the crossover budget, rather than one favorable operating point. |
| A few nearly interchangeable leaders generate dramatic switch rates. | Report signed utility differences, practical-equivalence rates and tail regret. |
| Deployment mismatch is actually generator or prompt-mixture shift. | Hold both fixed when changing the target; separately test transport across generators. |
| Direct selection loses because the implementation is statistically inefficient. | Include paired racing, variance-aware allocation, and exploitation of shared prompts across models. |
| Savings depend on an unrealistic inference interface. | Measure batched wall time, tokens and accelerator utilization on a representative implementation. |

The best-of-\(K\) weighting identity is useful but not itself a discovery about empirical dominance. Check the \(K=2\) boundary: conditional on a mixed pair, the target is pairwise accuracy. For larger \(K\), distinguish uniform archive subsets from fresh deployment draws, especially when candidates are correlated or deduplicated.

Also include a **hybrid baseline**: estimate direct utility using cheaply measured pairwise performance as an auxiliary variable, with pilot-fitted regression or control variates and independent correction. This could outperform both pure strategies. A paper that discovers this would be stronger than one defending a predetermined replacement.

## 4. Decisive replacement experiment: a prospective selection tournament

Replace the broad forecasting exercise with one preregistered policy comparison.

1. **Fix the decision.** Specify deployment generator, candidate budget \(K\), population weights, eligible model field, and a minimum worthwhile utility difference before accessing outcomes. Use at least two genuinely distinct deployment environments, preferably with multiple generators and objectively graded candidates.
2. **Separate three samples.** Use a pilot for policy tuning and cost estimation, an evaluation pool for simulated budget-limited selection, and untouched deployment prompts for final utility measurement. Group duplicates and related generations across all partitions.
3. **Compare locked policies.** Include released-style sampling, exhaustive cross-pair averaging on queried candidates, direct full scoring, exact grade-only scoring, paired adaptive racing, and the hybrid. Charge initialization and failed or partial evaluations. Distinguish replay costs from measured serving costs.
4. **Measure the decision directly.** For policy \(a\) at budget \(C\), estimate
   \[
   V_a(C)=\mathbb E[U_{\mathrm{deploy}}(\hat j_a(C))].
   \]
   Make paired differences in \(V\) primary. Report regret secondarily, with simultaneous uncertainty for the unknown best model; the maximum noisy deployment estimate is an optimistic oracle.
5. **Diagnose mechanism.** On independently scored data, compare population pairwise and direct leaders, then introduce finite prompt sampling, candidate sampling and assignment randomness separately. Do not assume their contributions are additive or nonnegative.

Resample independent prompt clusters through the whole procedure, respecting shared deployment outcomes. Thousands of replay seeds do not create thousands of independent studies. As a rough power warning, detecting a 0.32-point paired effect with 7% discordance could require roughly 54,000 independent binary observations at conventional power. This is illustrative, not a power calculation for the proposed policy estimator.

RewardBench 2 could validate reference retrieval, not the rematching phenomenon. If suitable independent archives lack sufficient effective sample size, narrow the claim or collect new data. I cannot verify archive structure, overlap, score availability, or the reported computational certificates from the note.

## 5. Prior art and recognition threshold

Check assignment-cost equivalence and constant-cost assignment problems; Ferrers matrices and Hall deficiency; partial identification; AUC versus accuracy-at-the-top and Infinite Push; verifier-based best-of-\(N\) selection and reward overoptimization; stochastic query evaluation and instance-optimal aggregation; and ranking-and-selection, best-arm identification and racing. These are novelty checks, not verified priority claims.

**Oral advocacy:** A rigorous sharp theorem, a reproducible certificate, and convincing independent evidence of a practically consequential target mismatch or a competitive cost-saving policy would make a strong case. A precise negative result establishing when inexpensive pairwise evaluation remains preferable could also qualify.

**Outstanding Paper advocacy:** I would want the stronger information characterization or a comparably general result, an optimality or efficiency principle, and prospective evidence that the resulting strategy materially improves decisions across independent settings against the strongest matched-cost alternatives. Illustratively, a reproducible one-point deployment gain or 25% real cost reduction at equivalent utility could be compelling if justified by the application.

A solver-free certificate improves trust and accessibility. It does not establish importance by itself. The exceptional paper would change **what evaluation designers measure and how they spend their budget**, not merely demonstrate how differently an existing leaderboard could have turned out.
