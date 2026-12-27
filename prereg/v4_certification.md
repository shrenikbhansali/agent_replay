# How many new reader calls establish a choice on a benchmark?

27 December 2026. A secondary test on fixed, graded banks. The format outcomes, one joint development seed, the one-seed Qwen four-candidate pilots on SQL and Python, and a first set of ungraded diagnostics informed this design. They are development evidence. The shared-reader transfers, near-parity evaluations and four-candidate transfers have not been run. The other primary protocols take precedence. Keep any further variants separate.

## Decision and information

For two possible actions on an **existing finite bank**, report which one scores higher. A wrong sign is an error. Return an exact tie if both give identical accuracy after accounting for all unresolved calls. We have the solver outputs and grades, costed separately, and a fixed deployed reader with archived responses for the old lineup. New reader calls are expensive. The new call output and any statistics derived from the new reader's performance are unavailable to the algorithm until sampled. Deterministic evaluation and fixed decoding order are part of the estimand. A particular frozen list of outcomes is sufficient for the simulation. There is no automatic guarantee on future traffic or any ungraded population.

Use both of these decisions.

- **Allocation.** Compare the two possible allocations of one change. A designated service receives the stronger solver under the first action and the alternative service receives it under the second. Each service has half the traffic. Old scores are known, including either order if needed. The sign of the comparison is the sign of half the difference in service gains. For a cut, measure the effect of retaining the stronger solver. Evaluate Markdown versus XML on the three original banks, the two public SQL parity comparisons, the joint SQL cut and the shared Mistral change. Report first position as primary, second as a check. Include A and B in every available seed and summarize neutral controls separately. One audit per **individual deployed checkpoint**.
- **Keep the selector?** In each four-way lineup compare the one-call masked selector against a fixed feasible priority. Use the same priority as [the transfer analysis](v4_four_transfer.md) on public data and leave-one-cluster-out ranking by solo accuracy on development. The performance of this reference on the graded bank can be computed for free in reader calls. Include one deterministic hashed rotation per question and all four rotations as separate targets. The latter measures expected accuracy under a single uniformly chosen rotation, and its full census costs four times as many evaluations. Use the Qwen set reader as the primary test and other arms where available. Evaluate the original and both replacements. The original lineup has no earlier calls to guide a prior, so only compare rules without that information. Do not claim exhaustive comparison to the strongest policy by testing just this baseline.

## Which outputs can be omitted?

A pure selector succeeds exactly when the selected answer passes. On a graded list, if all eligible candidates have the same grade, account for that grade and skip the reader. This also applies after any **fixed**, observable eligibility mask. Failures of all candidates count as zero. If there is no mask, include all options. When the feasible set would be empty use the same all-candidates fallback as the original reader. Do not apply the shortcut to writers, ungraded proposals or to hidden tests affecting more than scoring.

A signed difference of accuracies is a constant plus a weighted count of unknown binary outcomes. Replace each unknown with coefficient −w by its complement and subtract w from the constant. Within a stratum with common positive weight, uniform sampling without replacement is now enough to bound the total number of ones. Pool both services when their weights per item agree. Keep separate strata for different weights.

## Procedure fixed before the evaluations

Use a finite-population likelihood ratio, following [Waudby-Smith and Ramdas](https://arxiv.org/abs/2006.04347). For each stratum of N unresolved calls let K be its unknown total of ones. After observing s ones and f zeros in a random permutation, the ordered sample likelihood is

$$
L(K)=(K)_s(N-K)_f/(N)_{s+f},
$$

where parentheses denote falling factorials and impossible values give zero. Let M be a fixed mixture of these likelihoods. Include K in the confidence set whenever L(K) is positive and at least α M. The running intersection can only tighten the set. Within a stratum, M/L at the true count is a nonnegative supermartingale starting at one. This follows by summing the predictive probability of the possible next observations, which can be less than one when an alternative assigns mass to an impossible observation. Ville's inequality bounds the chance of ever excluding the correct count by α. The numerator is always positive, using a discrete uniform count prior or a mixture giving that prior at least one half of the mass. On a complete census simply use the observed count.

Use α = 0.05 per decision divided equally across nonempty strata. This controls both directions and all looks on that one deployment, even if predictions are wrong. There is no simultaneous 95% guarantee over the suite. Combine endpoints of stratum sets with their positive weights to bound the exact integer-scaled difference. Stop for a strictly positive or negative interval, exact equality, an empty set (resolve by census), or exhaustion. Check at 8, 16, 32, 64, 128, 256, 512, then every 512 unresolved calls and at each stratum's end. Each nonempty stratum advances to the same prefix size or its census at each look. If the budget runs out before the sign is established report **undecided**.

### Comparisons

1. Direct sequential evaluation of all new calls, using a uniform prior on each total count. Old scores are known. This comparator does not use agreement.
2. **Primary.** Resolve the fixed grades. Apply the same sequential evaluator only to unresolved calls. Use the same uninformative prior.
3. Add a point prediction to the count mixture with weight one half. Predict the new choice by retaining the previously selected source in the same slot. For four-way eligibility, apply the new mask to the old scores first. Use the resulting total of predicted ones. This prediction may fail under distribution shift. Keep the uniform half even when the predictor is confident.
4. Split unresolved calls into predicted zeros and ones and use the same mixture within each group. Divide the error allowance across all nonempty groups. This costs additional simultaneous coverage and can lose. It is a comparison with the **same** diagnostic information, not an additional observation.
5. Include the deterministic effort required by skipping only the fixed outcomes and the complete new reader workload as references. The benchmark and policy determine these costs. For a system with a known graded history count calls needed to compute that history separately.

Use 1,000 random permutations per decision, drawn independently of the unseen outcomes. Couple methods on a common uniform order whenever practical. Report mean, median and 90th percentile calls, share of the full workload, error rate and incidence of reaching a complete unresolved census, including exact and near ties. Verify the accounting by reconstructing the exhaustive answers. Aggregate costs per decision, not as independent samples for an inferential test. Give both domains and heterogeneous effects. Distinguish savings from eligibility, sequential stopping and predictive information. Keep this separate from [free-text estimation](v4_residual.md) and [the small ungraded audit](v4_small_audit.md).

**Interpretation.** This is an application of existing sequential inference, related to [risk-limiting audits](https://arxiv.org/abs/2107.11323) and [adaptive model evaluation](https://arxiv.org/abs/2607.08522). A contribution here would be identifying when the structure of a component decision makes a reliable audit much less costly. An optimality claim about sequential sampling is out of scope. If model grades or execution dominate the full cost, report the reduction in incremental reader calls only.
