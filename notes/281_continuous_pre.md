# 281 | Learn a search priority, a memory and a practice distribution from one archive

17 December at 00:08 UTC. The clipped, keyed memory in 278 recovers impressive training losses. It has only a small effect, sometimes negative, beyond the shared priority on new data. The neural tests of 279 are pending. Is that because a single unreliable address determines everything? Can the same variables that select weight updates do useful work as reusable experience?

For each target decision, index the exchange comparisons by a, with rejected minus accepted score plus margin h_a as in 277. The empirical success set comprises entire accepted plans. Use only the comparisons those imply. The fitted search harness chooses a shared priority b_i for each action, stored once as program state. A memory of episodes supplies the contextual shift c_i(x) via a positive semidefinite query kernel K. Let d_x(f) be the signed sum of accepted minus rejected indicator vectors, with coefficients f_a from task x. Optimize the following smooth worst-comparison problem for positive temperature T.

    min  ||b||²/(2H) + ||c||_K²/(2M)
         + T sum_x log(1 + sum_{a in x} exp((h_a - Δ_a[b+c(x)])/T))

A zero H or M disables the corresponding term. With infinity use an unpenalized coefficient. In the limit T→0 this is the sum of largest positive violations penalized by the corrections' sizes. By the variational form of log-sum-exp, an equivalent maximization over nonnegative comparison weights with sum ≤1 on each task is

    h·f + T sum_x Entropy(f_x, 1−sum f_x)
        − (H/2)||sum_x d_x||² − (M/2) sum_{x,y} K(x,y)<d_x,d_y>.

The optimal program uses b=H sum d_x. Store the past query and its signed residual d_x in memory. At inference the correction c(x) is M sum_y K(x,y) d_y. On re-fitting these two components, the derivative of the minimum with respect to h is exactly f. The same signal thus supplies three distinct updates. Every saved example influences the fixed solver, new matching queries and the next gradient in different ways. When H diverges the penalty imposes literal balance, recovering the flow constraint in 277. Smoothness, standard representer results and kernel SVM duality provide the tools. Credit prior work. The mathematical formulation alone cannot justify a novelty claim.

Check primal/dual equality and gradient reconstruction in a small independent test. Measure the scale of updates, storage, retrieval cost and changes in predictions, and compare to shared priorities, memory alone, raw and lexical priors, direct nearest accepted examples and mismatched memory. First kernel is cosine TF-IDF on a unigram and bigram representation estimated on the fixed archive only. Raw prior scores, blended prior scores and lexical scores. Use common correction budgets H=1,M=4 in units of standardized logit or the original scores, margin 0.5 and temperature 0.3. Include control scales and kernel endpoints. No selection or score on graph reserve.

Next priorities if supported are a four-stage loop of proposals, verification, program and memory fitting, weight learning, and re-fitting from the changed scores. Test whether a memory written after re-fitting is faster or better than examples written once, including when stale priorities suffice. Consider a decision criterion for improving the harness beyond simple priority learning.

### Extension before fitting

The soft maximum stores even cases whose comparisons are all strongly separated. Also test a sparse smooth maximum with a quadratic penalty on the comparison weights, maximizing f·v − T ||f||²/2 over the nonnegative unit simplex with sum at most one, where v are the current violations. This gives zero weights exactly when a case has no positive violations. Projecting v/T onto the simplex gives the derivative. A record need not be retained by the inference system when its residual vanishes. Check derivatives independently with central differences. CPU 7796021 verified 60 generated instances and penalty settings using both criteria.
