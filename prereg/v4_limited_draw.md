# How much independence suffices?

**28 December 2026, 15:41 UTC.** After the analyses of independent, within-prompt and coordinated laws, before computing these moment bounds. The PPE results and some individual option-order scores are known. We know the independent variance and that the GPQA runner-up's deficit is several standard deviations. Thus a useful pairwise bound there is expected. Include failures elsewhere. This analysis does not test real evaluator behavior or the quality of any software generator.

## Aim

Give a positive design condition. If the evaluation procedure guarantees that *any* $t$ distinct row choices are independent with their specified uniform laws, how much of the winner's stability is guaranteed even under unknown dependencies involving more rows? Study $t=2,4,6,8,10,12,16,20$ with no optimizing over rosters. These are sufficient conditions. Do not infer sharpness or necessity. Separate the following.

* One designated runner beating every rival by at least one decision unit. To bound this, it suffices to bound its strict overtake of the specified leader.
* Any model strictly overtaking the leader.
* Any other model tying or beating it. This event is the complement of that leader retaining strict first.

Cover all tasks in both primary PPE panels, with the leader and runner defined on the released file as in the one-coin experiment. For the multiple-choice panels use both sets of legal permutations, both rosters and all filtering choices as in the answer-order plan. Rank by the exact expected totals there. Do not pool bounds across panels without a separate adjustment. Show full curves in artifacts and focus the text on actionable guarantees, including 5%, 1%, 0.1% and the contrast with the earlier coordinated stress test.

## Method and checks

For integer total gap $S$ and threshold $k$, all expectations of polynomials in $S$ of degree at most $t$ equal those under independence. Each monomial uses at most $t$ distinct rows. A degree $2d$ candidate upper bound on the event indicator is

$$
P(S)=(1+y_1(S-k)+\dots+y_d(S-k)^d)^2.
$$

Compute exact moments of the independent law by repeated binomial expansion under convolution. Minimize the expectation over rational $y$ by the normal equations. Keep the result only when the polynomial is at least one for every integer total in the possible range starting at $k$. Nonnegative coefficients in the unsquared polynomial suffice. Otherwise verify directly or keep a lower-degree bound. Always permit the trivial bound of one. Use exact arithmetic to check the final certificates. Report upper bounds rounded upward. Use the same direct event comparison on small instances, match variance and the one-sided second-moment inequality, and verify exact independence moments on actual independent convolutions for the primary example. Check the full probability whenever available. A union bound over rivals does not require that overlaps among rival events be small or even known.

## Sampling

Give one explicit way to meet the design condition using evaluations of random polynomials over a prime field with per-row rejection to handle variable numbers of choices. Each new round needs fresh independent coefficients. Each rejected row is retried independently of its previous stream, but rows in the same round share a polynomial. The proofs assume the coefficients are drawn uniformly and independently, the row order, supports and model scores are fixed in advance, and no seed is selected based on results. Verify the proof by exhaustive small-field cases and by replay of an example transcript. This is a way to reason about the joint law. An ordinary independent generator is appropriate when available.
