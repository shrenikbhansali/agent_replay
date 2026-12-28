# Why does the effect have the same sign?

**28 December 2026, 12:08 UTC.** Post hoc theory after [measuring the new law](v4_one_bit_law.md). Every contrast is positive in the [original](../results/v4/matching/feedback/public.json), [expanded](../results/v4/matching/feedback/expanded.json) and [joint](../results/v4/matching/feedback/joint.json) panels. That was not a prediction. The covariance identity alone allows negative cases. This note records a stronger derivation before testing the individual rows and limitations.

## A directional result for scalar scores

A row has $m$ comparisons, with each correct occurrence fixed in its position. Within each side, uniformly permute the incorrect occurrences. For now **no further constraint**. If two occurrences come from the same slot, collapsing identical vectors is harmless because every vector has the same number of labeled preimages. Take the historical comparison matrix $A$ binary and the new one $B$ binary with nested sets of wins within a side. A scalar scoring model with consistent tie handling has this property by sorting scores. For each rectangle of two rows and columns, write $R_A=A_{ij}+A_{kl}-A_{il}-A_{kj}$, and similarly for B. Then $R_A$ is integer and $|R_B|\le 1$, since magnitude two requires a checkerboard. Thus $R_A(R_A-R_B)\ge0$.

Apply the permutation covariance identity to the sum of decisions in a group of size $c>1$. Double centering identifies its covariance with the inner product of the centered matrices divided by $c-1$. The sum of rectangle products over unordered row pairs and unordered column pairs equals $c^2$ times that inner product. The two independent sides add. Consequently the win-minus-miss effect on the measured advantage of B over A is

$$
D_{A\to B}=\frac{2}{m^2}\sum_{\text{sides }c>1}\frac{\sum_{i<k,j<l} R_A(R_A-R_B)}{c^2(c-1)}\ge0.
$$

No claim about gross quality or which model wins follows. A strict effect requires a contributing rectangle. With both models scalar, zero in this direction requires that every nonzero historical rectangle have the same signed value for the replacement. A perfectly invariant historical panel contributes zero, even if the replacement varies.

## Boundaries to test

1. The PPE support fixes the histogram of repeated pairs as well as side and exposure. Count the rows excluded by this extra constraint. For every scalar contrast report the two subsets' contributions and negative cases separately. Compare to dropping only this constraint. Try to construct a scalar counterexample on the **restricted** support. A failed search alone would not justify a new theorem.
2. Check the extension to any exchangeable distribution of pairs of assignments differing by one legal transposition. The local formula in [the earlier note](v4_one_bit_law.md) reduces to the same rectangle inequality even after legal-set restrictions. This draws a reversible pair of tests. It does not justify assuming that the fixed release plus a chosen alternative is exchangeable.
3. A joint judge's order-averaged comparison matrix need not have nested rows or binary scores. Construct a minimal negative example. Count actual negative contributions across the judges and distinguish row signs from signs after averaging. Check whether the corrected Zephyr and fresh Qwen pairs obey the aggregate prediction without changing their pre-specified main questions.

This extension uses standard finite permutation algebra. Novelty should be assessed for the evaluation procedure, its consequence under nested scores and the evidence it predicts. Avoid claiming that the covariance formula is itself a new probability result.
