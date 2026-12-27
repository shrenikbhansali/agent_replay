# Is the variation within a source pair reproducible?

27 December 2026. Known results include [the order estimates](../paper/implicit/implicit.pdf), the [interval lower bounds](v4_offset_limit.md), a [text predictor](v4_lexical.md) and first-seed Qwen and OLMo previews. A source-based correction cannot reconcile many decisions. Independently fitted networks can disagree even under identical labels. The next question is how much of the change reproduces at the level of specific answers. The original three-seed comparisons are an exploratory diagnostic. For Qwen3 and OLMo 3 only the first seed exists so far. Use the same statistic once all three fits are verified.

## Quantity

Give each comparison one row. Write $z_k$ for the vector of changes in the DPO logit, original minus reversed credit, for paired seed $k$. The reference cancels. Keep a consistent orientation for the two source IDs in each row. Use the two H4 panels (strict and tied with unambiguous joins) and the two disjoint external rosters. Require two distinct identified sources. For a fixed orthogonal projector $P$ and $K=3$ paired fits, define

$$
C(P)=\frac{1}{n K(K-1)}\sum_{j\ne k} z_j^\top P z_k.
$$

Under independent training draws with a common mean vector $\mu$ conditional on the inputs, $\mathbb E C(P)=\|P\mu\|^2/n$. This cross-product eliminates the additive noise energy of a single draw. Pairing can correlate the original and reversed fits within a seed. Distinct paired seeds are the independence assumption. Report the three separate cross-products and the raw average squared size on the diagonal. Give ratios only with a positive denominator. A ratio of estimators need not be unbiased, or in the unit interval. Do not clip it. With three seeds the individual cross-products are essential.

1. **Source.** The row for a comparison of $a$ and $b$ is $e_a-e_b$. Project onto this incidence matrix. Also fit an unrestricted constant for each unordered source pair with orientation respected. The former space is contained in the latter. The residual under the latter has mean zero within each oriented pair in each seed.
2. **Within-pair.** Measure $C(I-P_{pair})$ directly. Check $C(I)=C(P_{source})+C(P_{pair}-P_{source})+C(I-P_{pair})$ numerically for all seed pairs. Denote the fraction within-pair by $C(I-P_{pair})/C(I)$. A reproducible component outside the pair space could reflect wording, content, length, clipping, prompt type or a model's interaction with the answer. Its presence would contradict an explanation consisting solely of source-specific offsets plus independent zero-mean fluctuations.
3. **Simple predictors.** After removing source-pair means, add the difference in answer length, log length and the frozen lexical predictor, using a common linear slope per feature. Give length only, lexical only and joint residuals. This is a descriptive in-sample projection, with no claim about out-of-sample forecasting. Use the fixed original Zephyr lengths and subword predictor for all readers so that the subspaces depend only on the test cases.
4. **Controls.** Repeat subtracting equal-loss from randomized credit where available. Restrict also to untruncated answers of lengths within a factor of 1.25, and restrict to the shortest 95% of comparisons ranked by maximum answer length to check for length outliers. Retain every comparison at the quantile boundary. Keep a robust sensitivity replacing each entry by its sign before projection.

No adaptive thresholds. Report each fixed panel descriptively. Do not treat prompts reused across seeds, pairs, readers or assignments as independent. The sensitivity of binary choices and the variance of a continuous contrast answer different questions.
