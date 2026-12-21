# Which regime is closer to a paired benchmark?

After inspecting 36–39, before computing any local values for empirical distributions. Compute G(ν), C(m), Q(m), Q and C on all 88 human/translation scenarios. The type remains the frozen predicted direction from 36. Use the paired empirical law ν for diagnosis only. Its projected m is the expected frequency of each randomized first grade. No algorithm is permitted to consult these exact marginals when simulating an actual first log. A conditional-on-realized-log analysis would pose a distinct question.

Prediction: both Q(m), C(m) should fall below the respective global constants in most scenarios. In every coarsened binary comparison, the local gap is zero to solver tolerance by the one-contrast argument. In the ternary case the local ratio need not increase. Expect no large gap (>1.5 leading label multiplier) on the two NLLB contrasts, where both metrics apply to most cases, even with the unusually high tie proportion. Record the implied label multiplier, directions, endpoint grade probabilities, actual proxy performance, and discrepancies with the finite-budget comparisons. Use primal and dual comparisons, sublinear interpolation over the positive quadrant and separate log-marginal and full-law diagnostics, without relying on exact floating-point equalities.

Secondary analytic check: use a single ★ with k two-tag groups and variable contamination cap as in 41. Show that increasing the cap continuously reduces the gain. Use a normalized k-label figure and finite sandwich including pilot. This is a constructed demonstration. CPU workers at most 20 min.
2026-12-15T05:18:05+00:00

## Conditioning at very rare margins

7759742 and 7759743 failed the explicit primal-vs-dual check near a binary Q(m) of 2/623 in the 2024 en→es comparison. 7759769 found that eliminating inactive, exactly additive strata and multiplying all binary scores by 20 before solving the quadratic primal, then restoring units, brought the residual below 3e−9. This follows a numerically tiny *squared* objective in those cases. Now use the same reduction on all cohorts and check every binary value against the new analytic formulas in 43. Do not change reported precision or tolerances. First attempt in src/prior/local_real_v1.py and results/local. New output in results/local_v2.
