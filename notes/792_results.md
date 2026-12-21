# Do malformed responses explain dependence on the interface?

20 December 2026, 23:30 UTC · [Analysis plan](792_plan.md) · [Reconstruction code](../src/account792.py) · [Job 7856082](../logs/ed-gaps792a-7856082.log)

The answer depends on the study. In the STE interventions almost all of the advantage survives removing the contribution from any comparison with an invalid call. The same holds for the mixed learner's transition into new dialogue services in the first order. In contrast, continually training with examples on every dialogue can make a learner unable to form a valid call in the absence of demonstrations. Use caution in interpreting these systems.

## Two complementary decompositions

Every output is either correct, invalid, a valid call to the wrong method, or a valid call to the right method with wrong arguments. Subtracting the latter three error categories gives the difference in exact calls. An error category can *increase* when another shrinks. The columns below are signed reductions in each type of error, in percentage points.

We also take the original signed success contrast, set it to zero on any comparison with at least one invalid response, and keep the original denominator. This gives the contribution from the subset where **all four outputs are valid**. The last two columns use this convention. The valid fraction has the same weighting as the primary estimate. It is a post-treatment subset. We make no assumption about whether what the model would have answered after repairing the schema would be correct.

| 7B comparison | Exact | Invalid | Wrong method | Wrong arguments | All valid (%) | All-valid contribution [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| [STE list access](../results/program/792/olmo7/748/123_AO/effects.csv), 833 | 28.99 | −0.28 | 45.53 | −16.26 | 99.09 | 28.87 [19.60, 37.87] |
| Same requests, order | 15.08 | −0.04 | 26.27 | −11.16 | 99.60 | 15.02 [8.98, 21.46] |
| [STE reassignment](../results/program/792/olmo7/761/all/effects.csv), earlier R−J | 26.75 | 0.49 | 34.71 | −8.46 | 98.89 | 26.80 [16.12, 38.69] |
| Incoming R−K | 32.04 | 0.47 | 39.53 | −7.96 | 99.18 | 31.56 [22.58, 40.96] |
| [STE token weights](../results/program/792/olmo7/775/all/effects.csv), earlier A−M | 3.39 | 0.21 | 16.35 | −13.18 | 98.75 | 3.39 [−5.08, 12.45] |
| [SGD order 1](../results/program/792/olmo7/765/1_MLBP/effects.csv), B incoming novel calls | 24.37 | 3.74 | −1.67 | 22.31 | 96.04 | 24.00 [17.92, 30.20] |
| SGD order 1, earlier L−P | 2.95 | 1.17 | 1.27 | 0.50 | 4.53 | 1.98 [0.74, 3.48] |

The first two rows compare matched and conflicting displays on the newly enrolled requests. The next three rows compare retrieval benefits in copies starting from identical weights. The next row subtracts the retrieval benefit after practice from its value before practice. The last compares the retrieval benefit after practice under two full training histories. The denominator in this last comparison is all earlier requests. An apparent change from 2.95 to 1.98 is not evidence of a reliable skill effect, as the set of jointly valid comparisons is so small. The mixed arm is a more informative check in this population.

At [1B](../results/program/792/olmo1/748/1_AO/effects.csv), jointly valid comparisons contribute 30.41 points to the 31.43 point access gap and 20.20 to the 20.33 point order gap. The [earlier R−J and incoming R−K readouts](../results/program/792/olmo1/761/all/effects.csv) are 14.26 of 15.90 points and 35.26 of 38.80. All exact contrasts and paired confidence limits were independently reconstructed from the case tables, including the [1B loss study](../results/program/792/olmo1/775/all/effects.csv). Both identities were verified on 10,000 draws per contrast. As before, these intervals condition on the specific fitted agents. Rounding can affect sums.

**Interpretation for the paper.** The list and demonstration studies provide evidence of a change in which skill is selected. They also show why counting correct selections overstates the gain in actually solving a request. On the new dialogue combinations, the function is often already clear and the value of the examples lies in getting the arguments right. Keep both error sources visible in the paper. Do not generalize this difference between tasks until it is checked on the remaining orders.
