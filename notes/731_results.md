# Correcting an average list preference loses useful information

20 December 2026 · [Planned analysis](722_pre.md) · [Numerical checks and excluded runs](730_checks.md) · [Tree scorer](../src/trie730.py) · [Analysis](../src/transfer731.py)

A, M and N are the historical, refreshed and hidden specialists from [STE](712_results.md) and [SGD](693_results.md). Each column below measures selection of an API name from all declared names. Score the canonical spelling and the start of the argument object. The menu in the prompt and the inventory of actions that the scorer considers are different objects. Even when the menu is absent the scorer can consider all candidate names. There are no argument scores or generated-call claims in this test.

## Main failure

Subtracting the shift in log scores caused by the current list, averaged over a release cohort and over archive inputs, **reduces** method accuracy in every A and M case. Here raw uses the full list, blank omits it, shift applies the adjustment, and per-name removes the adjustment for each name separately. Neutral subtracts full-display scores on three content-free prompts. Absolute subtracts the mean full-display score for the individual method on the retained archive.

| Setting | Fit | Raw | Blank | Shift | Per-name | Neutral | Absolute | Shift minus raw, points [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| STE 7B | A | 66.88 | 8.00 | 50.13 | 4.25 | 71.00 | 71.75 | −16.75 [−24.13, −9.25] |
| STE 7B | M | 82.00 | 7.88 | 57.88 | 7.00 | 77.75 | 78.00 | −24.13 [−30.00, −18.13] |
| STE 7B | N | 59.75 | 82.25 | 60.00 | 24.13 | 64.00 | 69.75 | +0.25 [−1.37, 1.87] |
| STE 1B | A | 49.88 | 5.38 | 38.13 | 3.38 | 59.13 | 58.25 | −11.75 [−19.13, −4.37] |
| STE 1B | M | 71.75 | 5.88 | 43.50 | 4.38 | 60.75 | 68.75 | −28.25 [−33.13, −22.75] |
| STE 1B | N | 13.25 | 68.88 | 5.25 | 3.13 | 38.63 | 47.00 | −8.00 [−14.25, −2.50] |
| SGD 7B | A | 89.04 | 69.86 | 75.41 | 69.73 | 89.32 | 84.50 | −13.63 [−15.15, −12.13] |
| SGD 7B | M | 96.96 | 71.76 | 81.02 | 75.28 | 95.80 | 90.68 | −15.94 [−17.62, −14.25] |
| SGD 7B | N | 81.42 | 92.63 | 80.62 | 76.48 | 73.84 | 79.16 | −0.79 [−1.27, −0.38] |
| SGD 1B | A | 74.52 | 68.07 | 65.89 | 58.33 | 79.92 | 82.58 | −8.63 [−10.43, −6.79] |
| SGD 1B | M | 91.50 | 68.93 | 77.24 | 72.02 | 88.14 | 87.90 | −14.26 [−16.08, −12.45] |
| SGD 1B | N | 63.08 | 94.52 | 55.70 | 66.24 | 71.07 | 77.83 | −7.38 [−9.16, −5.55] |

The primary differential gain for 7B STE is +7.38 [−0.50, 15.25] points in A versus M. Both changes are negative. M after correction trails N with the blank prompt by 24.38 [16.75, 31.25]. The corresponding SGD deficit is 11.61 [9.58, 13.63]. The small improvements from neutral or absolute calibration of A never catch the stronger M in these panels. Intervals condition on the fitted systems and resample tools within release for STE or dialogues within service for SGD. Both assessments include the final batch of tools.

## Why a correction could be predictable yet harmful

Center each list-induced change across candidate names. Normalize mean squared prediction error by the error of predicting no change. On STE for the 7B current learner, the release-level shift retains 97.25% of the original error. Pooling across a release erases highly specific changes. The per-name estimate leaves only 2.84% of the squared error, yet subtracting it leaves only 7.00% accuracy. Predicting the bulk of a score change is a poor proxy for improving the next decision. On adjacent lists, restricted to the names visible in both, the per-name error ratio rises to 71.36%. With SGD and the M learner the ratios comparing full and absent lists are 53.98% and 24.39% for cohort and name respectively.

At 7B the original partition beats 29 of 32 random partitions in STE A and 28 in M. The corresponding SGD counts are 16 and 15. None of these results supports deploying cohort subtraction. The baseline that estimates a mean on the entire assessment batch is in the score tables as a diagnostic only.

## Scope and cost

The corrected runs use 16,614 prompts and 830,700 candidate branches per size for STE. They use 92,850 and 1,485,600 for the five SGD orders. Total measured in-process times summed over fits are 670 and 2,627 seconds respectively for 7B and 214 and 1,018 for 1B. Per-fit provenance includes the source checkpoint, environment and validation tests. Six unstarted runs of the pilot were retired after the earlier normalization finding. No pilot output enters these summaries.

[STE 7B](../results/program/731/7/ste/0/AMN/effects.csv) · [STE 1B](../results/program/731/1/ste/0/AMN/effects.csv) · [SGD 7B](../results/program/731/7/sgd/12345/AMN/effects.csv) · [SGD 1B](../results/program/731/1/sgd/12345/AMN/effects.csv) · [STE score transfer](../results/program/731/7/ste/0/AMN/error_ratio.csv) · [SGD score transfer](../results/program/731/7/sgd/12345/AMN/error_ratio.csv).
