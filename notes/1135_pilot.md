# Which two prompts matter, even with the amount and timing of evidence fixed?

[Plan](1135_pre.md) · [source](../src/choice1135.py) · [report 7899269](../results/program/1135/granite.json) · [Granite census](1107_pilot.md) · [frozen forecasts](1108_pilot.md). Development. Exclude the original question 107. Of 228 eligible requests, 227 share their step with at least one other. We compare all 311 pairs in those 62 updates. Both histories demonstrate a single conversion in both directions at *the same step* using real approved requests. Only the allocation of four of the 498 answers to contexts differs. These are comparisons of separate training runs.

## Differences in percentage points

| Absolute difference | Pair mean | Median | 90th | Max | At least 10 | Step mean | Same edit, mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| All eight correct | 19.71 | 12.50 | 47.00 | 80.00 | 179 | 19.68 | 15.54 |
| Copies X | 19.70 | 6.75 | 60.63 | 99.88 | 135 | 19.19 | 14.03 |
| Opposite X | 19.67 | 6.75 | 60.50 | 99.88 | 135 | 19.15 | 14.00 |
| Correct X | 18.08 | 8.38 | 47.88 | 92.63 | 136 | 17.84 | 14.24 |
| Correct M | 0.36 | 0.25 | 1.00 | 1.88 | 0 | 0.36 | 0.36 |
| Valid | 1.93 | 1.56 | 4.13 | 8.00 | 0 | 1.89 | 1.64 |
| Regions changing all-eight status | 27.00 | 23.00 | 53.00 | 80.00 | 259 | 26.90 | 23.46 |
| Switch between right and opposite X | 16.54 | 6.13 | 47.63 | 92.50 | 129 | 16.19 | 12.42 |

X denotes conflicting clients and M matching. The first six rows take an absolute difference between two run-level averages. The last two count a change in either direction on the same individual cases. Step mean gives equal weight to each of the 62 steps. The last column restricts to 78 pairs that also share the same type of edit, drawn from 49 steps and 120 requests. Among these 33 differ by at least ten points on all eight. A change in the particular example matters even at fixed coverage and placement. This does not make the pairs independent or imply any change in non-map capabilities.

## Choose a question without using evaluation results

Within each step separately, pick one eligible intervention. Average each outcome equally over the 62 chosen runs. The baseline is the expectation over a uniform choice within each step. The last row looks at evaluation accuracy, so it is only a reference.

| Rule | All eight | Difference from uniform and 95% interval | Copies X | Right X | Valid |
|---|---:|---:|---:|---:|---:|
| Uniform | 42.51 | — | 18.15 | 67.06 | 95.81 |
| Seven-model initial preference | 40.18 | −2.33 [−2.87, −1.79] | 22.02 | 64.20 | 96.14 |
| Granite initial preference | 47.69 | +5.19 [4.70, 5.69] | 15.77 | 70.93 | 96.13 |
| Extra loss in the step | 50.27 | +7.76 [7.15, 8.36] | 10.46 | 74.62 | 95.67 |
| Probe after three more steps | **53.34** | +10.83 [9.94, 11.73] | 8.02 | 77.51 | 95.84 |
| Best all eight in the step | 57.72 | +15.21 [14.02, 16.39] | 6.36 | 79.49 | 95.82 |

The initial preference is the advantage in mean log likelihood of the two agreements over the two conversions before practice. Extra loss uses the actual changed step. The probe score is X3 in 1108 and uses eight training questions that cannot be exchanged. The probe ranks the two options in a pair better than extra loss, and the best-scoring question in a group gives a 3.07 point higher average. The intervals resample regions at fixed decisions and training runs. This is neither a test of making all 62 changes together nor a prediction for new students.
