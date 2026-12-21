# How much of the rescue requires different weights?

[Design](417_fallback_pre.md) · [Frozen decisions](../src/decide417.py) · [Audit](../src/grade417.py) · [7B](../results/skills/spider/learn348/refresh363/reps373/fallback417/results_7/summary.csv) · [1B](../results/skills/spider/learn348/refresh363/reps373/fallback417/results_1/summary.csv). Report the average over all three 373 optimizer and sampling draws per question. Intervals resample 28 development databases, conditional on the realized draws and on selecting the comparison on these data. D and M training mean without and with related demonstrations in the training input. D, M and X calls use zero, three similar or three arbitrary cases respectively. G drops schema types and uses no cases. A, B are direct samples and C, E use retrieved cases.

The [earlier measurement](416_results.md) considered a version that gives the incumbent every chance to submit a valid program before relying on an alternative. Its fallback still produces just one graded submission. Every new call in the table is conditional on all earlier selected panels having **no valid output**. Mean calls include requests that never need help. A single arrival can still require ten or eleven calls. Variants with alternate weights require another training run or access to a stored adapter.

| Starting from D training with DMX | 7B calls | 7B score | 7B gain [95%] | 1B calls | 1B score | 1B gain [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Submit | 3.00 | 55.25 | — | 3.00 | 38.67 | — |
| One G, same weights | 3.08 | 56.06 | +0.80 [0.42, 1.21] | 3.24 | 40.65 | +1.98 [1.27, 2.76] |
| One G, other weights | 3.08 | 56.27 | +1.02 [0.66, 1.44] | 3.24 | 40.89 | +2.22 [1.33, 3.28] |
| Other weights DMX, then each MCE | 3.45 | 57.40 | +2.14 [1.46, 2.80] | 4.36 | 41.83 | +3.16 [2.19, 4.29] |
| Stop at first valid G A B C E, same weights | 3.28 | 56.89 | +1.63 [1.12, 2.16] | 3.87 | 41.96 | +3.30 [2.33, 4.36] |
| Stop at first valid D M X G A B C E, other weights | 3.39 | 57.50 | +2.25 [1.57, 2.96] | 4.22 | 42.79 | +4.13 [2.86, 5.55] |

These triggers can only improve on the baseline under a verifier that always rejects an invalid program. The four-agent order gains +0.51 [−0.06, 1.08] over single-adapter retries at 7B, and −0.13 [−1.06, 0.81] at 1B. Stopping at the first executable result from the alternative weights outperforms same-weight retries by 0.62 [0.08, 1.19] at 7B and 0.83 [0.17, 1.60] at 1B. It has eight new proposals available instead of five. The count of calls is only part of this cost. At 7B the starting prompt and completion tokens total 941 and 93. The four-agent order takes 1,116 and 112 in expectation. The two retry orders take 1,021 and 104 or 1,067 and 110, respectively.

### Hold every request to exactly three calls

When the first two proposals fail, use the last call for a fallback. Otherwise ask X and apply the original selector. A valid X can be missed. The main comparison is the other weights' direct prompt. A learned choice can also select the fallback on 1,436 older probe commitments by maximizing the number of logically certified successes. A conservative variant maximizes the sum of worst-case paired gains on the probe. It keeps the original call after D training in every draw, at both sizes. That rule has a certificate on its probe, with no corresponding guarantee on fresh inputs.

| Third call if first two fail | 7B score | 7B gain [95%] | 1B score | 1B gain [95%] |
|---|---:|---:|---:|---:|
| Direct with M training | 55.17 | −0.08 [−0.55, 0.41] | 38.45 | −0.21 [−0.75, 0.44] |
| G with D training | 55.41 | +0.16 [−0.41, 0.76] | 39.87 | +1.21 [0.38, 2.08] |
| G with M training | 55.68 | +0.43 [−0.14, 1.02] | 40.22 | +1.55 [0.63, 2.62] |
| Learned from certified successes | 55.68 | +0.43 [−0.17, 1.05] | 39.74 | +1.07 [0.37, 1.94] |

At 7B the learned choice is M-trained G twice and D-trained G once. It fixes 1.07 points of questions and loses 0.64. At 1B it chooses M-trained G twice and an M-trained retrieval sample once. It fixes 1.88 and loses 0.80 points, slightly behind G with the original weights. Starting instead with M-trained DMX, the learned replacement gains 0.62 [0.23, 0.99] at 7B and 1.82 [0.90, 2.85] at 1B. Both still trail the strongest starting treatments. On the direct starting agent the difference between two versions of G is +0.27 [0.00, 0.56] at 7B and +0.35 [−0.20, 1.00] at 1B.

The main weight-switching hypothesis has little support here. A fixed alternative prompt or simple retries are serious controls. This experiment used stored calls from the same paired runs as the discovery. It did not measure the time cost of sequential adapter switching.
