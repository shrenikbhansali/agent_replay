# Every triple matches, yet the joint instructions can teach a shortcut

[Plan](1138_pre.md) · [evidence lock](../results/program/1138/locked.json) CPU 7896717 · [design and training](../src/arrays1137.py) · [report generation](../src/report1137.py). Development on the same evaluation cited in 1128.

## First three smaller instruction models

[CPU 7897096](../results/program/1138/small3.json) includes OLMo 3 7B, OLMo 2 7B and Granite 8B on Named. The specified main comparison requires two further students. All 16 possible inputs on each of 64 training edits have actual canonical verified answers from the same 32B model. Two choices each retain eight per edit. For each of the four binary fields, remove that field and count how often each combination of the three remaining fields occurs. The two logs have exactly one occurrence of every triple per edit. This includes all lower-order counts, every pair of word orders, and every combination of earlier and current protocol. The same answers are kept in order. No claim of equality extends to arbitrary features that can be computed from all four fields.

In E the first axis mentioned in the earlier and current descriptions is always the same. In O it is always different. A mixes the two designs, with equal numbers of edits in each and one design per edit. In the table the two types of test presentation refer to **first axis mentioned**, irrespective of whether clients, actual coordinate order or sentence order agree. Wrong means the exact opposite image.

| History | Right same | Right different | Wrong same | Wrong different | Overall right | Valid | All 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E | 95.01 | 69.98 | 2.55 | 25.66 | 82.49 | 98.50 | 10.50 |
| O | 83.85 | 92.34 | 14.15 | 5.66 | 88.10 | 98.82 | 33.33 |
| A | 92.21 | 87.81 | 5.29 | 9.55 | 90.01 | 98.65 | 36.50 |

The average benefit of seeing the same kind of four-way combination in training is **16.76 points [16.27, 17.24]**. Separately the benefits on E and O trials are 11.16 and 22.36. The individual averages are +12.45, +32.31 and +5.52. The corresponding reduction in exact wrong images is 15.80. A exceeds the simple mean of E and O by 4.71 points in overall accuracy and 14.58 in all 32, below the 20-point target in these three. Evaluate the specified group of five before treating this as a primary outcome.

## Five students, primary test

[Report 7897447](../results/program/1138/five.json) adds Phi-4 and OLMo 2 13B to the three above. The primary comparison averages these five equally. No additional training for the first three. Each test question has a previous and current declaration, each with two sentences. Read the axis mentioned first in each. The columns below indicate whether those two axes match. Wrong counts the exact opposite image.

| History | Right same | Right different | Wrong same | Wrong different | Overall right | Valid | All 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E | 96.26 | 61.50 | 1.63 | 34.60 | 78.88 | 98.44 | 6.30 |
| O | 83.94 | 93.44 | 14.09 | 4.29 | 88.69 | 98.72 | 29.30 |
| A | 93.53 | 88.59 | 4.31 | 8.99 | 91.06 | 98.64 | 38.30 |

**The four-field combination matters even within a single question.** Average accuracy gain from training on that combination is **22.12 points [21.75, 22.49]**, with 12.31 [11.73, 12.88] on E and 31.94 [31.27, 32.57] on O. Every learner is positive in both directions. The corresponding opposite-image reduction is 21.39 points [21.04, 21.73]. There is only 0.38 point of interaction in validity. We can explain the surface distinction by a comparison of the first-mentioned axes. These data do not tell us if any learner implements that comparison.

| Learner | E gain | O gain | Mean | Opposite reduction | All 32, A vs. mean |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 0.62 | 24.28 | 12.45 | 12.59 | 18.75 |
| OLMo 2 7B | 29.47 | 35.16 | 32.31 | 31.14 | 0.00 |
| Granite 8B | 3.38 | 7.66 | 5.52 | 3.66 | 25.00 |
| Phi-4 | 4.66 | 45.78 | 25.22 | 25.09 | 54.75 |
| OLMo 2 13B | 23.44 | 46.81 | 35.12 | 34.45 | 4.00 |

Giving each edit just one of the two sets of eight wordings but balancing them across edits improves average accuracy over the two uniform policies by 7.27 [6.90, 7.64]. On all 32 the gain is 20.50 [18.25, 22.70]. This barely clears the specified 20-point threshold by point estimate. Relative to O alone the difference is nine points. The interval spans the target and the width excludes training uncertainty. Estimates use the same 200 evaluation pairs. The broader intervention is a test of what matching lower-order frequencies cannot guarantee. It does not show that real collectors usually induce a perfect four-way dependence.


## Extension to seven learners on Named

[CPU 7899074](../results/program/1138/seven.json) retains the five primary fits and adds two students that also appear as *collector model families* in this campaign. OLMo 3.1 32B is the collector in this test, after separate training. Both added students start from the stock instruction weights. Do not count this pooled report as an independent replication of the five.

| History | Right same | Right different | Wrong same | Wrong different | Overall right | Valid | All 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E | 97.09 | 66.37 | 1.17 | 29.74 | 81.73 | 98.69 | 5.07 |
| O | 88.25 | 95.14 | 10.07 | 3.06 | 91.70 | 99.02 | 46.93 |
| A | 95.09 | 91.57 | 3.08 | 6.42 | 93.33 | 98.96 | 53.64 |

The interaction is +18.80 [18.47, 19.12] points for accuracy and −17.79 [−18.10, −17.48] for opposite images. The seven-model mean advantage is +8.83 on E and +28.77 on O. Mistral Small gains +0.53 on E and +22.69 on O. OLMo 3.1 loses 0.25 on E and gains 19.00 on O. All seven have a positive average, but the larger OLMo breaks the pattern of positive signs in both directions. A gains 6.62 points [6.34, 6.89] in mean accuracy and 27.64 [25.86, 29.39] on all 32 relative to the mean of E and O. Against O alone the all-32 advantage is 6.71 points.
