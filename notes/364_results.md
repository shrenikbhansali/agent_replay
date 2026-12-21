# Can a later agent use a collector's decisions to calibrate new programs?

[Design](363_refresh_pre.md) · [Selectors](364_tests_pre.md) · [Record](../src/renew.py) · [Fitting](../src/retune.py) · [Score](../src/refreshscore.py) · [1B](../results/skills/spider/learn348/refresh363/results_1/groups.csv) · [7B](../results/skills/spider/learn348/refresh363/results_7/groups.csv)

The 7B collector makes at most one submission on each SQL task. The successor learns from 2,271 of its approvals on the first 4,311 tasks. The remaining 1,436 requests supply the comparison log. Re-execute all procedures on these requests to derive tests from the old outcome. 1,314 had a valid submission and 745 received approval. Derive the set of outcomes permitted by order-sensitive or order-insensitive evaluation, with one possible answer outside the proposed list. No grade of a new SQL program is needed to fit the harness. Fresh executions and token generation still cost resources. For evaluation, the same programs are scored independently on 1,244 development questions from 28 other databases. Differences give paired 95% percentile intervals from 10,000 resamples of those databases. This is one trajectory and training seed per size on a previously studied split.

## Effects at one generation

| Policy or effect, percent or points | 1B | 7B |
|---|---:|---:|
| Original direct D | 11.25 | 38.91 |
| Original untyped G | 14.87 | 36.41 |
| Original, retrieved M | 13.83 | 42.36 |
| Original, random X | 13.59 | 39.55 |
| Updated on D, deploy D | 31.43 | 46.95 |
| Updated on D, deploy G | 32.07 | 42.44 |
| Updated on D, deploy M | 27.89 | 46.46 |
| Updated on D, deploy X | 27.97 | 43.17 |
| Change on D | +20.18 [16.25, 25.07] | +8.04 [5.08, 11.28] |
| Change in M − D | −6.11 [−9.87, −2.77] | −3.94 [−7.24, −0.94] |
| Change in M − X | −0.32 [−3.33, 2.61] | +0.48 [−2.89, 3.74] |
| Updated M − X | −0.08 [−2.14, 2.09] | +3.30 [0.64, 6.27] |
| Updated learned choice before generating | 31.51 | 47.03 |

The reduction in retrieved versus direct performance after training comes with a comparable reduction for random examples. A claim about displacement of memory content is unwarranted. At 7B there is some evidence of a benefit from choosing the right examples. A question-only router barely changes the one-generation result. The next [experiment](366_prompt_pre.md) varies the prompt during training too. A shift in length or instruction format could drive this effect.

## Four calls after the same weight update

| Procedure or comparison | 1B | 7B |
|---|---:|---:|
| First executable | 37.30 | 52.17 |
| Ordered vote | 39.07 | 53.22 |
| Vote preferring M in ties | 39.55 | 53.70 |
| Logistic on identified outcomes | 41.16 | 54.98 |
| Pairwise weak preferences | 40.11 | 56.11 |
| Minimax over priority lists and voting | 39.15 | 53.86 |
| Set loss fitted to original procedures | 41.24 | 56.11 |
| Set loss re-fitted to updated procedures | 40.59 | 55.47 |
| Re-fit minus frozen, primary | −0.64 [−1.65, 0.40] | −0.64 [−1.63, 0.22] |
| Re-fit minus vote | +1.53 [0.47, 2.96] | +2.25 [1.19, 3.46] |
| Give re-fit all new labels on calibration | −0.08 [−0.80, 0.44] | +0.88 [0.21, 1.58] |
| Any one procedure succeeds, diagnostic | 47.03 | 62.54 |

The primary test for revisiting calibration after learning is negative. A learned procedure can help compared to voting, but the value of re-fitting remains unestablished. There is also no dominant method of dealing with incomplete labels. The entries with full supervision are changes versus the re-fit, using a privileged extra set of training labels after the primary choices were locked. The four calls together read 1,341,860 model input tokens and produce 163,931 or 155,364 output tokens on development. D alone reads 259,392 and produces 39,639 or 39,403. See [1B](../results/skills/spider/learn348/refresh363/results_1/summary.csv) and [7B](../results/skills/spider/learn348/refresh363/results_7/summary.csv) for all choices and costs, including the two- and three-procedure variants.

## How many tests did we recover?

After direct training, 1,016 (1B) and 993 (7B) requests have fully determined labels for all four procedures. Of 745 past approvals the counts are 731 and 728. Of 691 other requests 285 and 265 are fully resolved. Current failures of execution are always identified. For the direct prompt the counts of **valid** outputs identified are 648 out of 925 (1B) and 881 out of 1,112 (7B). The old answer can certify failure when a new answer cannot agree with an old success, or when it matches an old rejection. The remaining cases include improvements that the earlier collector was unable to verify. Every possible-outcome claim was checked against the grading stage. [367](367_results.md) distinguishes the contribution of history from that of validity and duplicate outputs.
