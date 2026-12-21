# Heavy reuse of two examples hurts in the 15-task SuperNI pilot

20 December 2026. [Protocol](503_pre.md) · [decoder](503_decode_pre.md) · [allocation audit](501_results.md) · [device check](522_results.md) · [intervals](514_pre.md) · [stronger follow-up](533_pre.md). The comparison uses [FOREVER's two SuperNI orders](https://aclanthology.org/2026.acl-long.1144/) and 15 tasks with the released instructions and scoring, 100 training items each and 24 distinct training-source diagnostics per task. There are 360 diagnostic prompts shared by all learners. Each arm has one LoRA training draw and one deterministic decoding recipe. We estimate the effect of changing the replay bank and the presentation schedule in this pilot. The authors' complete system and published split are outside this comparison.

**Observed earlier-task mean, in points.** After stage 15, macro-average the final performance of the 14 preceding tasks. Both orders end with task 875, so the set of preceding tasks is the same. S uses no history. E and K replay two items per task, uniform and capped answer-balanced respectively. A implements the audited answer-balanced allocation at its realized size. B has the same count with uniform selection. R repeats the two E items to the A count.

| Reader and order | S | E | K | A | B | R |
|---|---:|---:|---:|---:|---:|---:|
| [OLMo 1B, 7](../results/program/503/olmo1/order7/aggregate.csv) | 44.29 | 43.62 | 44.03 | 41.97 | 45.40 | 37.99 |
| [OLMo 1B, 8](../results/program/503/olmo1/order8/aggregate.csv) | 44.79 | 44.20 | 43.98 | 45.12 | 44.57 | 36.63 |
| [OLMo 7B, 7](../results/program/522/503/olmo7/order7/aggregate.csv) | 50.21 | 51.11 | 49.46 | 49.56 | 51.27 | 46.73 |
| [OLMo 7B, 8](../results/program/522/503/olmo7/order8/aggregate.csv) | 48.30 | 48.19 | 49.20 | 49.64 | 51.29 | 45.22 |

**Decomposition.** Equal mean over the two orders. Paired 95% intervals from 10,000 within-task resamples of prompts shared over arms and orders, conditional on these fitted models and task set. Nominal intervals across exploratory comparisons. [1B](../results/program/514/503/olmo1/intervals.csv) · [7B](../results/program/514/503/olmo7/intervals.csv).

| Contrast on earlier tasks | 1B | 7B |
|---|---:|---:|
| Selection at realized size, A − B | −1.44 [−3.45, 0.56] | −1.68 [−3.58, 0.20] |
| Diversity at matching presentation counts, B − R | +7.67 [4.90, 10.42] | +5.30 [3.14, 7.52] |
| Heavy repetition at fixed storage, R − E | −6.60 [−8.95, −4.31] | −3.67 [−5.95, −1.46] |
| Net A − E, sum of first three | −0.36 [−3.20, 2.37] | −0.05 [−2.36, 2.23] |
| Larger random bank versus strict random, B − E | +1.07 [−1.37, 3.45] | +1.63 [−0.45, 3.64] |
| Selection at strict cap, K − E | +0.10 [−2.10, 2.28] | −0.32 [−1.90, 1.19] |
| Small random bank versus sequential, E − S | −0.63 [−2.69, 1.40] | +0.40 [−1.31, 2.08] |

B − R on **all 15 tasks** is +7.58 [4.88, 10.21] and +4.67 [2.42, 6.96]. The corresponding immediate scores differ by +0.70 [−0.83, 2.21] and +0.67 [−0.95, 2.22]. No final outputs in B or R reach the generation cap. Strict label parsing leaves the contrast unchanged. Omitting any one task gives +6.73 to +8.42 at [1B](../results/program/514/503/olmo1/sensitivity.csv) and +3.63 to +5.30 at [7B](../results/program/514/503/olmo7/sensitivity.csv).

**What is matched.** E or K adds 210 presentations in 20 updates. A, B and R add 7,877 presentations in 500 updates for [order 7](../results/program/522/503/olmo7/order7/cost.csv) and 7,426 in 470 updates for [order 8](../results/program/522/503/olmo7/order8/cost.csv). B uses a larger store. R includes 2.69M and 1.69M history tokens compared with B's 2.21M and 1.46M. B and R also inherit A's unequal *per-task* budgets, which depend on the answer vocabulary. The public-loader 7,343 versus 212 observation in 501 is on a different, full-file population. Never substitute that count into these jobs.

The clearest evidence is that intensive cycling can damage a learner. A larger bank's advantage over modest E remains uncertain. The narrower [matched-length intervention](533_pre.md) uses a constant per-task budget, exact input and supervised lengths, actual tensor dimensions, three different bank draws and the two orders. An agent using retrieved demonstrations and installed programs could behave differently from either supervised learner. That is a separate test.

