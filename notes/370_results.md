# Does weight training change which mistakes the archive can supply?

[Initial exercise](369_repair_pre.md) · [Balanced intervention](370_sibling_pre.md) · [Construction](../src/sibling.py) · [Paired results](../src/foldinsight.py) · [Review experiments](372_replay_pre.md)

Each of 2,271 tasks is known to have passed the 7B B collector's original verification. A freshly run candidate must agree with the approved one in row sequence to be counted here as an exact match. This **sufficient** criterion for approval on one task can undercount correct solutions when two outputs differ only in their order. We carry that ambiguity forward. There is no comparison against a reference SQL string or fresh judgment.

At either size, each of four models receives 108 steps on 1,703–1,704 approvals in three folds. Each is asked to solve one of its own folds and the one from the remaining databases. Every archived task therefore receives one attempt from each role. Each attempt is direct (D) or conditioned on the same three retrieved examples (M). The index within a given question is fixed across solvers. None of its examples are from the target database. Full trains 144 steps on the entire archive, and original uses no training. Counts are over the same questions throughout.

| Size, input | Original | Full | Seen | Held | Seen − Held in points | Lower estimate with adverse ambiguity |
|---|---:|---:|---:|---:|---:|---:|
| [1B D](../results/skills/spider/learn348/refresh363/sibling370/effects_1/groups.csv) | 397 | 1,305 | 1,235 | 1,014 | +9.73 [7.86, 11.63] | +8.81 [6.87, 10.75] |
| 1B M | 462 | 1,036 | 974 | 866 | +4.76 [2.96, 6.58] | +4.05 [2.14, 5.96] |
| [7B D](../results/skills/spider/learn348/refresh363/sibling370/effects_7/groups.csv) | 1,594 | 1,844 | 1,852 | 1,670 | +8.01 [6.28, 9.86] | +7.49 [5.69, 9.38] |
| 7B M | 1,481 | 1,672 | 1,650 | 1,596 | +2.38 [0.93, 3.76] | +1.98 [0.48, 3.40] |

The difference in the Seen advantage between M and D is −4.98 points [−7.26, −2.82] for 1B and −5.64 [−7.65, −3.69] for 7B. The intervention measures training on a fold containing both the question and its database versus training on another fold. It confounds question memorization with database and neighborhood effects. Intervals use 10,000 paired resamples over the 111 databases represented in the approval set. They condition on all four learner fits and the particular fold assignment. The adverse column allows all Held ambiguous cases to count as successes while ignoring any ambiguous gains available to Seen.

At 1B, much of the D change is a decline in execution errors, 647 versus 827. At 7B there are 237 versus 333 execution errors and 172 versus 256 executable results with a provably wrong bag. Individual tools can replace expository labels with execution signals in this setting. Even among the 745 later approved tasks from the log, many databases overlap the prefix. There the 1B full model matches 426 D and 335 M answers, and the 7B one matches 597 D and 542 M. The full learner's D rates (57.2% and 80.1%) are much closer to its archive rates (57.5% and 81.2%) than to Held (44.6% and 73.5%). Thus one cannot simply presume the new exercises better reflect the mistakes to expect. The new-database repair evaluation has to answer this separately. The main value of this intervention is to create matched attempts without acquiring new teaching targets.
