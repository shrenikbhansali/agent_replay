# A small random buffer is a serious baseline

20 December 2026. [Design](513_pre.md) · [paired audit](514_pre.md) · [TRACE selection](../BENCHMARK_AUDIT.md) · [growing-buffer result](500_results.md). Each number below is a task-macro score on the 100-point scale in the training-source pilot. All 16 streams completed with all nine sets of 512 generations per stream. The 73,728 generations reuse the same diagnostic prompts across methods. One independent learner per arm and order. No alignment corpus. These numbers address the choice of replay comparator for agent learning.

Use 200 new examples per task. At each of stages 2–8 train on an additional 80 examples after the current block. Each condition adds 560 presentations and 35 update steps. The reservoir and task-balanced methods store 80 prior examples in total at each boundary. The latest-only buffer contains the 80 most recent examples. Current-only samples 80 extra examples of the present task. This implements fixed capacity in rows. The earlier [study 500](500_results.md) happens to have the same presentation count for E10 and C10 but 38 additional updates and a different timing curve.

| Reader, order | Reservoir | Task balanced | Latest only | Current only | Reservoir advantage over current, earlier 7 | Final task | Added tokens, reservoir / current |
|---|---:|---:|---:|---:|---:|---:|---:|
| [OLMo 7B, 1](../results/program/513/olmo7/order1/aggregate.csv) | 47.48 | 47.47 | 42.01 | 44.64 | +3.33 | −0.66 | 158,696 / 194,457 |
| [OLMo 7B, 2](../results/program/513/olmo7/order2/aggregate.csv) | 49.12 | 47.77 | 48.43 | 44.37 | +5.21 | +1.56 | 95,462 / 205,049 |
| [Zephyr, 1](../results/program/513/zd/order1/aggregate.csv) | 51.59 | 51.32 | 48.29 | 43.78 | +9.14 | −1.47 | 169,026 / 213,580 |
| [Zephyr, 2](../results/program/513/zd/order2/aggregate.csv) | 49.88 | 49.36 | **51.06** | 46.54 | +3.15 | +4.69 | 106,392 / 223,411 |

The last two score columns are reservoir minus current-only. Tokens include both input and target before padding. Reservoir sampling touched 209 different prior examples in order 1 and 194 in order 2. The task-balanced method touched 206 in both. The latest-only condition used 560, with much higher peak memory in token bytes. The strongest final comparator depends on order.

## Conditional differences

The [audit code](../src/audit514.py) uses 10,000 paired resamples of prompt IDs within each task. The same item is paired across the two orders. Numbers below average the two order effects. Intervals condition on tasks, seeds and fitted weights.

| Difference in points | [OLMo 7B](../results/program/514/513/olmo7/intervals.csv) | [Zephyr](../results/program/514/513/zd/intervals.csv) |
|---|---:|---:|
| Reservoir minus current, first seven at end | +4.27 [1.86, 6.73] | +6.14 [3.58, 8.70] |
| Reservoir minus current, all eight at end | +3.79 [1.59, 6.03] | +5.58 [3.28, 7.87] |
| Reservoir minus current, immediately after each task | −2.75 [−4.41, −1.13] | −1.83 [−3.54, −0.10] |
| Balanced minus reservoir, first seven at end | −0.61 [−1.41, 0.17] | −0.20 [−1.77, 1.45] |
| Reservoir minus latest, first seven at end | +3.41 [1.57, 5.23] | +1.15 [−1.68, 3.98] |

[OLMo sensitivity](../results/program/514/513/olmo7/sensitivity.csv) · [Zephyr sensitivity](../results/program/514/513/zd/sensitivity.csv). Removing Py150 and MeetingBank changes the all-task reservoir advantage to +1.29 and +6.62 points respectively. For OLMo the remaining six favor current repetition in order 1 by 1.15 points. With all eight, OLMo has four positive and four negative task differences after averaging the orders. Zephyr has six positive and two negative. Use these sensitivities to describe concentration. Never select the comparison on that basis.

**Decision.** Carry both random reservoir and latest-success replay into the agent design. Stratified selection has no clear advantage here. A new learner needs to justify its selection or intervention at the time it serves the next task. A higher final score can hide worse immediate performance. Count the source episodes, states within an episode and tokens separately. At the same 80-record capacity, Zephyr order 1 used at most 125,160 bytes for the reservoir tokens and 280,280 bytes for the latest-only method. These are token-array costs and exclude bookkeeping.
