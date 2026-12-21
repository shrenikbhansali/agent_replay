# Replay improves the final score and costs immediate task performance

20 December 2026. [Data audit](../BENCHMARK_AUDIT.md) · [protocol](500_pre.md) · [decoding](500_decode_pre.md) · [verification](511_results.md) · [sensitivity protocol](514_pre.md). **Training-only calibration.** Two 7B readers, two orders, four arms, eight tasks, one training draw. All 16 runs completed. The 73,728 generations cover the unmodified reader and all eight stages. In all four panels the arms agreed exactly on outputs before training and after the first common stage. Task metrics differ, so a 100-point macro scale is used here. These are not percentages of agent tasks solved.

Each task supplies 200 distinct training prompts and 64 separate diagnostic prompts. S is sequential training alone. E1 and E10 use 2 and 20 fixed historical examples per earlier task per stage. C10 uses current-task examples instead, with the E10 batch sizes and update schedule. E10 and C10 both spend 560 extra presentations and 38 additional optimization steps. E1 spends 56 and 7. This calibration uses the original data variant with two orders from [SEEKR](https://aclanthology.org/2024.emnlp-main.190/). [TRACE](https://arxiv.org/abs/2310.06762) also included alignment data in its released replay setup. The subset, training recipe, model choice, prompt limits and absence of alignment data prevent direct comparisons to published scores.

| Reader and order | S | E1 | E10 | C10 | E10 − C10 final | Earlier seven | Last | Extra E10 / C10 tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [OLMo 1st](../results/program/500/olmo7/order1/aggregate.csv) | 41.65 | 42.11 | 47.78 | 42.94 | +4.84 | +5.55 | −0.13 | 170,657 / 194,696 |
| [OLMo 2nd](../results/program/500/olmo7/order2/aggregate.csv) | 37.41 | 43.54 | 49.43 | 44.35 | +5.08 | +5.14 | +4.69 | 127,723 / 246,160 |
| [Zephyr 1st](../results/program/500/zd/order1/aggregate.csv) | 40.20 | 46.89 | 52.37 | 43.85 | +8.52 | +9.79 | −0.39 | 182,776 / 216,027 |
| [Zephyr 2nd](../results/program/500/zd/order2/aggregate.csv) | 38.38 | 48.62 | 49.39 | 46.47 | +2.93 | +3.79 | −3.13 | 140,076 / 266,832 |

The last two score columns are E10 minus C10 at the final stage. The final task is 20Minuten in order 1 and ScienceQA in order 2. Token totals include inputs and targets before padding. Current-task repetition often spends more tokens. Equal examples, equal steps and equal tokens are three different interventions.

### Paired diagnostics

[Independent audit script](../src/audit514.py) verified all file hashes and rebuilt final and immediate scores and backward transfer from individual rows. Intervals resample diagnostic prompt IDs within each fixed task 10,000 times, pairing the same item across methods and both orders. Orders are averaged before resampling. They share examples and are not independent. These intervals omit variation in training, model choice, task selection and order beyond the selected pair.

| Average E10 − C10 in points | [OLMo](../results/program/514/500/olmo7/intervals.csv) | [Zephyr](../results/program/514/500/zd/intervals.csv) |
|---|---:|---:|
| Final macro score | +4.96 [3.17, 6.79] | +5.72 [3.54, 7.89] |
| Final score on earlier tasks | +5.34 [3.32, 7.41] | +6.79 [4.38, 9.15] |
| Score immediately after a task | −2.79 [−4.18, −1.40] | −2.06 [−3.72, −0.44] |
| Backward transfer | +8.86 [6.49, 11.29] | +8.90 [6.06, 11.73] |

An apparent retention benefit can increase when the first score on each task is lower. By construction, final difference equals the immediate difference plus 7/8 of the backward-transfer difference. The E10 method does improve absolute final scores. The earlier cost matters for a deployed learner. OLMo order 2 has a lower mean over seen tasks through the stream than C10, 37.93 versus 39.01, despite winning at the end.

**Sensitivity.** The [OLMo task breakdown](../results/program/514/500/olmo7/tasks.csv) gives +19.3 points on Py150 and +10.7 on MeetingBank across orders. Excluding both leaves +1.62 on the other six tasks. [Zephyr](../results/program/514/500/zd/tasks.csv) retains +5.47, with large effects in C-STANCE and FOMC. Omitting any single task yields +2.91 to +5.78 for OLMo and +4.31 to +6.76 for Zephyr. Whitespace normalization on the exact or leading-character tasks gives +4.77 and +5.72 overall.

On paired outputs where neither arm hits the generation cap, the contribution to the overall effect is +2.58 of 4.96 points and +4.27 of 5.72. These pairs cover 74.9% and 78.4% of all comparisons. Keeping all diagnostic IDs in the denominator makes this a decomposition. The groups are defined by the outputs and cannot identify a causal effect of the cap. [OLMo](../results/program/514/500/olmo7/sensitivity.csv) · [Zephyr](../results/program/514/500/zd/sensitivity.csv).

**Implication.** Keep the fixed-capacity comparison in [513](513_pre.md) and the strict capacity and exposure controls in [503](503_pre.md). Use an online service endpoint alongside final performance for the interactive paper. These findings validate a replay signal in our implementation. They cannot identify the best place to put an agent skill.
