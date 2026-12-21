# When every procedure improves but the agent covers fewer tasks

[Design](366_prompt_pre.md) · [Panels](368_matrix_pre.md) · [Public selection](../src/matrix368.py) · [Private grading](../src/matrixgrade.py) · [Post hoc question and replication design](373_overlap_pre.md) · [Decomposition](../src/overlap.py)

The same OLMo 2 base model learns the same approved targets in the same order. Only the input during LoRA training changes. At deployment ask the same three procedures to write SQL and use the same fitting rule to select among them based on the earlier collector's answers. D is a direct prompt, M adds three relevant approved examples, X adds three random approved examples. The examples always come from other databases. DM trains on a seeded mix of D and M. U leaves the model unchanged. Every query remains in the denominator. These are **initial pilot results** on previously studied development data, optimizer seed 3631. All labels refer to bounded execution on a single database instance. Training with demonstrations costs more input tokens. The study targets the effect of changing this interface at a fixed number of approved tasks, target tokens, model updates and inference procedures.

## Initial crossover

Rows index training. D, M, X columns give the individual success percentages. Mean chooses one of those three uniformly at random in expectation. Any counts questions with at least one working draft. Vote counts agreement of ordered results. Set is the harness learned from 1,436 old feedback records on other questions. Pairwise uncertainty in the linked tables uses the same 10,000 database bootstrap draws as [364](364_results.md).

| Size and training | D | M | X | Mean | Any | Vote | Set |
| --- | ---:|---:|---:|---:|---:|---:|---:|
| [1B D](../results/skills/spider/learn348/refresh363/matrix368_1/groups.csv) | 31.43 | 27.89 | 27.97 | 29.10 | 42.44 | 36.74 | 37.62 |
| 1B M | 28.62 | 32.72 | 31.19 | 30.84 | 40.84 | 35.93 | 37.86 |
| 1B X | 29.90 | 33.04 | 33.60 | 32.18 | 41.24 | 37.22 | 38.10 |
| 1B DM | 31.11 | 33.04 | 31.43 | 31.86 | 39.71 | 35.61 | 37.22 |
| [7B D](../results/skills/spider/learn348/refresh363/matrix368_7/groups.csv) | 46.95 | 46.46 | 43.17 | 45.53 | 59.49 | 52.97 | 55.23 |
| 7B M | 47.27 | 47.19 | 46.95 | 47.13 | 55.55 | 51.37 | 52.41 |
| 7B X | 46.38 | 49.36 | 47.51 | 47.75 | 56.59 | 51.45 | 53.38 |
| 7B DM | 47.75 | 47.83 | 45.82 | 47.13 | 56.75 | 51.61 | 53.14 |

The original target was whether training on M changes the gain of M relative to D at deployment. It does by **+7.64 points [4.94, 10.20] at 1B** and +0.40 [−2.83, 3.54] at 7B. Replacing M with X throughout gives +7.15 [3.23, 11.10] and +4.90 [2.85, 7.42]. At 1B the absolute change from D.D to M.M is only +1.29 [−1.37, 4.02] and at 7B it is +0.24 [−1.59, 2.08]. This separates the cost of a mismatched interface from gains one might hope for from matching. The diagonal D.D, M.M, X.X combined with the set rule gives 38.02% and 52.73%, a change of +0.40 [−1.69, 2.30] and −2.49 [−4.89, 0.00] versus using the D-trained adapter for all three prompts. There is little reason to assign each prompt its own matched adapter on this evidence.

## The number of distinct questions solved

Write C for correct attempts, V for at least one correct attempt, and S for an actual correct submission. Then S = C − (C − V) − (V − S). The first subtracted term is correct attempts beyond the first success on each task. The other term counts tasks a better selector could have solved. This is a bookkeeping identity. The data establish which of these terms changes in these runs. Rates in percentage points or counts per hundred tasks.

| M minus D training | [1B](../results/skills/spider/learn348/refresh363/matrix368_1/overlap373/groups.csv) | [7B](../results/skills/spider/learn348/refresh363/matrix368_7/overlap373/groups.csv) |
|---|---:|---:|
| Mean | +1.74 [0.22, 3.54] | +1.61 [0.02, 3.17] |
| Any, two random procedures without replacement | −0.11 [−1.87, 1.75] | −2.25 [−4.12, −0.46] |
| Any, just D and M | +0.16 [−1.76, 2.14] | −2.33 [−4.73, −0.08] |
| Any of three | −1.61 [−3.98, 0.58] | −3.94 [−6.02, −1.92] |
| Any with nonempty result | −1.45 [−3.61, 0.52] | −3.62 [−5.80, −1.37] |
| Extra correct attempts | +5.23 [0.67, 10.63] | +4.82 [0.07, 9.50] |
| Change in duplicate successes | +6.83 [3.46, 11.14] | +8.76 [5.38, 12.18] |
| Change in selection misses | −1.85 [−3.47, −0.28] | −1.13 [−2.58, 0.18] |
| Set success | +0.24 [−2.08, 2.72] | −2.81 [−4.69, −0.85] |

The 7B numbers correspond to **60 more correct drafts, 109 more duplicate successes, 49 fewer distinct questions solved** among 1,244. The suite gained a correct draft on 55 requests and lost all correct drafts on 104. Three individually higher point estimates can correspond to substantially lower joint coverage. Two individual changes have intervals spanning zero. Of the 60 additional successes, 47 are on X. The risk of taking the average result literally is especially high because of the small difference on D and M. The reduction for D and M alone suggests that X is only part of the story. Fourteen fewer misses by the selector recovered part of the coverage loss, leaving 35 fewer correct submissions. In the same comparison the number of valid queries rises by 14.79 per hundred tasks while the number of distinct ordered results falls by 11.25. See the [full count transitions](../results/skills/spider/learn348/refresh363/matrix368_7/overlap373/transitions.csv).

Training on X instead of D also increases mean success at 7B by 2.22 points [0.47, 3.99], while reducing coverage by 2.89 [0.25, 5.30]. Comparing M to X gives −0.62 [−1.41, 0.10] in mean accuracy, −1.05 [−2.36, 0.15] in coverage and −0.96 [−2.53, 0.48] in selected success. A strong content-specific claim would be a mistake. Candidate mechanisms include increased invariance to prompt differences and a change in the usefulness of off-distribution prompts. At 1B average accuracy improves but both coverage and submitted accuracy have uncertain effects. The size difference itself needs a direct test. We selected the decomposition after seeing results.

The [audit counts](../results/skills/spider/learn348/refresh363/matrix368_7/audits.csv) use the same exact analysis as [367](367_results.md). In particular the primary 7B interaction on 1,436 previous tasks was already determined on 1,127 of them, including 850 that needed no historical evidence. The number of further checks required in the worst case fell from 916 to 413. It took 392 in simulation. These additional checks do not enter training.
