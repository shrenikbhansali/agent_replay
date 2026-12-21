# When should two versions make the calls together?

[Plan](438_marginal_pre.md) · [Fixed prompt contrast](390_results.md) · [Independent seed control](440_independent_pre.md)

**Our primary contrast on three different greedy prompts is small.** At 7B switching the version on the first call gains 0.52 points in submitted accuracy [−0.01, 1.15]. Coverage improves by 0.42 [0.03, 0.77]. Both estimates are marginal, from the same development data used to propose the analysis. At 1B and 13B this change on the same prompts is close to zero. Training and storing two adapters for that benefit seems difficult to justify.

**The larger effect occurs on repeated retrieval.** On MCE at 7B the average submission improves from 53.15% to 55.79% [difference 2.05, 3.37]. This is an exploratory comparison, measured against a coin that chooses either version with equal probability and uses it throughout the request. Compared to the stronger single version, the advantage is uncertain [−0.15, 2.20]. The gains against the shared coin shrink substantially from 7B to 13B.

### The intervention

For each request we have the outputs that would be produced by the adapter trained directly and the adapter trained with demonstrations. Both versions train on the same 2,271 approved programs, sharing their targets, optimizer order and the number of steps. Choose a version at random for the second and third calls. Use it or its counterpart for the first call. Average over both coin values. **On every request the distribution of every call, including its prompt, response, execution and token cost, stays exactly the same.** The total number of correct candidates in expectation cannot change. Thus a coverage gain can only come from avoiding duplicate successes. The selector is specific to the allocation of calls, so the change in submissions can also include its response. The experiment uses six available outputs. Either deployment uses three calls.

We independently fit and freeze 32 combinations per model and draw from 1,436 earlier decisions, with each old selection rule reproduced. One coin chooses all three calls from the same adapter (share). The other uses a separate adapter on the first call (split). D and M use one adapter on all requests, trained without or with demonstrations respectively. Accuracy columns are percentages. Changes in reach, plurality vote and submitted accuracy are points, split minus share. DMX uses direct, retrieved and arbitrary demonstration prompts. DMG substitutes a schema variant for the last call. DAB and MCE make a greedy call followed by two temperature samples, using the direct and retrieved input respectively.

| Model | Calls | D | M | Share | Split | Δ reach | Δ vote | Δ submitted |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1B | DMX | 38.67 | 37.14 | 37.90 | 38.17 | +0.05 | −0.04 | +0.27 |
| 1B | DMG | 40.57 | 39.04 | 39.80 | 39.80 | +0.33 | +0.16 | 0.00 |
| 1B | DAB | 37.86 | 34.75 | 36.31 | 36.90 | +0.86 | +0.43 | +0.59 |
| 1B | MCE | 33.63 | 37.94 | 35.79 | 37.63 | +2.41 | +1.58 | +1.85 |
| 7B | DMX | 55.25 | 53.38 | 54.31 | 54.84 | +0.42 | +0.01 | +0.52 |
| 7B | DMG | 54.80 | 55.12 | 54.96 | 54.89 | +0.43 | +0.09 | −0.07 |
| 7B | DAB | 52.55 | 52.41 | 52.48 | 53.24 | +0.99 | +0.44 | +0.76 |
| 7B | MCE | 51.47 | 54.82 | 53.15 | 55.79 | +3.71 | +2.18 | +2.64 |
| 13B | DMX | 64.07 | 61.92 | 63.00 | 62.98 | +0.16 | +0.11 | −0.01 |
| 13B | DMG | 64.58 | 63.08 | 63.83 | 64.21 | +0.23 | +0.01 | +0.39 |
| 13B | DAB | 62.67 | 61.98 | 62.33 | 62.81 | +0.71 | +0.47 | +0.48 |
| 13B | MCE | 61.41 | 62.75 | 62.08 | 62.94 | +1.54 | +0.63 | +0.86 |

In the three draws at 7B the MCE split relative to share gains 2.69, 2.93 and 2.29 points. At 1B the gains are 2.09, 1.49 and 1.97. At 13B they are 1.05, 0.84 and 0.68. Against always using M on MCE the pooled effect is −0.31 [−1.34, 0.65] at 1B, +0.96 [−0.15, 2.20] at 7B and +0.19 [−0.82, 1.28] at 13B. An agent that optimizes performance with unconstrained access to these variants has strong alternatives, especially DMG at 13B. The matched comparison establishes a grouping effect, and gives no evidence yet that D and M are better partners than two independent replicas trained the same way.

### Receipts

[Public fit](../src/share438.py) · [Independent verification and grading](../src/mix438.py). The tables include the other split slots and choosing the allocation uniformly among all six mixed assignments. Each training draw contributes equally on each of the 1,244 questions. The intervals resample 28 databases, conditioning on the archive and optimization draws. No fresh task population was used.

| Size | Fit and replay | Full table | Paired intervals | Joint sensitivity |
|---|---|---|---|---|
| 1B | 7811242, 7811260 | [Scores](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled1/scores.csv) | [All](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled1/all.csv) | [Eight effects](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled1/simultaneous.csv) |
| 7B | 7811236, 7811258 | [Scores](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled7/scores.csv) | [All](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled7/all.csv) | [Eight effects](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled7/simultaneous.csv) |
| 13B | 7811257, 7811264 | [Scores](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled13/scores.csv) | [All](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled13/all.csv) | [Eight effects](../results/skills/spider/learn348/refresh363/reps373/mix438/pooled13/simultaneous.csv) |
