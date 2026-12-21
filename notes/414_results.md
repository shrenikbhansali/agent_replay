# A change of 6.22 points even when every call uses demonstrations

[Design](414_prompt_pre.md) · [Earlier two-draw replication](390_results.md) · [7B estimates](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_7/all.csv) · [1B estimates](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_1/all.csv)

At 7B, training with retrieved demonstrations hurt by **2.87** points when making three greedy calls with different retrieved examples. It helped by **3.35** points when sampling from one retrieved set. The change in the value of the training update is **−6.22** points [−8.41, −4.34]. Using randomly chosen examples produces a similar difference of **−5.95** [−7.84, −4.36]. The two effects within either comparison have opposite signs in all three paired draws. Replacing retrieval with random examples tended to hurt absolute accuracy.

Each agent learned from the same 2,271 approved programs. D training used the typed schema and question alone. M training also provided three retrieved solved examples during the weight update. In each comparison the three deployment calls share the resulting weights. The historical feedback for selecting a submitted answer came from the same probe. Deployment comparisons are paired on 1,244 development questions in 28 databases. The [full 7B table](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_7/scores.csv) and [1B table](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_1/scores.csv) include call success, redundancy, selectors, invalidity, and token costs. This analysis uses all three draws, including the discovery draw in 390. The earlier DMX versus MCE replication excluded that draw.

### Which retrieval calls change the value of training?

The first row of each size uses one direct, one retrieved and one random-example prompt. In the next three, every call reads three retrieved examples from other databases. For MJK use the first nine qualifying examples in order, in disjoint triples. MPQ uses three cyclic orderings of the first three examples. MCE makes a greedy call and two independent temperature 0.7 draws on the first three. XUV, XTW and XRS make the same interventions, using arbitrary examples. Reach means at least one correct program. Effects are M training minus D in percentage points.

| Size | Calls | D submitted % | M submitted % | Reach effect | Submitted effect and marginal interval |
|---|---|---:|---:|---:|---:|
| 7B | DMX | 55.25 | 53.38 | −3.19 | −1.88 [−3.90, 0.13] |
| 7B | MJK | 55.39 | 52.52 | −4.23 | −2.87 [−5.74, −0.28] |
| 7B | MPQ | 51.47 | 50.99 | −1.13 | −0.48 [−2.92, 2.01] |
| 7B | MCE | 51.47 | 54.82 | +4.21 | +3.35 [1.15, 5.52] |
| 7B | XUV | 53.56 | 51.18 | −3.89 | −2.38 [−4.70, 0.00] |
| 7B | XTW | 49.12 | 49.65 | −1.15 | +0.54 [−1.20, 2.36] |
| 7B | XRS | 48.74 | 52.30 | +4.45 | +3.56 [1.75, 5.49] |
| 1B | DMX | 38.67 | 37.14 | −2.36 | −1.53 [−3.22, 0.33] |
| 1B | MJK | 36.98 | 37.35 | −0.03 | +0.38 [−1.68, 2.80] |
| 1B | MPQ | 32.23 | 35.29 | +2.28 | +3.05 [1.06, 5.44] |
| 1B | MCE | 33.63 | 37.94 | +5.79 | +4.31 [2.19, 6.97] |
| 1B | XUV | 34.27 | 35.61 | +0.56 | +1.34 [−0.70, 3.91] |
| 1B | XTW | 30.89 | 34.11 | +2.92 | +3.22 [0.81, 6.27] |
| 1B | XRS | 31.70 | 37.11 | +5.98 | +5.41 [3.39, 7.87] |

The smaller model's update is more useful under repeated sampling too. But the effect with three disjoint sets of examples is uncertain and close to zero. The MJK versus MCE difference at 1B is −3.94 [−5.65, −2.23] and XUV versus XRS is −4.07 [−5.26, −2.86].

| Size | Draw | MJK | MPQ | MCE | XUV | XTW | XRS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7B | 3731 | −3.05 | −1.29 | +2.81 | −1.37 | +0.88 | +3.70 |
| 7B | 3732 | −2.89 | −0.48 | +3.05 | −3.05 | −0.08 | +2.49 |
| 7B | 3733 | −2.65 | +0.32 | +4.18 | −2.73 | +0.80 | +4.50 |
| 1B | 3731 | +0.72 | +3.94 | +5.55 | +2.89 | +4.66 | +4.74 |
| 1B | 3732 | −1.45 | +1.77 | +2.25 | +0.08 | +2.81 | +5.14 |
| 1B | 3733 | +1.85 | +3.46 | +5.14 | +1.05 | +2.17 | +6.35 |

### Prespecified decomposition

Mean paired changes in the effect of M training. Intervals below use shared sign multipliers across the six planned quantities per size after averaging by question. The point estimates sum down each column up to rounding.

| Size | Comparison | Change in reach effect | Change in submission effect |
|---|---|---:|---:|
| 7B | DMX minus MJK | +1.05 [−1.03, 3.12] | +0.99 [−1.51, 3.50] |
| 7B | MJK minus MPQ | −3.11 [−5.54, −0.67] | −2.38 [−4.38, −0.39] |
| 7B | MPQ minus MCE | −5.33 [−6.82, −3.84] | −3.83 [−5.66, −2.00] |
| 1B | DMX minus MJK | −2.33 [−4.86, 0.20] | −1.90 [−3.78, −0.02] |
| 1B | MJK minus MPQ | −2.30 [−4.29, −0.32] | −2.68 [−4.72, −0.63] |
| 1B | MPQ minus MCE | −3.51 [−5.08, −1.94] | −1.26 [−2.43, −0.09] |

This path suggests two things matter, the choice of examples for the later calls and how diversity arises when their identity stays the same. These effects are specific to this path. There is no assumption of independence across procedures. The MPQ to MCE step changes both decoding and example order. We should isolate these through a more controlled test.

At 7B, M training raises mean individual success by 0.92 points on MJK and 1.29 on MCE. On 100 requests it adds 6.99 redundant successes in MJK and removes 0.35 in MCE. The difference in reach effects is −8.44 [−10.07, −7.04]. The selection procedure mitigates this because the number of reachable answers it misses falls by 1.37 on MJK and rises by 0.86 on MCE. For arbitrary examples XUV versus XRS, reach changes by −8.33 [−10.21, −6.65]. The update's value in XRS minus MCE is +0.21 [−1.59, 2.21] after selection. This is insufficient to establish equivalence.

[7B joint intervals](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_7/simultaneous.csv) · [1B joint intervals](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_1/simultaneous.csv) · [7B draw-level estimates](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_7/perseed.csv) · [1B draw-level estimates](../results/skills/spider/learn348/refresh363/reps373/prompts414/repeats_1/perseed.csv). Marginal intervals resample databases. Both uncertainty calculations condition on the archive and these trained models. The X controls and pooled comparisons are exploratory, and investigating a mechanism on these familiar questions has substantial selection risk. New [weight grouping](438_marginal_pre.md) asks if changing which versions work together can help when every individual call has the same distribution.

Independent check, choice and grade runs 7809821, 7810028, 7810217 at 7B and 7810773, 7810774, 7810837 at 1B completed. [Pooled 7B](../logs/ed-p414sum7-7811103.log) · [Pooled 1B](../logs/ed-p414sum1-7811104.log).
