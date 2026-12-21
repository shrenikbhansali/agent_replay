# How much of an order effect can we reverse without retraining?

20 December 2026 • [Design](677_pre.md) · [Code](../src/recover677.py) · [Paired analysis](../src/exposure680.py) · [Direct and memory-free controls](../src/care692.py) · [Prior component study](565_results.md)

The main three-environment study uses a 7B adapter, executable rules and a rolling set of 96 previous approved games per domain. Earlier results showed much better success after interleaved training than after either of two blocked orders. On the household task, the 96 most recent eligible trajectories at the end of either blocked schedule all come from a single family. The [interleaved memory](../results/program/680/U/DR_DU_DF_OU/history.csv) contains all six families with a largest count of 17. The curriculum changes what is available to the harness as well as the supervision the weights receive.

## Intervention

Freeze every fitted adapter and rerun the **same 120 development goals in ALFWorld**. Start the memory comparison with the same warm archive. Replace the recency window with 96 records whose fixed random hashes are smallest among the original 96 and all eligible later arrivals. This can be implemented online by keeping at most 96 entries. It changes the order for breaking retrieval ties as well as the contents. The final archive is identical across all three curricula. At that point 15 warm records remain and the largest family has 20 entries. Another control retains the original archive unchanged. The trained rules can also be replaced by the shared starting rules, including their fallback to example retrieval. These are separate hypothetical deployments after training. We verified that the file containing the learned model weights stays identical at every matched swap.

| Policy | Mean interleaved | Mean blocked | Gap, points | Final interleaved | Final blocked | Mean blocked input tokens |
|---|---:|---:|---:|---:|---:|---:|
| Current rules, recent archive (DR) | 85.14 | 68.19 | 16.94 [12.37, 20.67] | 90.00 | 74.58 | 13,857 |
| Current rules, sampled archive (DU) | 85.00 | 75.28 | 9.72 [6.52, 12.66] | 90.83 | 87.50 | 11,861 |
| Current rules, initial archive (DF) | 84.72 | 76.46 | 8.26 [5.00, 11.01] | 88.33 | 86.67 | 11,354 |
| Initial rules, sampled archive (OU) | 85.42 | 83.33 | 2.08 [−0.72, 4.65] | 89.17 | 87.50 | 8,290 |
| Recompile rules without memory (CC) | — | 77.01 | — | 89.17 | 88.33 | 11,919 |
| Model acts directly (PP) | — | 82.43 | — | 85.83 | 88.75 | 14,175 |

[Decision counts](../results/program/680/U/DR_DU_DF_OU/cases.csv) · [Memory and procedure effects](../results/program/680/U/DR_DU_DF_OU/effects.csv) · [Additional controls](../results/program/692/main/means.csv) · [Control contrasts](../results/program/692/main/effects.csv) · [Verification](../results/program/692/main/checked.json)

Each mean weights all six checkpoints equally. Blocked reports the mean of forward and reverse blocked schedules. Only final-state controls are available for the direct and recompiled policies on the interleaved stream. Scores are game success in percent. The 95% intervals resample rooms jointly across decisions and schedules. The two analysis scripts use different random draws, so small differences between bootstrap endpoints are expected. The fitted weights follow ordinary uniform rehearsal U throughout.

## What is supported

* Switching the memory from recent to sampled helps by 7.08 points [4.66, 9.20] in the two blocked orders and by −0.14 [−1.58, 1.21] when interleaved. The difference of the two changes is +7.22 [4.46, 9.85]. At the final blocked checkpoint the effect is +12.92 [6.82, 18.99]. Freezing the original memory also improves the blocked average by 8.26 [5.18, 10.87]. The two alternatives are statistically hard to separate here.
* Replacing the current rules with the initial rules, at fixed sampled memory, contributes another +8.06 [4.09, 11.31] in the blocked schedules. The same change at the end alone is 0.00 [−4.82, 4.45]. Early deployments account for much of the procedure effect. Combining the two interventions yields +15.14 [9.53, 19.53] over DR on the blocked schedules. These are effects along one path through a component comparison. We cannot assign unique percentages of causation to the components.
* On the same blocked runs, OU minus direct acting is +0.90 [−1.96, 3.06] points and −5,885 [−7,024, −4,566] input tokens per game, with 7.17 fewer model calls on average. The simple frozen procedure is an important efficiency baseline. This is not evidence of superior task success against direct acting. At the end the direct-acting model gives an interleaved-minus-blocked difference of −2.92 [−9.50, 2.31] points. 
* [The joint replay variant G](../results/program/680/G/DR_DU/effects.csv) yields a comparable memory effect. DU minus DR gives +9.24 [5.72, 12.24] in blocked schedules, −0.42 [−1.82, 1.12] when interleaved, difference +9.65 [5.71, 13.02]. The final blocked effect is +13.33 [7.50, 18.86]. This checks a second practice policy on the same requests and curriculum.

The test is on the previously analyzed training-source panel with a warm model, one training draw and a fixed library construction system. Model updates can be useful even when disabling a bad library is also useful. Our earlier [endpoint decomposition](565_results.md) is consistent with this. There is no demonstrated advantage of a jointly optimized learner over well-chosen simple policies yet. The next discriminating comparison is the complete rules by memory interaction, matched in time. A prospective update policy has to decide what to deploy using evidence available before the next goal arrives.
