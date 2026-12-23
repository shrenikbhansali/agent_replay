# A census of single exchanges

[Plan](1107_pre.md) · [execution](../src/census1107.py) · [audit](../src/report1107.py) · [first case](1106_pilot.md) · [forecast](1108_pre.md). Development study. Use a matched parent from [1066](1066_pre.md). Fit 63 training steps, then compare 1,600 rendered requests in 200 geographic pairs. Only credit for the two approved Mistral answers for the designated practice question can move. During the reset check the same incoming checkpoint is reloaded before every run, with a fresh optimizer, and every trainable byte checked.

## Reproduction of the original experiment

[Granite](../results/program/1107/grrepeat.json) 7891896, then [first five models](../results/program/1107/fiverepeat.json) 7891970. For each model and each condition, both repetitions are identical to the original independent job in **all trainable parameters, the loss trace and every generated token**. On OLMo 3 7B, Granite 8B, OLMo 2 7B, OLMo 2 13B and Phi-4, all ten experiments thus produced identical bytes on both repetitions. The agreement and changed logs still yield the very different answers in [1106](1106_pilot.md). This addresses repeatability under these specific cluster settings. A change to order, seed, device type or implementation can have a different effect. The study of other questions awaits the forecast lock.

[All seven](../results/program/1107/repeats.json), 7892447. Adding Mistral Small and OLMo 3.1 32B preserves exact reproducibility. All fourteen original fits were reproduced twice, including every trainable parameter and all generated tokens, on the first 1,600 evaluation prompts in scope for each.

## The first stratified sample

[Granite 8B](../results/program/1107/grsample.json), CPU 7892797. The forecast [lock](../results/program/1108/all.json) 7892541 existed before inspecting the new results. Each of the 24 designated exchanges on Granite reduces copying on conflict by at least 19.625 points. Relative to the agreement-only control they have a median reduction of 62.88 (10th–90th percentile 37.61 to 65.84), with a mean of 56.98. Correct images on conflicts rise 46.94 on average. Dispatchability falls 3.09. **All eight** rises from a control value of 7.50 by 2.50 to 68.00 points with a median gain of 44.00. Twenty-three of 24 add at least ten points. Each trial changes two credited prompts for a single question, keeping the 498 answer strings and original marginal counts fixed.

On these 24 trials, the conditional contrast three steps later ranks 205 of 276 pairs correctly for all eight. Five ties, 66 incorrect, concordance 75.18%. Its first choice (245) scores 75.50%, the sample maximum versus 48.73% for the average. Earlier step gives 55.07% concordance, extra loss 61.78% and its product with rate 66.49%. A different predeclared metric, mean correct log probability per token, gives 77.36%. These results mix changes of training position with the question itself. The main influence test is within a fixed position in the entire census. The 24 observations are a subset of that population and cannot count twice.

## Seven learners on the same 24 additional edits

[CPU 7898266](../results/program/1107/sample.json), [forecast lock 7892541](../results/program/1108/all.json), [forecast results](1108_pilot.md). The original example 107 is excluded. There are 168 separate fine-tunings, each switching just two prompts among 498. Six other questions per edit type were chosen by hash in six position bins. These include the 24 Granite trials above. Per-learner averages use the same 24 edit indices in each learner's fixed schedule. Other than all eight, columns concern trials with different clients. Copy reductions count positive for less copying. The remaining differences count positive for increases over the corresponding Agree control. Units are percentage points.

| Learner | Median copy reduction | Mean reduction | At least 10 | Correct | Dispatchable | Wrong nonempty | All eight |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 88.94 | 78.08 | 23 | 63.74 | −9.94 | −74.96 | 31.08 |
| Granite 8B | 62.88 | 56.98 | 24 | 46.94 | −6.17 | −54.18 | 41.23 |
| OLMo 2 7B | 75.69 | 62.27 | 23 | 16.06 | −16.09 | −38.70 | 0.00 |
| OLMo 2 13B | 74.81 | 67.48 | 24 | 47.90 | −16.36 | −64.47 | 28.15 |
| Phi-4 | −0.56 | −3.26 | 0 | −5.12 | −2.10 | 3.00 | −9.71 |
| Mistral Small | 20.88 | 13.94 | 20 | 12.30 | −0.78 | −13.30 | 45.50 |
| OLMo 3.1 32B | −0.13 | −3.20 | 0 | −3.55 | −0.14 | 3.34 | −5.96 |

**The prespecified breadth criterion passes on five of seven.** The mean reduction is 38.90 points, versus 36.86 on the original choice. All 24 reduce copying by at least 20.21 points on the seven-learner average. A reduction of at least ten occurs on 114 of the 168 fits. Six fits increase copying by at least ten. The strongest counterexample to using copying alone is OLMo 2 7B. A 62.27-point decrease yields only 16.06 points more correct images. No region pair passes all eight in any of its 24 fits. Errors include invalid calls, blank maps and other wrong results.

Average correct images on conflicts improve **25.47 points**, with student means ranging from −5.12 to +63.74. On agreement the change is −0.04. All eight goes from 28.64% to 47.26% (+18.61 points), with 82 increases and 14 decreases of ten points or more. All 24 student-averaged interventions improve individual conflict accuracy, and all 24 also decrease dispatchability on those prompts (mean −7.37). Two high-performing Agree learners, Phi-4 and OLMo 3.1 32B, initially copied on just 4.25% and 1.125% of conflicts. Their worst losses on all eight reach 65.50 and 79.00 points. Both learner and item matter. This is evidence about the 24 choices and their fixed schedules. The [order test](1127_pilot.md) changes the schedule, while the Granite census below will evaluate all choices in one learner.

## Complete Granite census

[CPU 7899225](../results/program/1107/granite.json) includes every eligible edit in this fixed history. The 228 additional interventions include the 24 sampled earlier. The previously examined question 107 ranks between 123 and 125 out of 229 on copying reduction and 101 to 104 on all-eight gain, including ties. It was near the middle of both distributions. The agreement control copied on 66.00% of conflicts, returned the right image on 27.38% and succeeded on all eight for 7.50% of region pairs.

The table gives percentage point changes from the control. Only the copying row uses control minus intervention. Positive for the other rows means more of that outcome after the exchange. M and X denote matching and conflicting clients. The last two columns count changes of at least ten in each direction.

| 228 other edits | Mean | Min | 10th | Median | 90th | Max | Up | Down |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Copy reduction X | 47.74 | −34.00 | 6.84 | 62.44 | 65.91 | 66.00 | 200 | 9 |
| Right X | 39.56 | −27.38 | 6.71 | 49.25 | 58.63 | 65.25 | 197 | 9 |
| Right M | 0.05 | −0.88 | −0.50 | 0.00 | 0.79 | 1.00 | 0 | 0 |
| All eight | 34.95 | −7.50 | 2.85 | 42.75 | 58.65 | 74.00 | 184 | 0 |
| Valid | −2.56 | −9.25 | −4.96 | −2.78 | −0.13 | 1.63 | 0 | 0 |
| Opposite X | −47.76 | −66.00 | −65.91 | −62.44 | −6.84 | 34.00 | 9 | 200 |
| Wrong nonempty X | −45.50 | −68.25 | −64.29 | −58.81 | −7.21 | 30.75 | 9 | 198 |

With 107 included the mean copy reduction is 47.80, median 62.38, 10th and 90th percentiles 6.85 and 65.90, with 201 of 229 at least ten points and nine at most −10. Mean all-eight gain is 34.99, median 43, central 80% from 2.90 to 58.60. The full distributions of all metrics are in the report under `including`. For the 228, 216 reduced copying, 215 improved conflict accuracy, and 210 improved all-eight success. An exchange can also turn almost every conflict into a copy. The primary criterion of at least half with a ten-point reduction is met.

| Edit type | Count excluding 107 | Mean copy reduction | Mean right X gain | Mean all eight gain |
|---|---:|---:|---:|---:|
| Background | 59 | 40.08 | 34.17 | 29.48 |
| Height | 57 | 58.25 | 48.64 | 45.03 |
| Both dimensions | 55 | 42.75 | 34.16 | 27.84 |
| Width | 57 | 49.97 | 41.28 | 37.38 |

These are finite distributions for Granite with this parent and schedule. The [within-step comparisons](1135_pilot.md) test how much the particular question matters with the amount of conflict fixed. The [prediction test](1108_pilot.md) uses scores fixed before observing these outcomes. Use the [placement rotations](1109_pilot.md) and [reshuffles](1127_pilot.md) for evidence about timing.
