# Learning from a stream of single attempts

Development, 22 December 2026. [Design](1049_pre.md) · [collector and training](../src/stream1049b.py) · [paired analysis](../src/report1049.py) · [deployment comparisons](1053_pre.md).

A single greedy attempt per incoming historical request. A correct tool and the entire requested argument object must match. Every wave is issued before its update. The first wave is identical between training policies within each experiment. The next user history is recorded, never produced by a simulator for this study. The model's choices determine which examples it can use at its next update. Each archived demonstration block traded in rehearsal is attached to the same two retrieved example identities in the same order. The four early waves contain 186, 172, 185 and 190 actions. The final wave has 305 actions. The common X probe on 730 separate turns with new versions is never feedback.

## OLMo 3 7B

[Independent version assignments](../results/program/1049/o37one.json), CPU 7884101. [Abrupt change](../results/program/1049/o37break.json), CPU 7884136. Correct issued actions, per wave, before seeing the result of that action.

| Regime | Update | W1 | W2 | W3 | W4 | W5 | Total | Rehearsal tokens | Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | Replay | 81 | 91 | 105 | 119 | 175 | 571 | 651,532 | 145 |
| Independent | Block | 81 | 102 | 120 | 130 | 198 | 631 | 726,075 | 160 |
| Abrupt | Replay | 132 | 124 | 133 | 147 | 50 | 586 | 676,507 | 148 |
| Abrupt | Block | 132 | 123 | 131 | 125 | 204 | 715 | 823,774 | 180 |

* On independent assignments, the primary waves 2–5 gain is **60/852** or +7.04 points [4.40, 9.82], 57.51 → 64.55. On 437 conflicts it gains 16.25 points and on 415 matches it loses 2.65. Counting a fully correct call written entirely in either registry, the 7.04 becomes 2.11. X differences after the five updates are +9.59, +21.23, +16.99, +11.37 and +1.64. The mean of those checkpoints gains 12.16 [10.36, 14.01]. A last-checkpoint comparison would miss the effect on the learner's experience.
* With matching examples throughout the first four waves, Block loses 25 successes in 733 actions before the unexpected change. Of these, 22 are lost in W4. The W5 difference is **154/305** or +50.49 [44.01, 57.00], 16.39 → 66.89. This gives +129/1,038 across the entire stream, +12.43 [9.00, 16.04]. Issuing the target operation from the wrong registry falls by 48.20 points at W5. Counting complete calls written entirely in either registry, the W5 advantage becomes 11.15 and the advantage over the full stream is 0.87. This 1049 diagnostic cannot resolve a mixture of old and new field names. [1053](1053_pilot.md) repairs individual fields too and **reverses** the relative performance. Post-update X gains are +29.18, +36.99, +43.70, +37.81 and +23.84.
* The number of training prompts changed by the exchange is 12, 12, 14, 18, 16 under independent assignments and 34, 32, 28, 34, 0 under abrupt change. In the latter stream every W5 pairing is mismatched already. All the W5 gain is observed **before** those 305 results can enter learning. The increased number of correct actions also increases total training. Rehearsal tokens count input and response before padding, including the last update.

Intervals are paired over the dialogues within each population, conditional on fitted agents. The change is experimentally imposed. Wave 5 has different conversations from earlier waves and shares the same fixed launch schedule across policies. Comparisons within a wave have the same inputs. The cross-wave drop alone does not identify a causal effect of the change. [1053](1053_pre.md) presents the same upcoming turn under multiple versions at each checkpoint.


## Replication on Granite 8B

[Mixed versions](../results/program/1049/one.json), CPU 7884333. [Abrupt change](../results/program/1049/break.json), CPU 7884340. Granite approvals by wave, same setting as above.

| Regime | Update | W1 | W2 | W3 | W4 | W5 | Total | Rehearsal tokens | Steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | Replay | 93 | 133 | 161 | 162 | 246 | 795 | 1,117,948 | 202 |
| Independent | Block | 93 | 133 | 160 | 165 | 273 | 824 | 1,162,659 | 209 |
| Abrupt | Replay | 125 | 146 | 163 | 159 | 67 | 660 | 926,868 | 167 |
| Abrupt | Block | 125 | 147 | 164 | 171 | 269 | 876 | 1,242,846 | 221 |

Granite gains 29/852 in the mixed stream and 202/305 at the shock. Unlike OLMo 3, it also gains 14 calls across the preceding four waves. Its Block update changes 4, 18, 26, 22, 36 examples under the mixed schedule and 22, 40, 48, 42, 0 under the abrupt schedule.

| Primary paired comparison across the two fits | Replay | Block | Difference, points |
|---|---:|---:|---:|
| Mixed W2–5, pre-update | 69.95 | 75.18 | +5.22 [3.50, 7.02] |
| Mixed W2–5, conflicting examples only | 62.13 | 71.97 | +9.84 [7.27, 12.47] |
| Mixed W2–5, matching examples only | 78.19 | 78.55 | +0.36 [−1.81, 2.54] |
| Abrupt W5, pre-update | 19.18 | 77.54 | +58.36 [52.83, 63.82] |
| Abrupt W1–5, pre-update | 60.02 | 76.64 | +16.62 [13.34, 20.09] |

On mixed versions the X probe gain after each update is +6.03, +8.36, +6.03, +7.95 and +2.88. The five-checkpoint mean is +6.25 [5.01, 7.47], but the two fit means are +12.16 and only +0.33. Granite even has negative X differences at W2 and W3. Under abrupt change X gains +22.33, +48.63, +52.33, +46.64 and +20.89 after each respective update. After both systems map each field on that separate X probe the last gains are +1.78 (mixed) and +0.27 (abrupt). An ordinary replay learner with invalid-call retry scores 0.96 ahead of direct Block on the final mixed probe, but 3.90 behind it on the final abrupt probe. These probe differences cannot be read as actual extra successes on practice decisions. The 1053 result for OLMo at surprise illustrates how strong well-informed inference policies can be.


## OLMo 3 7B training without demonstrations

[Break](../results/program/1049/o37cost.json) 7884459 and [One](../results/program/1049/o37mixcost.json) 7884498. In Drop, demonstrations are stripped while training on approved answers. The next wave still receives the original deployment inputs. OLMo 3 7B gains 21.97 points over Replay at the abrupt change, 117 correct versus 50. Block gets 204, gaining a further 28.52 [22.68, 34.19] over Drop. Before the shock Drop loses only 3 answers to Replay. Under mixed versions Drop scores 51.64% across W2–5, trailing Replay by 5.87 and Block by 12.91 [9.52, 16.33]. Applying a filter **at inference** to Replay is a stronger alternative to Block, as [1053](1053_pilot.md) shows. The difference is important for a deployment claim.


## Dropping demonstrations in training, both agents

[CPU 7884709](../results/program/1049/mixcost.json) and [7884720](../results/program/1049/cost.json). With all deployments still showing demonstrations, Drop scores 59.62% on mixed W2–5 against 69.95 Replay and 75.18 Block. Both fits lose accuracy. The Block advantage over Drop is +15.55 [13.16, 17.96]. At surprise the ranking reverses between Drop and Replay. Drop scores 53.11% against 19.18 and 77.54. Block beats Drop by 24.43 [20.00, 28.83] with direct inference on W5 and by 6.31 [4.19, 8.40] over the whole trajectory. Granite Drop makes 93, 110, 119, 139 and 208 correct calls in successive mixed waves versus 125, 145, 166, 167 and 207 in the abrupt schedule. The comparison with filtering at inference is separate.
