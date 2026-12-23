# Actual response tokens, different combinations of approved text

22 December 2026, development. [Count design](1029_pre.md) · [seven-model counts](../results/program/1029/seven.json) · [learning plan](1030_pre.md) · [two histories](../results/program/1030/twoslot.json), CPU 7882666. Selection simulates a single attempt by hiding three of four collected views before grading each request. These logs model mixed client versions. We did not observe natural product usage.

Each approved record keeps its menu, request, original emitted token IDs including EOS, weight, and place in the optimizer schedule. Block trades both complete demonstrations between two successful prompts showing **the exact same pair of archive records in the same order**, when both prompts originally match and use different languages. This makes both of the new presentations conflict with their menu. The multiset of demonstrations and aggregate token counts match in every step. Slot permits swaps of single examples across steps at the same rank, increasing coverage. Neither needs a mapping between historical calls to implement the exchange. Both require version metadata, approved logs and archive identities.

| Learner | Approved | Block changes | Slot changes | X Replay | X Block | X Slot | C change Block | D change Block |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 364 | 112 | 246 | 30.82 | 51.10 | 53.97 | −0.27 | −6.71 |
| Granite 8B | 397 | 74 | 165 | 35.48 | 55.75 | 52.88 | +15.21 | +3.29 |

Both improve by exactly 148/730 on X. On the first model 161 cases were corrected and 13 lost, on the second 152 were corrected and four lost. Only 43 wins overlap. Distinct GPU jobs 7882285/7882254 and 7882287/7882260, separate evaluation and target digests. Every model's ordered answer IDs are identical across the three training arms.

The Block contrast gains 20.27 points [18.06, 22.53] on X, 7.47 on C, 23.84 on E and 9.32 on F. Old D −1.71 on average hides marked heterogeneity. Slot versus Replay gains 20.27 [17.98, 22.55] on X, +7.95 C and −1.71 D. Block versus **Replay plus retry** gains 7.88 on X (−0.68 on OLMo alone), versus omitting examples +10.89, after adding retry to both +11.51, after translating both outputs +1.58. Supplying the exact dictionary remains a strong alternative. Relative to a different protocol, full four-attempt T, Block gains 9.79 on X but loses 3.36 on C. Full I is 1.10 ahead of Block on X. These cross-protocol comparisons also change how target strings are formatted, training order, exposure and number of model attempts. The strict comparison is Block versus Replay.

[1036](1036_pre.md) changes retrieval identities and version compatibility independently. [1037](1037_pre.md) reserves some unpaired successes for learning without aids. The original result is a comparison on two fitted agents and fixed dialogues. A surprisingly large change may be specific to recurrent retrieval and the distribution of accepted calls.

## Five fitted models

[Four histories](../results/program/1030/four.json) and [five](../results/program/1030/five.json), CPU 7882855 and 7883070. OLMo 2 7B, Phi-4 14B and OLMo 2 13B add 284, 450 and 316 approvals of which 102, 146 and 108 change. X gains +28.08, +15.62 and +26.99 respectively. The five-fit X means are 33.32 Replay, 55.56 Block, difference +22.25 [20.36, 24.17]. C +2.63 [1.45, 3.85], D −2.11 [−3.64, −0.56]. Getting X, C and D right on the same turn improves by 12.30 [10.32, 14.29]. Block gains 8.33 over the example filter and 4.58 [3.22, 5.95] over the invalid-call retry, with +8.41 [7.11, 9.73] if both can retry. Translation eliminates the advantage, −0.58 [−1.95, 0.84]. The four-attempt I and U comparators are 0.77 and 8.16 points ahead respectively. Retain the caveat that these are different protocols. These conditional dialogue intervals do not account for fitting randomness or development selection.

## Second histories

[OLMo 3 7B](../results/program/1030/o37second.json), CPU 7883250, [OLMo 3 7B and OLMo 2 7B](../results/program/1030/twoorders.json), CPU 7883283. Under the second acquisition and collection seed the X effect is +14.79 and +23.97. With both histories the four-fit effect is +21.78 [19.38, 24.25], simultaneous X/C/D +10.34 [7.89, 12.85], original D −4.11 [−5.79, −2.44]. The gain against Replay with a retry is +1.85 [0.26, 3.47]. With spelling repair on both it is −2.26 [−4.29, −0.27]. Same evaluation dialogues on all histories. The gains reproduce on the direct metric. They are not immune to changes in the comparator.

[Three agents × two histories](../results/program/1030/repeats.json), CPU 7883487. Adding the second Granite history brings the X effect to +22.51 [20.64, 24.43]. The new fit changes 32 of its 354 admitted prompts and gains 27.67 points. Across all six the mean C gain is +3.56 [2.38, 4.75], largely driven by Granite, D −1.89 [−3.12, −0.69]. Simultaneous X/C/D +14.11 [12.26, 15.97]. X after mapping both outputs −1.58 [−3.08, −0.07]. Direct Block versus Replay with an invalid-call retry gains 6.89 [5.42, 8.42] on average but loses 0.68 and 0.14 in the two OLMo 3 7B fits. Each fit is positive for direct Block versus direct Replay.

## First 24B test

[Six models](../results/program/1030/six.json), CPU 7883866. Mistral Small 24B has little headroom for better name selection under these conditions. On 531 approvals the intervention trades 134 prompts. X changes 82.74 → 83.56, C 85.21 → 85.34, D 72.47 → 64.79, and simultaneous X/C/D **67.26 → 59.18**. Only 0.27 points separate Replay X from its own post-translation accuracy. This is a counterexample to universal benefit and especially important for an operational recommendation. Across six initial fits the means are +18.68 [17.13, 20.29] on X, +2.21 C, −3.04 D, +8.90 simultaneous X/C/D and −0.07 after translation. [1051](1051_pre.md) tests whether the historical collector gives enough warning about such heterogeneity.

## Seven fitted models

[All seven](../results/program/1030/seven.json), CPU 7884056. OLMo 3 32B has 454 approvals and 130 changed prompts. X rises 66.44 → 72.74 (+6.30), C −1.10, D +4.79 and X/C/D together +7.81. Its direct X is 3.70 behind ordinary replay plus retry. After giving both policies a retry the difference is −1.51.

| Upcoming outcome | Replay | Block | Difference in points | Conditional 95% interval |
|---|---:|---:|---:|---:|
| Conflict X | 45.11 | 62.02 | +16.91 | 15.47 to 18.42 |
| Matching C | 68.61 | 70.35 | +1.74 | 0.77 to 2.74 |
| Original D | 57.36 | 55.44 | −1.92 | −3.18 to −0.62 |
| X, C and D all correct | 33.19 | 41.94 | +8.75 | 7.08 to 10.42 |
| X after name translation | 66.16 | 66.28 | +0.12 | −0.97 to 1.25 |
| X after invalid-call retry | 59.24 | 65.34 | +6.11 | 5.07 to 7.15 |
| Extra generations per 100 X for retry | 43.07 | 16.20 | −26.87 | −28.40 to −25.35 |

Each fit gets one vote. The same 320 dialogue clusters on 730 turns are resampled for all fits. Block directly beats Replay after a filter by +6.58 [5.33, 7.84] and after an invalid-call retry by +2.78 [1.72, 3.83]. The controls are informative because they require less information than a full translation map. The average hides very different tradeoffs, especially in the two largest learners. The effects concern source use under an interface change. Stable improvements in content knowledge do not follow from these results. See [1049](1049_pre.md) for the subsequent actual single-trial study.


## Four agents, two histories

[CPU 7884439](../results/program/1030/fourorders.json). The OLMo 2 13B second history adds a larger X effect, **13.56 → 53.01**. A [prospective study](1051_pre.md) predicted +28.16 points on this history, below the observed +39.45. Across four agents × two histories the direct means are 25.82 and 51.01, difference +25.19 [23.22, 27.21]. Gains against Replay with retry +6.66, when both retry +10.41, and after mapping −1.61. Simultaneous X/C/D +15.46, C +2.43 and D −1.44. This subset omits the two largest agents and Phi-4. It should not replace the full comparison.

## Seven agents twice

[CPU 7885449](../results/program/1030/paired.json). Across all fourteen histories, One Block beats One Replay on direct X in **14/14**, +17.32 points [16.07, 18.62] from 45.75 to 63.07. Increases in model order, first then second schedule, are OLMo 3 7B +20.27/+14.79, Granite +20.27/+27.67, OLMo 2 7B +28.08/+23.97, Phi-4 +15.62/+3.70, OLMo 2 13B +26.99/+39.45, Mistral Small +0.82/+5.07 and OLMo 3.1 32B +6.30/+9.45. Same 730 turns in 320 dialogues, fixed fits, equal weight, all reuse the same evaluation content. They cannot provide fourteen independent estimates of dataset generality.

The direct gain over Replay with invalid-call retry is +3.89 [3.12, 4.68], and versus filtering +8.18 [7.19, 9.17]. When both retry the gain is +6.64 [5.87, 7.44], with attempts beyond the first dropping from 42.58 to 15.48 per 100 X. When both have translation the gain becomes +0.10 [−0.80, 1.04]. C +1.41, D −0.48 and simultaneous correctness on X/C/D +10.65 [9.42, 11.91]. Measuring only first-try mismatch accuracy would overstate the practical advantage.

## All seven agents, three histories each

[CPU 7889154](../results/program/1030/all.json). The completed 21 fits on the same 730 turns give **+15.69 points [14.51, 16.89]** in X, 46.11 → 61.80, positive in every fit (+0.82 to +39.45). The third increases are +10.96, +13.29, +18.49, +7.67, +28.49, +1.37 and +6.71 in the preceding table order. Validity increases 57.95 → 83.42. Joint X/C/D increases 32.54 → 42.81, +10.27 [9.20, 11.37]. Changes on C and D individually are +0.26 [−0.32, 0.84] and +0.10 [−0.52, 0.72].

Replay with an invalid-call retry scores 59.60. Exchange on the first attempt beats that by **2.20 [1.51, 2.90]**. Letting both retry gives +5.16 [4.53, 5.80], 42.05 and 16.58 extra attempts per 100 conflicts respectively. Against filtering, the direct gain is 6.71 [5.76, 7.66]. With both outputs translated to their intended vocabulary, the difference changes to **−0.66 [−1.48, 0.18]**, 66.93 vs 66.28 from unrounded means. A substantial part of the effect concerns which schema the agent uses. All intervals hold the 21 fits fixed and resample 320 dialogues together for every intervention. [The eleven forecasted histories](1051_pilot.md) are included here.
