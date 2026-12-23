# What survives one more round of self-training?

[Design](1118_pre.md) · [proposals](1117_pilot.md) · [runner](../src/cross1118.py) · [independent audit](../src/report1118.py). All development. Two alternatives in a previous history credit two otherwise identical correct answers to agreeing (A) or conflicting (O) earlier contexts. Each resulting agent collects another complete 512 trials. Continue each of the two weights with each of the two logs. Keep only what its collector solved, with approved calls written in a fixed canonical notation. All four settings share the same ordered 32 physical updates and learning-rate schedule. The number of approvals varies between collectors. The second update is allowed to change coverage.

## First three architectures

[7894009](../results/program/1118/three.json). Percent correct on all eight map calls for 200 evaluation pairs. Rows are equally weighted. In each two-letter combination the first letter denotes the **starting model**, the second the **source of verified experience**. Thus the two diagonal runs AA and OO each train on their own successes.

| Model | A before | O before | AA | AO | OA | OO | Log component | Weight component |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Granite 8B | 7.5 | 52 | 93.5 | 94 | 73 | 92.5 | +10 | −11 |
| Phi-4 | 73.5 | 71 | 100 | 100 | 100 | 100 | 0 | 0 |
| OLMo 2 13B | 0 | 37 | 62.5 | 73 | 24 | 72 | +29.25 | −19.75 |
| Mean | 27.00 | 53.33 | 85.33 | 89.00 | 65.67 | 88.17 | +13.08 | −10.25 |

The earlier **+26.33** point effect declines to **+2.83 [−0.17, 6.00]** when each student trains on its own successes. Exchanging their archives reveals two effects in opposite directions. Averaging over the two starts, O's new data increase success by **13.08 [10.08, 16.08]**. Averaging over the two logs, O's initial weights lower success after the update by **10.25 [8.33, 12.17]**. These are finite, additive contrasts. There is considerable interaction. With A weights the gain from O's data is 3.67, with O weights 22.50, a difference of 18.83 [15.00, 22.67]. These comparisons do not warrant a percentage mediated. On all sixteen the same components are +9.83 and −8.17.

No empty step was skipped in these three. Phi-4's two second-wave logs are identical and each has 498 credited trials. Both fits reach 100%, even though their starting parameters differ. For the other two architectures the previous history with the lower immediate score often benefits more from the update. The model and log are plainly interdependent. It would be premature to claim a persistent advantage from one early exchange, or general stability from a second wave. The primary criteria refer to seven.


## Seven learners and their next set of successes

[7894811](../results/program/1118/seven.json). All 28 settings for the two initial histories. Same evaluation, all eight maps. The weight contrast is computed across both second-wave archives and the archive contrast across both starts. Both use O minus A. Each learner uses its own two newly collected archives.

| Learner | A before | O before | AA | AO | OA | OO | Weight effect | Log effect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 0 | 32 | 66 | 93.5 | 79 | 96.5 | +8 | +22.5 |
| Granite 8B | 7.5 | 52 | 93.5 | 94 | 73 | 92.5 | −11 | +10 |
| OLMo 2 7B | 0 | 0 | 0 | 8 | 0 | 14.5 | +3.25 | +11.25 |
| OLMo 2 13B | 0 | 37 | 62.5 | 73 | 24 | 72 | −19.75 | +29.25 |
| Phi-4 | 73.5 | 71 | 100 | 100 | 100 | 100 | 0 | 0 |
| Mistral Small | 28.5 | 89.5 | 99.5 | 100 | 97.5 | 99 | −1.5 | +1 |
| OLMo 3.1 32B | 91 | 96.5 | 97 | 98 | 98.5 | 98.5 | +1 | +0.5 |
| Mean | 28.64 | 54.00 | 74.07 | 80.93 | 67.43 | 81.86 | −2.86 | +10.64 |

The **log effect +10.64 [8.93, 12.39]**, 6 positive and one exact tie, meets the primary criterion. It is +6.86 [5.07, 8.64] at A and +14.43 [12.29, 16.64] at O, implying an interaction of +7.57 [5.57, 9.57]. The complementary weight effect is −2.86 [−3.93, −1.79]. Hence **own-log success rises by +7.79 [5.86, 9.71]** over A, below the ten-point persistence criterion despite four positive signs. The change from the initial +25.36 [23.00, 27.79] gap is −17.57 [−20.86, −14.14]. On all sixteen the two components are +4.89 for logs and +3.54 for weights. Use paired location intervals only as conditional uncertainty.

The copying advantage almost disappears (0.64 points after the next training round) while whole-task accuracy still differs. O improves accuracy on individual conflicts by 8.36 and validity by 2.05. Exact approval counts can change as part of collecting a new log. The log effect includes differences in which trials succeed, how many succeed and their later weighting. No empty batch was skipped. The crossed comparison identifies an advantage transmitted via collected successes in this environment. It gives no reason to predict indefinite amplification or irreversible failure.
