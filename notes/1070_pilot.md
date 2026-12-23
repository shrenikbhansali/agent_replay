# Changing fewer than four percent of credited responses

[Design](1070_pre.md) · [preparation correction](1070_check.md) · [verified three-model comparison](../results/program/1070/three.json). Development, 22 December 2026. CPU 7886251, with overlapping early checks 7886204 and 7886235.

A weak verifier admitted wrong answers in 19 of 872, 26 of 805 and 3 of 519 positively weighted training examples. Keep every training prompt, optimizer step, active count, mass and physical row fixed. Change just those credited targets, using another demonstrated successful answer under the same current client on the same edit for 46 out of 48. Supply a correct answer for the other two as a diagnostic. The CPU verifier reconstructs both the wrong and the corrected targets for each alternative. Total charged tokens change by −15, +1 and zero, respectively, on the response side. Total padded tokens are 243,555, 253,282 and 142,077 under either assignment.

| Model | False approvals | All eight with errors | Corrected | Change | All eight with C, change |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 19 | 58.5 | 96.0 | +37.5 | +48.0 |
| Granite 8B | 26 | 59.0 | 95.5 | +36.5 | +42.0 |
| OLMo 2 7B | 3 | 0 | 0 | 0 | 0 |
| Equal fit | | 39.17 | 63.83 | +24.67 | +30.00 |

The primary effect is **+24.67 [21.5, 28.0]** points on all eight paired images with the practiced profiles. All 16 gain 31.67 points. On conflicting calls, correct images improve 9.79 points, nonempty mistakes fall by 6.46 and the precise alternative map falls by 2.04. Intervals resample 200 fixed pairs of locations, conditional on the three training runs. None of these numbers quantifies an average effect of a random label error. The false approvals are concentrated on specific conflicts. Partial convergence to zero with OLMo 2 and the comparison with omitting or repeating existing answers both matter.

As a check on numerical sensitivity, the assignments crediting the wrong answer reproduce the logical weak-replay examples from [1067](1067_pilot.md) with extra zero-weight rows. All-eight pixel rates move +1.5, +3.5 and 0 points versus the original. Valid X increases 5.96 points on average despite virtually unchanged X success (−0.12). Consequently, use only the within-study contrasts with identical physical rows and report this drift.

## Does the learner need a corrected target?

[Omission check](../results/program/1070/omit.json), CPU 7886329. Withholding the wrong approvals increases all-eight accuracy from 58.75 to 92.50 for the first two models. Correcting them yields 95.75. The [complete three-model panel](../results/program/1070/balanced.json), CPU 7886479, includes the OLMo 2 7B floor. Bad gives 39.17, Omit 61.67, Repeat 61.17 and Gold 63.83. Relative to withholding the incorrect answers, crediting them costs **22.50 [19.50, 25.50] points** on all eight and 8.46 points on a single conflicting call. Repeating extra correct practice on those requests gives −0.50 [−1.50, 0.50] over Omit. Correcting the rejected prompts beats Repeat by 2.67 [1.17, 4.33]. The dominant change comes from crediting mistakes. The [corner check](1074_pilot.md) identifies the omissions on these practice logs without a location label. It misses a large number of mistakes elsewhere.


The [two observed-donor controls](../results/program/1070/observed.json) 7886618 replace 18 of the 19 OLMo 3 mistakes and 25 of Granite's 26 mistakes without supplying new responses. The other mistakes remain in the log. All-eight accuracy is 95.5% and 97.0%, a mean gain of +37.50 [32.75, 42.25] over training on all false approvals. Gold with the remaining two synthesized targets differs by −0.50 [−1.50, 0.50]. The large gap did not require a novel target string on those requests. Correctly identifying the bad labels remains a requirement.
