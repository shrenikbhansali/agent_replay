# Restarting training changes which example matters

[Plan](1122_pre.md) · [transfers](1119_pilot.md) · [implementation](../src/resume1122.py) · [verification](../src/report1122.py). All development. Agree (A) and One (O) differ in the contexts of two of the 498 approved outputs, at step 18. Checkpoint identities reproduce the original trials exactly. Each row below gives the effect of using the two contexts under one continuation rule, with stepwise learning rates, examples and token exposures identical through step 63.

## Initial three learners

[7894615](../results/program/1122/granite.json) on Granite and [7894715](../results/program/1122/three.json) across Granite, Phi-4 and OLMo 2 13B. All three are weighted equally. A positive reduction is favorable. All eight means the percentage of geographic pairs with every image correct.

| Continuation | A copies | O copies | Copy reduction | A all eight | O all eight | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Continue | 49.13 | 3.42 | 45.71 | 27.00 | 53.33 | 26.33 |
| Restart from weights | 52.67 | 47.63 | 5.04 | 25.17 | 25.33 | 0.17 |
| Remove step 18 from first moments | 48.21 | 35.83 | 12.38 | 27.17 | 28.50 | 1.33 |

The copy reduction shrinks by **40.67 [37.75, 43.50] points** on resuming training from the same weights without AdamW's saved state. Just removing the eighteenth update's contribution to the first moment, leaving all preceding information, second moments, step counts and the step-18 model untouched, shrinks the reduction by **33.33 [30.92, 35.67]**. This operation affects all four questions in the update. The first common gradient norm and loss under the different continuations match exactly for each fixed checkpoint.

Granite's +61.00 points become −3.63 on restart. OLMo 2 13B goes from +76.75 to +18.50. Phi-4 moves from −0.63 to +0.25. The apparent loss of sensitivity on restart frequently reflects an increased failure rate on the more informative history. For example the three-model mean on individual O conflict images falls from 79.54% to 45.88%. The analogous performance on agreeing images is above 99% throughout. There is little reason here to use a restart as a remedy. The seven-model criterion and a [timing check](1125_pre.md) are separate tests.

## All seven learners

[Seven learners](../results/program/1122/seven.json) CPU 7896917. Both planned criteria pass. Each comparison attenuates the change in copying on six of seven students. Phi-4's effect is near zero to begin with.

| Continuation | A copies | O copies | Copy reduction | A all eight | O all eight | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Continue | 50.07 | 13.21 | 36.86 | 28.64 | 54.00 | 25.36 |
| Restart from weights | 47.66 | 39.09 | 8.57 | 30.57 | 36.86 | 6.29 |
| Remove step 18 from first moments | 48.00 | 33.27 | 14.73 | 29.07 | 37.29 | 8.21 |

Restart cuts the copy reduction by **28.29 [27.05, 29.50]** and Omit by **22.13 [20.59, 23.61]**. On conflict trials the 29.57-point accuracy difference shrinks to 7.55 and 13.36. The gap in matched accuracy is always within 0.15 points, and the disadvantage of One in legal calls is 2.32, 0.50 and 0.66 points respectively. A change in general ability does not account for the striking difference in how much the same exception helps under different training continuations. Omit affects the whole batch and does not isolate one gradient component within the batch. [Restart timing](1125_pre.md) separately examines whether restarting near this step also matters.
