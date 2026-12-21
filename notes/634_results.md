# The retrieval rule sent examples on 29 of 120 requests

20 December 2026 • [Rule](634_pre.md) · [Decision code](../src/dispatch634.py) · [Frozen gates](../results/program/634/choices.json) · [Readout](../src/value635.py) · [Origin of the diagnostic](624_results.md)

This is a development test of a simple policy. It was proposed after seeing aggregate outcomes on the same games. It uses no task label at prediction time. Ask for examples if the nearest stored human request uses a routine absent at initialization. On other requests retain the earlier routine list. Each routed query still pays for the lookup. The cost counts a single translated call and all resulting actions. The scorer checks the full rendered prompt digests against the earlier committed trials. It is possible to evaluate the branches offline because no feedback is supplied before the first choice.

## Primary setting

At eight paired demonstration releases, the nearest-example test routes 29 of 120 requests to the augmented prompt. The earlier branch uses the original four routines and no examples. The comparison called expanded below makes even the unassisted branch use all six procedures.

| Rule, constrained calls and initial location memory | Examples on | 1B early /80 | 1B later /40 | 7B early /80 | 7B later /40 |
|---|---:|---:|---:|---:|---:|
| Earlier list with no examples | 0 | 65 | 0 | 66 | 0 |
| Expanded with no examples | 0 | 57 | 6 | 66 | 5 |
| Expanded with closest three | 120 | 55 | 20 | 58 | 16 |
| Expanded with three procedures | 120 | 53 | 23 | 57 | 14 |
| First neighbor, retain earlier list | 29 | 64 | 16 | 65 | 11 |
| First neighbor, expanded list | 29 | 57 | 18 | 66 | 13 |
| Any of three, retain earlier list | 41 | 63 | 20 | 65 | 15 |
| Any of three, expanded list | 41 | 58 | 21 | 66 | 15 |

[7B totals](../results/program/635/olmo7/7849765/syntax/fixed/summary.csv) · [7B effects](../results/program/635/olmo7/7849765/syntax/fixed/effects.csv) · [1B totals](../results/program/635/olmo1/7849767/syntax/fixed/summary.csv) · [1B effects](../results/program/635/olmo1/7849767/syntax/fixed/effects.csv)

On 7B the announced rule wins 76, versus 74 for always showing the examples. The room-paired change is +1.67 percentage points [−5.6, 9.1]. At 1B the corresponding totals are 80 and 75 [−3.4, 11.3 points for the change]. Keeping the previous inventory helps 1B more. The 7B reader wins 79 if the expanded list is available to both branches. There is no clear superiority over the strongest simple approach. A smoothed word model and the more permissive gate are credible controls. The latter may spend more time on the augmented prompt. Raw exact-call success, game win, model tokens and environmental steps deserve separate attention.

We also evaluate a random policy at the same exposure rate. The overall fraction 29/120 is applied to each request independently in expectation. This computes the mean of random assignments with that count across the full sample. The expectation is 67.93 successes at 7B and 67.42 at 1B for the retained-list branches. The gate outperforms that expected value by 6.72 points [2.4, 11.9] and 10.49 points [4.7, 17.7], respectively. The intervals are conditional on this rate, the original model pair, the same acquisition histories and the same recurring rooms.

## Growth and free-form sensitivity

At 3, 4, 8, 16 and 32 releases, the 7B constrained retained-list rule wins 73, 74, 76, 81 and 84. Always augmenting wins 72, 73, 74, 79 and 82. At 1B the same pairs are 78/71, 78/71, 80/75, 85/75 and 85/75. On [unconstrained 7B](../results/program/635/olmo7/7849765/open/fixed/summary.csv) the retained-list rule wins 71, 72, 74, 79 and 83. On [unconstrained 1B](../results/program/635/olmo1/7849767/open/fixed/summary.csv) it wins 78, 78, 79, 85 and 85. All reuse the same panel.

The unassisted four-type direct learner already wins 90 at 7B and 76 at 1B with admissible command generation. A future method must show meaningful gains relative to a comparable direct agent, or reach a useful point in the measured tradeoff between cost and success. The results support keeping a cheap, request-sensitive rule in the baseline set. Neither a new policy nor a paper claim follows from this comparison.
