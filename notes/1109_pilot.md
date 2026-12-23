# Where an approved example occurs can matter more than which it is

[Design](1109_pre.md) · [training](../src/placement1109.py) · [audit](../src/report1109.py) · [results](../results/program/1109/three.json) CPU 7895013. All development. Four edits rotate through four training positions. The other 245 requests stay in their original batches. At each rotation we train an agreement control and four separate changes to the prior contexts for two of the 498 correct responses. Each contrast compares identical requests, stepwise order of responses, client counts and training tokens. All six original control and exception cells reproduce the [earlier results](1107_pilot.md) byte for byte for trained parameters and responses.

## A Latin square on the first three learners

Each cell averages over the four requests placed at a given step. Each question occurs there once. Positive means less copying on conflicts or more simultaneous success on all eight. All values in percentage points relative to the agreement control with the same order.

| Model and outcome | Step 4 | Step 18 | Step 35 | Step 60 | 18 minus 60 |
|---|---:|---:|---:|---:|---:|
| Granite 8B, less copying | 40.25 | 42.41 | 31.28 | 9.31 | 33.09 |
| Phi-4 | −14.41 | −12.34 | −3.19 | −0.28 | −12.06 |
| OLMo 2 13B | 63.34 | 63.03 | 57.28 | 13.16 | 49.88 |
| Mean | 29.73 | 31.03 | 28.46 | 7.40 | **23.64** |
| Granite 8B, all eight | 36.13 | 43.50 | 31.25 | 4.63 | 38.88 |
| Phi-4 | −32.50 | −23.13 | −8.75 | −0.63 | −22.50 |
| OLMo 2 13B | 24.38 | 31.00 | 26.75 | 1.00 | 30.00 |
| Mean | 9.33 | 17.13 | 16.42 | 1.67 | **15.46** |

The primary timing contrast clears ten with two positive learners. On individual conflict images the contrast is +17.45 points. Validity changes by −2.54 points, accuracy on agreeing prompts by −0.02. The positive mean masks a striking reversal on Phi-4. One early introduction of both directions of the translation can **hurt** a learner that already has few copying errors. For example at step 4 of R3, Phi-4 loses 50.50 points on all eight. Even Granite loses 17.50 in one of its sixteen contrasts. Timing changes the magnitude of both good and bad effects.

Divide squared dispersion of the 16 outcomes within each model into item, step, rotation and unassigned remainder in the balanced design, then average the shares. These equal 13.89%, 40.08%, 35.68% and 10.35% for copying, 14.31%, 53.48%, 7.48% and 24.73% for all eight. Rotation moves other examples. Granite's four agreement controls themselves range from 19.88% to 66.00% copying. These are fixed contrasts, with no independence assumption, and limited to four nonrandomly chosen requests. The step entails the learning rate, its companions, earlier training and remaining horizon. A [further test](1126_pre.md) moves the optimizer restart relative to the same item on three of these schedules. That specification predates the first opening of this table.
