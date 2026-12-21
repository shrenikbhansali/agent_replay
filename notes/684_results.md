# Does the growing list itself influence skill choice?

20 December 2026 • [Earlier results](674_results.md) · [Intervention fixed before decoding](683_pre.md) · [Source and grammar](../src/show683.py) · [Analysis](../src/respond684.py)

**Yes.** Displaying an old list of available procedures changes the predicted action even though the model can always emit any of the same six calls. In particular, when the last two skills are both wrong for a request, hiding the newest one often promotes the penultimate one. The contrast is large under stored-prompt replay, close to zero under refreshed replay, and sometimes even larger with no replay.

## A comparison on identical inputs

After the sixth update we presented 15 views of each of 504 disjoint games in each order. Each pair shares weights, request, scene, names of objects and places, output grammar and decoding method. We measured the model's decision without executing an intervention where a hidden action is still legal. Identical messages were decoded once per model. A game always keeps its evaluation weight. The primary contrast uses 336 requests from the first four behaviors in each order, 1,008 decisions in all with 504 underlying games. Both skills five and six are **distractors**. Their identities depend on the order.

| Model | Training | Select skill 5 with full menu | With skill 6 hidden | Increment in points [95% interval] | Increment at equal list size |
|---|---|---:|---:|---:|---:|
| 7B | Original list replay VA | 10.4 | 35.5 | +25.1 [20.1, 30.8] | +26.4 [21.2, 32.3] |
| 7B | Current list replay VM | 1.3 | 1.3 | 0.0 [−0.3, 0.3] | −0.4 [−0.7, −0.1] |
| 7B | Current only VP | 0.7 | 53.0 | +52.3 [43.5, 61.9] | +47.7 [39.9, 56.1] |
| 1B | Original list replay VA | 4.2 | 50.8 | +46.6 [39.7, 54.3] | +44.0 [37.6, 51.2] |
| 1B | Current list replay VM | 2.0 | 1.9 | −0.1 [−0.5, 0.3] | −0.2 [−0.5, 0.1] |
| 1B | Current only VP | 0.3 | 11.9 | +11.6 [8.3, 15.6] | +10.1 [7.2, 13.5] |

The last column replaces the six-entry comparator with the average of three five-entry lists that omit a wrong earlier skill, keep the correct one, and still include skills five and six. This controls the number of entries. The exact number of text tokens can vary by name. The VA minus VM difference in the primary increment is +25.1 [20.1, 30.9] at 7B and +46.7 [39.9, 54.3] at 1B. The three VA increments at 7B are +39.3, +33.3 and +2.7 points. The effect is strongly order dependent. The interval resamples 55 rooms over the fixed three orders, using the same room draw across interventions on each query.

Redistribution involves more than swapping one incorrect answer for another. At 7B the frequency of choosing skill six declines by 70.63 points under VA, with gains of 32.24 points for the right skill and 22.42 points for the full call. Under VM, right-skill accuracy changes by +0.10 points, full-call accuracy by −0.69. The comparison is conditional on an intervention chosen to leave the actual answer on the list. It cannot be used directly as an inference policy.

## Changing the order of all six visible names

Unlike the hidden-name diagnostic, reversing the list is a valid way to display the full deployment state. This secondary comparison uses all 504 games in each order. The game itself was not played a second time in this test.

| Policy | 7B correct skill, sorted → reverse | 1B correct skill, sorted → reverse |
|---|---:|---:|
| VA | 32.7 → 62.3 | 29.0 → 49.7 |
| VM | 95.5 → 90.3 | 93.7 → 71.2 |
| VP | 24.4 → 61.8 | 22.2 → 41.3 |

The VM losses are −5.22 [−7.10, −3.56] points at 7B and −22.49 [−29.47, −16.73] at 1B. Refreshing current names alone provides no general guarantee of invariance to presentation. Reverse order unexpectedly helps VA, by 29.63 [23.72, 34.46] and 20.70 [15.45, 25.28] points respectively. The data allow shortcuts tied to visible names, presentation, the recently learned skill or several of these.

## What we can claim and how to challenge it

A new action list is an input to the learner. Its correlation with the current target arises naturally even without replay. The large response of VP rules out the strong claim that only storing old prompts creates it. Reconstructing old experiences with the current repertoire appears to train against this dependence. An experiment with [all names visible and harmless header or order changes during training](685_pre.md) tests the generality of this explanation. A [native API study](689_pre.md) tests several functions per step, human conversation and unconstrained generation. A list-free reader is essential when tool names can be memorized.

For reproducibility the six-entry controls were decoded again among different batches. Compared with the [original readout](674_results.md), across the three fitted policies and three orders 32 of 4,536 calls at 7B (14 skills) and 22 of 4,536 at 1B (4 skills) differ. These rates are small compared with the headline effects. These results use the new full-menu controls throughout. We have no evidence for the source of individual disagreements beyond the changed decoding batches.

[7B estimates](../results/program/684/7/effects.csv) · [7B views by target](../results/program/684/7/views.csv) · [7B full-menu agreement](../results/program/684/7/checks.csv) · [1B estimates](../results/program/684/1/effects.csv) · [1B views](../results/program/684/1/views.csv) · [1B full-menu agreement](../results/program/684/1/checks.csv)
