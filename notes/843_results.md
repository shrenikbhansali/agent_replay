# Which order of a tool list did the agent see with examples?

21 December 2026, 02:59 UTC · [Plan](841_pre.md) · [Token accounting](841_checks.md) · [7B responses](../results/program/843/olmo7/123/effects.csv) · [1B responses](../results/program/843/olmo1/123/effects.csv) · [Scoring](../src/list843.py)

**The interaction survives showing all tools on every presentation and preserving the multiset of tokens in each individual prompt.** The average advantage of evaluating a request in a combination used during its skill's replay is 3.98 points [1.92, 6.05] at 7B and 6.51 [3.91, 9.32] at 1B. At both sizes 14 of 18 skill pairs have positive average effects. We see less evidence for a practical improvement over fixed assignments when all tools are always visible.

## What changes in each display

A positive assignment rehearses with ascending order when the two examples appear and descending when they do not. The negative assignment reverses this pairing. Both assignments see every order and the same two examples the same number of times per request. Every optimizer step contains four of each display and the same slots for demonstrations. We hold fixed inventory, field order outside the list, token positions outside it, target, training checkpoint schedule, input and output token counts, padding and example choices. This also rules out a change in training exposure to one particular tool spelling as the explanation for the difference.

| Assignment | Descending | Ascending | Descending with examples | Ascending with examples |
|---|---:|---:|---:|---:|
| 7B positive | 50.46 | 41.55 | 51.04 | 49.83 |
| 7B negative | 43.69 | 51.10 | 50.69 | 49.88 |
| 1B positive | 45.25 | 31.02 | 46.47 | 44.73 |
| 1B negative | 32.70 | 45.60 | 46.59 | 45.95 |

Changing the assignment moves the relative advantage of ascending order by −16.32 points [−24.42, −8.28] without examples at 7B and −0.41 [−1.68, 0.75] with them. At 1B the corresponding differences are −27.14 and −1.10. This does not mean the agent necessarily combines both cues when answering. It could learn the order associated with the call on the no-example presentation alone. Access to examples can substitute for that association.

| Exact and component contrasts | 7B (points) | 1B (points) |
|---|---:|---:|
| Primary exact advantage | 3.98 [1.92, 6.05] | 6.51 [3.91, 9.32] |
| Matched and conflicting exact rates (%) | 50.52 and 46.54 | 45.54 and 39.03 |
| Three assignment pairs | 5.73, 2.00, 4.21 | 6.99, 5.08, 7.47 |
| Method name | 7.22 [3.37, 11.21] | 10.94 [6.67, 15.48] |
| Arguments | 2.42 [0.61, 4.44] | 5.28 [2.69, 8.15] |
| Grammatical structure | 0.03 [0.00, 0.07] | 0.42 [−0.09, 1.27] |
| Nonempty new calls | 4.12 | 4.86 |

The 576 requests for 36 earlier skills include 113 such new calls. We use 10,000 joint resamples of 18 pairs within release, sharing all histories and displays. The interval for the second 7B assignment alone includes zero. These assignments share a development set, initial model and order. The motivating [list presence result](835_results.md) influenced this follow-up.

## Implementable policies

The rows above use the true target after scoring to compare an identical set of earlier tools. Below, X uses the first orientation for each assignment and Y uses its complement, over all earlier paired tools regardless of which sign they got. B alternates. Values here require no task identity at deployment. A minimum is taken over the four population means in a single fit before averaging over fits. It gives a stress test for an unknown common display.

| Agent and history | Desc. | Asc. | Desc. plus | Asc. plus | Mean | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| 7B X | 47.80 | 46.47 | 50.64 | 49.83 | 48.68 | 46.47 |
| 7B Y | 46.35 | 46.18 | 51.10 | 49.88 | 48.38 | 45.25 |
| 7B B | 47.57 | 47.22 | 50.87 | 49.83 | 48.87 | 47.22 |
| 1B X | 39.58 | 38.60 | 46.64 | 45.54 | 42.59 | 38.25 |
| 1B Y | 38.37 | 38.02 | 46.41 | 45.14 | 41.98 | 37.79 |
| 1B B | 42.53 | 43.23 | 46.70 | 45.66 | 44.53 | 42.53 |

[7B means](../results/program/843/olmo7/123/means.csv) · [1B means](../results/program/843/olmo1/123/means.csv). On the full 800 at 7B, alternating scores 51.44% against a mean of 51.17% across the six persistent policies. At 1B those figures are 46.31% and 44.69%. There is little operational gain at the larger size even with a reproducible conditional effect. No evidence here identifies an optimal policy with arbitrary deployment mixtures.
