# A model can learn a false cue from how we replay the tool list

20 December 2026 • [Pre-fit plan](685_pre.md) · [Training and controls](../src/menu685.py) · [Paired analysis](../src/index686.py) · [Earlier incomplete lists](684_results.md) · [Follow-up on shortlists](696_pre.md)

**The registered test on the version number was null.** The second intervention, pairing the training request with a particular ordering of the same visible tools, changed exact invocation accuracy by 14.75 percentage points at 7B and 18.72 points at 1B. The model can exploit more than whether the true name is present. This does not establish the mechanism behind the entire earlier historical-list effect.

## Changing the pairing while keeping both sets fixed

The agent learns one induced routine at each of six arrivals. Each earlier request has an acquisition index between one and the current stage. O uses that index to present the **current full** menu. P assigns the same set of indices to the same batch by shuffling them. C always uses the current index. In D the index appears as a digit above an alphabetized list. In R it rotates the sorted names to the left by index minus one positions, with no printed index. These renderings expose all available names. Each intervention is artificial, designed to test susceptibility.

Within a model and order, O and P have identical training examples, response strings, update positions, initial weights and multisets of menus in every step. All 18 order-by-stage checks also matched training input, output and padding counts for both interventions. Of 4,224 displayed indices across three curricula, 2,105 in P retained their original assignment, including the first stage when every index is the same. At the end each model faces the same 504 games under all six index settings. The last stage's index serves as the normal deployment format. A separate implicit baseline N omits the list at training and serving. In all cases the grammar at the end can emit any of the six routines.

## Preregistered diagnostic and secondary test

For each request, average over the five display indices **different from the correct routine's arrival**. How often does the model call the wrong routine corresponding to the display index? A model that ignores the display and is always correct scores zero. A model that ignores it and always answers incorrectly scores 20%.

| Model | Presentation | O wrong match % | P wrong match % | O minus P, points [95% interval] | Three order differences |
|---|---|---:|---:|---:|---|
| 7B | Digit, primary | 0.99 | 0.99 | 0.00 [−0.06, +0.05] | −0.04, +0.08, −0.04 |
| 1B | Digit | 1.28 | 1.28 | 0.00 [−0.05, +0.05] | 0.00, −0.04, +0.04 |
| 7B | Rotation | 11.01 | 1.11 | +9.89 [7.79, 12.57] | +9.68, +14.44, +5.56 |
| 1B | Rotation | 11.24 | 1.63 | +9.62 [7.85, 11.80] | +11.63, +13.73, +3.49 |

Being wrong more often can raise this metric. As an additional check, average over **all six** indices, even when the answer is correct. A decision invariant to the list must match its index exactly 16.67% of the time. OR matches in 25.22% of 7B decisions and 25.32% at 1B. PR matches in 16.80% and 16.95%. The corresponding digit comparisons differ by under 0.11 points. This supports a dependence on the presentation once tool order predicts the answer. It does not identify a particular internal representation of time.

## The implications for transfer

Each value is the fraction of complete calls with the right routine, object and destination. The first column uses a routine's own 84 disjoint development requests at arrival. The latter two use all 504 requests after the last update. Rotation averages use all six views of each request. These are invocation scores. No environmental reward was evaluated here.

| Model | Training | On arrival % | Current display % | Mean over rotations % |
|---|---|---:|---:|---:|
| 7B | OR, by acquisition | 73.74 | 58.00 | 60.66 |
| 7B | PR, shuffled | 72.35 | 72.75 | 73.02 |
| 7B | CR, current | 72.09 | 72.49 | 67.04 |
| 7B | N, no list | 71.63 | 74.14 | — |
| 1B | OR, by acquisition | 70.57 | 51.79 | 60.42 |
| 1B | PR, shuffled | 68.45 | 70.50 | 69.91 |
| 1B | CR, current | 67.06 | 69.44 | 65.85 |
| 1B | N, no list | 65.87 | 68.85 | — |

The current-display OR minus PR difference is −14.75 [−20.39, −10.06] points at 7B. The three order differences are −14.09, −14.68 and −15.48. At 1B the difference is −18.72 [−25.44, −13.09]. The arrival reading alone favors OR at both scales.

PR also improves average accuracy across all rotations relative to refreshing to the current rotation CR, by +5.97 [4.42, 8.05] points at 7B and +4.06 [2.70, 5.75] at 1B. On the normal end display, PR minus CR shrinks to +0.26 [−0.58, 1.02] and +1.06 [0.06, 2.13]. These are secondary estimates. The rotated model sees more unique presentation orders than CR during training.

The list-free alternative remains competitive. At 7B and 1B it chooses the correct procedure 95.57% and 92.79% of the time. Introducing the alphabetized tool list at deployment only decreases complete-call accuracy from 74.14 to 67.26% and from 68.85 to 66.60%. In this small grammar a model can remember the routine names. With a changing tool contract that strategy may become infeasible. [The API comparison](689_pre.md) includes a free-generation list-free baseline.

All intervals resample 55 rooms jointly across arms and three fixed projected orders, using 10,000 draws. These are training-source development games, repeatedly studied across experiments. One model seed per cell gives no estimate of variation across initializations. Rotation was a planned secondary contrast. The primary negative result must remain prominent.

[7B rotations](../results/program/686/7R/effects.csv) · [7B digits](../results/program/686/7D/effects.csv) · [1B rotations](../results/program/686/1R/effects.csv) · [1B digits](../results/program/686/1D/effects.csv) · [Matching checks](../results/program/686/7R/matched.csv)

