# Five choices suffice for sharply different learning histories

[Grid plan](1101_grid_pre.md) · [prediction plan](1103_pre.md) · [locked scores](../results/program/1103/locked.json), CPU 7891007 · [all 64 fits](../results/program/1101/grid.json), CPU 7893020 · [finite population analysis](../results/program/1103/choices.json), CPU 7893107 · [source](../src/choices1101.py). Initial Slurm submission acknowledgment for 7893107 timed out. Accounting showed the job had been accepted and we used that one execution. Development. Both students were chosen for their earlier responses to the two endpoints.

## All possible histories

The OLMo 2 7B collector had 516 successful map calls, including five identical-response ties. Deduplicate to 511 approvals while keeping either BB or BA as representative on each of those five. The current client is B in both. A different client previously submitted the same region. No AB is ever trained. The same right answers, physical batches and schedule are fixed. The previous client frequencies can change, unlike [1106](1106_pilot.md).

The primary score requires all eight images per geographic pair to be correct. Below are exact finite means over 32 choices. The count groups have 1, 5, 10, 10, 5 and 1 configurations.

| Learner | Uniform | Range | 0 BA | 1 | 2 | 3 | 4 | 5 | Fraction of variance from count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Granite 8B | 52.31 | 20.5–74.5 | 20.5 | 35.6 | 50.7 | 59.0 | 63.0 | 63.5 | 54.2% |
| Phi-4 | 54.72 | 37.5–73.0 | 72.5 | 65.3 | 58.2 | 51.1 | 44.3 | 37.5 | 22.6% |

The count of BA prompts explains only 33.1% and 11.3% of variance on the all-sixteen score. For the all-eight endpoint, projecting onto each binary decision separately explains 70.3% for Granite and 99.9% for Phi-4. The remaining variance on Granite is almost entirely interactions among two or three decisions. In all 80 possible one-decision changes, the median absolute shift is 6.5 points on Granite and 0.5 on Phi-4. The 10th–90th percentiles are 0.5–26.05 and 0–33.05. The largest shifts are +48.5 and −34.0 points. Changes of at least ten points in either direction occur 33 and 16 times.

## One of the five

The fourth step has a request to resize a 256 by 256 map of [80, 20, 82, 22] to 96 by 160, internal index 87. Replacing **one** prompt out of 511 with the alternative approval improves the all-eight score by an average **19.06 points** on Granite across the other sixteen configurations. It improves 15, losing just 0.5 in the remaining one. On Phi-4 the *same switch* decreases the score by **32.88 points**, with all sixteen losses between 31 and 34. None of the other four choices has an average impact larger than 2.32 points on Phi-4.

On the **untrained** AB direction that very change gains 17.59 points on Granite (all 16 increase) and loses 22.78 on Phi-4 (all 16 decrease). The BA direction gains 14.98 and loses 7.41 points, respectively. The item is singled out post hoc. Each effect is conditional on the same initialization and schedule. Position and content remain confounded.

## The primary forecast failed

Temporary optimizer branches at the five steps on Last reproduce the reference losses and clipped-gradient inputs to the recorded precision. The immediate practice change in conditional probability on the two conflicts gives **46.59%** concordance among equal-count histories, below 65% and 12.73 points behind recency. Across the 220 pairs it gets 95 correct, 110 incorrect and 15 ties. Fully permuting the five coefficients independently for the two models gives 9,088 of 14,400 assignments at least as good. Granite is at 80.91% concordance, Phi-4 at 12.27%. The forecast picks a configuration averaging 9.05 points above uniform on Granite and 16.73 below on Phi-4, averaged over the four nontrivial counts.

| Rule | Concordance | Mean gap to best at that count |
|---|---:|---:|
| Immediate two conflicts, primary | 46.59 | 19.75 |
| Recency | 59.32 | 10.06 |
| Learning rate | 40.68 | 23.13 |
| Count, all ties | 50.00 | 15.91 |
| Two conflicts after three more steps | 72.05 | 3.81 |
| BA only, after three more steps | 85.68 | 2.63 |

The last row is the best of **15** reported scores in this analysis. Its descriptive permutation tail is 6/14,400, unadjusted for selection. It gets 80.91% and 90.45% on the two learners, but still misses the best one-change Granite history by 21 points. It was selected retrospectively. [1116](1116_pre.md) tests it prospectively under a reversed order and in additional students. The [separate prediction task](1108_pre.md) uses two directions and three later steps, with the primary forecast and criteria set before this grid was opened.
