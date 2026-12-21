# Supervision of the procedure name and completed games

21 December 2026, 00:40 UTC · [Protocol](783_pre.md) · [Matched training](783_checks.md) · [Intervals](../results/program/787/olmo7/123/effects.csv) · [Scores](../results/program/787/olmo7/123/means.csv) · [Each curriculum](../results/program/787/olmo7/123/byorder.csv) · [1B](787_one.md) · [Timing control](802_pre.md)

**The primary 7B effect on newly installed procedures is +20.48 points [16.96, 24.29].** The intervention changes how much three demonstrations help the agent complete a game. It changes no prompt, correct action, training slot or total weight per example. The agent gives one high-level instruction. A shared executor interacts with ALFWorld for at most 50 commands. Both deployment modes retain the same procedure menu, navigation memory and executor. “Direct” removes only the in-context demonstrations.

At each of 15 transitions across three curricula, copy the pre-update adapter. Practice both unaided and assisted, reweighting only newly arriving examples. Shift loss toward the procedure token prefix when direct in M and when assisted in A. Shift the same weights on arbitrary positions for U and V. Each target token has the same total coefficient across its two presentations. The two passes occur at different optimizer steps. A new experiment will fix their relative timing.

| 7B update | Incoming direct | Incoming assisted | Earlier direct | Earlier assisted |
|---|---:|---:|---:|---:|
| Uniform B | 68.33 | 68.10 | 72.28 | 75.73 |
| M | 66.11 | 67.78 | 73.41 | 74.98 |
| A | 47.70 | 69.84 | 75.35 | 76.39 |
| U | 68.65 | 69.21 | 71.29 | 75.97 |
| V | 70.32 | 69.92 | 73.58 | 75.69 |
| Consistent help F | 54.29 | 71.75 | 59.23 | 76.60 |
| Reassigned help P | 66.83 | 70.71 | 71.07 | 76.30 |
| Always direct D | 70.87 | 69.13 | 77.07 | 75.99 |

These are percentages with the five release boundaries in each curriculum weighted equally. Across the three curricula, 504 distinct development games in 55 rooms yield 1,260 incoming and 3,780 earlier assessments. Intervals resample rooms jointly across repetitions for 10,000 draws, conditional on these three trajectories. Each branch starts at its corresponding shared checkpoint. Scores are not a comparison of eight separately evolving agents.

* Retrieval benefit (assisted minus direct) increases for A relative to M by 13.33, 31.90 and 16.19 points in the three orders. The V versus U rotation gives −0.95 [−2.56, 0.71] in aggregate. Subtracting this control yields +21.43 [18.14, 24.87]. The analogous increase for procedure identification is 30.24 [27.73, 33.06] before the subtraction.
* For earlier skills the A versus M effect is −0.53 [−2.09, 1.07]. The contrast between incoming and earlier is +21.01 [17.20, 25.21]. For 581 incoming assessments of novel procedure, object and destination triples the effect is +17.10. The novel subgroup is descriptive.
* For incoming games the direct score falls **18.41 points [15.11, 21.79]**, while the assisted score rises **2.06 [0.44, 3.88]**. Rounding accounts for the difference between the displayed sum and the main contrast. The loss in direct performance explains most of the interaction. Direct training at deployment without examples and F with examples both remain strong.
* On 1B the corresponding interaction is 26.83 [23.86, 29.87]. Across both models the strongest evidence is for the ability to change reliance. Neither treatment is a clear operational recommendation.

## Repeat control

All 7B branches within a transition used an H100 and the identical starting weights. The original VX chain used H200. Five updates per order give a median relative difference in the B update of 5.58%, with a range of 3.14–17.85% across the 15 comparisons. [Hardware checks](790_results.md) indicate that small differences in training arithmetic can produce visible parameter changes. Compare [order 1](../results/program/789/olmo7/1.json), [order 2](../results/program/789/olmo7/2.json) and [order 3](../results/program/789/olmo7/3.json).

Among 10,080 overlapping 7B choices (5,040 assessments × two views), 9,987 generated calls agree exactly with the original. There are 46 differences in game success split equally in both directions. There are 14, 15 and 17 discordant outcomes by curriculum. All calls that matched also gave matching success. Individual games can change with the run. These repeat counts do not estimate full training-seed uncertainty. All results use training-source development games shared with earlier studies.
