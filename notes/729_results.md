# Rehearsal can determine which skills need the tool list

20 December 2026 · [Prospective design](727_pre.md) · [Matched schedules](../src/curr727.py) · [Fitting](../src/train728.py) · [Scores](../src/placement729.py) · [Direct comparison](../src/depend736.py) · [Manuscript](../paper/replay/replay.pdf)

## Three reversals with identical introductions

Every incoming request appears with the current catalogue once and without a catalogue once. The archive retains two training requests per tool. Within each arrival cohort, randomly pair tools and assign one member to rehearse with the list and the other without it. Then flip the assignment. Hold fixed each request, its position in its optimizer batch, target tokens, number of displays of each type, and initial model. Repeat with three assignments of the same 18 pairs, always preserving the original introductions.

Each fit takes 264 steps, with 2,400 incoming and 1,824 earlier presentations. Each sees 976,718 prompt tokens, with slight variation in padded length. The 7B intervention fits use 1,251,642 to 1,253,822 padded tokens. A 37th earlier tool has no partner and receives both views. No member of the fourth release has been rehearsed. Compare the same 576 withheld requests for the other 36 earlier tools, using both displays with each model. The analysis uses the correct tool only for grouping responses after generation.

![Crossed dependence by rehearsal assignment](../paper/replay/build/crossover.png)

| Exact call, percent | 7B | 1B |
|---|---:|---:|
| Rehearsed with the list, now visible | 55.15 | 50.00 |
| Rehearsed with the list, now absent | 16.49 | 9.72 |
| Rehearsed without the list, now visible | 34.37 | 27.60 |
| Rehearsed without the list, now absent | 53.70 | 49.65 |
| Mean matched | 54.43 | 49.83 |
| Mean conflicting | 25.43 | 18.66 |
| **Match advantage in points** | **28.99 [20.37, 37.07]** | **31.16 [24.48, 37.56]** |

The main contrast is half the difference of list effects between the two assignments, with the sign defined in [the plan](727_pre.md). Compute all differences before rounding. A persistent assignment changes how much the agent benefits from the menu. Per assignment the 7B effect is 31.08, 25.61 and 30.30 points. The corresponding 1B values are 33.68, 27.00 and 32.81. Over the three assignments 15 of 18 pairs favor the match at 7B, all 18 at 1B. Dropping one pair at a time leaves 27.18 to 30.79 and 29.32 to 32.57 points. The intervals resample pairs within arrival batch, with all fits and prompts of a pair in the same draw. They condition on a single initialization, one partition, one curriculum and our assignments. A switch changes the orientation of all pairs together, including those in other parts of the optimizer history.

[7B contrast estimates](../results/program/729/7/X1_Y1_X2_Y2_X3_Y3_B_R_I_F_Z_Q_E/contrasts.csv) · [1B](../results/program/729/1/X1_Y1_X2_Y2_X3_Y3_B_R_I_F_Z_Q_E/contrasts.csv) · [Pair details at 7B](../results/program/729/7/X1_Y1_X2_Y2_X3_Y3_B_R_I_F_Z_Q_E/pairs.csv).

## What changes, and how much is repetition?

At 7B the match helps method selection by 46.09 [36.02, 56.34] points, exact arguments by 17.62 [10.10, 25.09] and valid output structure by −0.20 [−0.55, 0.09]. At 1B the corresponding effects are 53.30, 23.87 and 2.17. An exact call requires the right method, a typed JSON object with the exact argument map and clean termination. Arguments are also scored independently. An empty object can earn argument credit even for the wrong operation.

Most of these separate requests reuse a complete call from the teaching data. The 463 requests with a previously seen call span 36 methods and the remaining 113 require new nonempty calls for 23 methods in 16 pairs. Weight the represented methods equally within each subset. For 7B the match helps exact calls by 30.60 points on familiar outputs and **19.25 points** on new ones (29.28% versus 10.03%). Corresponding effects are 32.36 and 19.40 at 1B. For new answers, the 7B method effect is +55.39 points and the independent argument effect is +15.39. This is descriptive evidence of transfer to new combinations within known tools. The boundary is important given [the source's repeated outputs](709_pre.md).

## Simple policies are strong

Compare two operational displays on **all 800 requests**, including the tools never replayed. Every row has the same demonstrations, examples per update, memory capacity and targets. The first four rows change the number of lists. The last three keep that count fixed. All take exactly one decoding pass per query in the designated display. The mean is for an equal mixture of deployments.

| Practice | 7B list | 7B no list | 7B mean | 1B list | 1B no list | 1B mean |
|---|---:|---:|---:|---:|---:|---:|
| Always display | 54.50 | 0.75 | 27.63 | 50.63 | 0.13 | 25.38 |
| Never display | 29.75 | 60.00 | 44.88 | 6.00 | 50.50 | 28.25 |
| Display on introduction only | 40.00 | 38.63 | 39.31 | 27.13 | 33.25 | 30.19 |
| Display during rehearsal only | 49.88 | 25.88 | 37.88 | 41.88 | 21.13 | 31.50 |
| One display per record, split within skill | 55.50 | 56.63 | 56.06 | 49.38 | 48.75 | 49.06 |
| Random assignment per replayed pair and pass | 55.88 | 56.88 | 56.38 | 49.25 | 52.25 | 50.75 |
| Each record gets both displays | 55.75 | 56.75 | 56.25 | 49.25 | 51.75 | 50.50 |

On the same 576 paired requests, the post hoc match beats an equal mixture of both displays for the last row by +1.82 [−0.35, 4.43] points at 7B and +3.65 [0.43, 6.97] at 1B. It also beats random assignment by +2.43 [0.69, 4.25] at 7B, but performing that match would require knowing the intended method in advance. At 7B the hidden specialist beats even the matched no-list rehearsal cell by 2.37 [0.75, 3.99] points. We also score the all-800 comparison using API resampling within releases. Both views versus fresh random assignment has an average difference of −0.13 [−1.44, 1.19] points at 7B. The no-list specialist receives 372,686 input tokens in training, versus 976,718 in the balanced conditions and 1,580,750 in always display. Average test input length is about 88 versus 499 tokens.

[7B complete table](../results/program/729/7/X1_Y1_X2_Y2_X3_Y3_B_R_I_F_Z_Q_E/deploy.csv) · [1B](../results/program/729/1/X1_Y1_X2_Y2_X3_Y3_B_R_I_F_Z_Q_E/deploy.csv) · [7B direct contrasts](../results/program/736/7/all/comparisons.csv) · [1B](../results/program/736/1/all/comparisons.csv).

**Decision.** This is positive evidence for the mechanism and weak evidence for a method. It is cheap and effective to internalize a small stationary repertoire. The next study should include requests for tools that have become available but are not in the weights yet. A useful controller must operate without the intended tool ID, account for memory and input costs, and beat stronger controls than an intentionally mismatched model.
