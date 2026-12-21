# The correct tool can stay at the same position

20 December 2026, 22:55 UTC · [Pre-analysis plan](768_pre.md) · [Token audit](../results/program/768/olmo7.json) · [7B effects](../results/program/770/olmo7/1_PS/effects.csv) · [1B effects](../results/program/770/olmo1/1_PS/effects.csv) · [Full-order replication](748_replication.md)

Reversing a tool list moves the correct name. To test the importance of this change, move four other names in a 37-token block instead. The same four are used throughout. They always remain together and their order is either alphabetical or reversed. The block appears first in P and last in S, with two fixed names separating it from the tasks of interest. In each comparison the assessed name, input length, token multiset and every token outside the block remain fixed. Every tool is present. The two layouts are separate studies with different absolute positions.

The four mobile names, two separators, an unpaired tool and the last group of newly installed tools are outside the primary contrast. They receive both displays and are present in the assessment. This leaves 689 questions for 30 earlier tools in 15 pairs. As in the original crossover, every request appears in both displays on first introduction and subsequent replay assignments reverse in a complementary fit. Assignment is used only after both predictions have been made.

| Model | Other names move | Matched (%) | Conflicting (%) | Balanced (%) | Exact gap in points | Correct tool gap |
|---|---|---:|---:|---:|---:|---:|
| 7B | First | 53.43 | 50.79 | 52.73 | **2.64 [1.16, 4.31]** | 4.12 [2.18, 6.27] |
| 7B | Last | 50.46 | 50.02 | 50.51 | 0.44 [0.00, 0.88] | 1.06 [0.46, 1.71] |
| 1B | First | 50.42 | 47.22 | 49.54 | 3.19 [1.32, 5.28] | 4.72 [2.01, 7.62] |
| 1B | Last | 47.55 | 46.71 | 46.90 | 0.83 [0.05, 1.60] | 2.25 [0.86, 4.03] |

The primary 7B comparison is positive for 11 of 15 pairs. The three assignment means are 4.03, 1.88 and 2.01 points. The difference between the two locations is +2.20 points [0.67, 3.94] at 7B and +2.36 [0.35, 4.56] at 1B. These intervals use 10,000 paired resamples within introduction cohorts. The last-block lower endpoint at 7B is zero to machine precision.

The assignments share one seed (47745) and curriculum across both layouts. All 28 fits use 1,580,750 logical input tokens and 1,680,380 padded positions, verified against the [7B](../results/program/770/olmo7/1_PS/fees.csv) and [1B](../results/program/770/olmo1/1_PS/fees.csv) accounting. Among 143 new nonempty calls on 20 represented APIs, the exact gaps at 7B are 0.80 and 2.47 points with the block first and last. The analogous tool-only gaps are 5.51 and 3.63 points. The difference between layouts is less secure on this smaller population.

**The position of the correct name need not move for an interaction to occur.** Other arguments remain possible. The first block can provide an easy-to-read signal and its influence on subsequent representations differs by location. Changing the size of the perturbation, the seed and the analyzed tools precludes attributing a fraction of the full reversal effect to location. At 7B the matched score exceeds the feasible balanced control by only 0.69 points [−0.02, 1.41] in P and −0.05 [−0.56, 0.72] in S. This study identifies a modest dependence on an irrelevant ordering cue. It does not justify routing with a true tool label.
