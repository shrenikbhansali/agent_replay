# Which steps should a successful trajectory teach?

20 December 2026 • [Plan](601_pre.md) · [Single deletions](596_results.md) · [Replay](../src/subset601.py) · [Results](../results/program/601/trials.json) · [Receipt](../results/program/601/verified.json)

Job 7848978 enumerated all 1,212 subsets in 54 mixed wins on 43 distinct training games. There were 21,608 simulator commands and 911 winning edited or unchanged scripts. All 266 previous outcomes and command digests reproduced. Each intervention kept the rest of the **recorded** script in order and replayed it from the beginning. If success occurred early, later commands were never executed.

| Rule | Wins | Retained legal transformations | Commands played in selected scripts | Extra trials | Extra simulator commands | Scripts expressible as one installed call |
|---|---:|---:|---:|---:|---:|---:|
| Keep original | 54 | 158 | 931 | 0 | 0 | 0 |
| Remove all individually dispensable changes | 52 | 52 | 825 | 158 | 2,804 | 15 |
| Try in order, keeping each successful deletion | 54 | 54 | 827 | 158 | 2,618 | 15 |
| Try in reverse | 54 | 54 | 827 | 158 | 2,679 | 15 |
| Exhaustive, earliest retained indices | 54 | 54 | 814 | 1,158 | 20,677 | 18 |

Costs give the runs used to *decide* the edits, excluding the original trajectory, assuming no cache. An unverified simultaneous edit would require another replay to observe its own return. Each selected set contained 28 invalid moves across episodes. The two sequential methods reached a minimum number of transformations on every case. They disagreed on which to retain twice. Forward order skipped 86 retrieved changes, reverse order 84. In both cases the deletions cover 31 slots previously selected by the weight updater. These are exposures of the original learner, with no assertion about the effect of retraining.

## A difference that a count misses

Six histories admit more than one winning single transformation. Consider the 7B U apple episode. The agent cooled and heated the apple, delivered it, retrieved it again, cooled it and delivered it again. With just the first cool, the first delivery earns reward after seven commands. With just the later cool, the game takes twelve. The first history binds to an existing routine. The second includes another take and move. Both carry out a minimum of one change. This is why equal transformation counts can produce different lengths and training labels.

The gain in compactness costs more than the edit saves in these examples. The best sequential procedure spends 2,618 simulator commands to remove 104 from the stored scripts. If the scripts themselves were replayed unchanged at zero search cost, the saving would require more than 25 uses to recover that expense. Practice in weights has different units, and retrieval does not ensure exact script reuse. **Use exhaustive interventions as a diagnostic.** A scalable alternative must test whether an existing short procedure can explain an accepted interaction and then whether that explanation helps a different request.
