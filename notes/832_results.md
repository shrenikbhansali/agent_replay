# Rehearsing with examples and testing with a list

21 December 2026, 01:31 UTC · [Prior design](738_pre.md) · [Scoring](../src/experience744.py) · [Cross-display check](../src/paired832.py) · [Next study](833_pre.md)

**The effect of matching an agent's use of demonstrations to its rehearsal history depends on whether we also show it the list of tools.** These agents never saw the name inventory during training. Adding it at evaluation is a distribution change. The smallest interaction coincides with poor unaided performance for both kinds of rehearsal.

The six paired fits always introduce each example once with and once without two lexical nearest demonstrations. For 36 earlier APIs either give them examples during replay or withhold them from replay. Swap the assignments within pairs. There are 576 disjoint assessment requests with 16 per API. For each true API identify the training assignment only after model decisions. Average the three assignments. These figures do not constitute an operational routing rule. The following table scores the very same checkpoints with two deployment harnesses. Entries are exact method and typed-argument accuracy in percent.

| Model and deployment list | Rehearsed with, tested with examples | Rehearsed with, tested without | Rehearsed without, tested with | Rehearsed without, tested without | Match advantage |
|---|---:|---:|---:|---:|---:|
| 7B absent | 51.04 | 21.41 | 53.01 | 53.53 | 15.08 [9.29, 20.83] |
| 7B present | 49.88 | 28.59 | 49.54 | 28.99 | 0.38 [−1.07, 1.88] |
| 1B absent | 41.90 | 16.38 | 43.69 | 47.40 | 14.61 [9.32, 19.88] |
| 1B present | 34.32 | 11.86 | 33.74 | 12.44 | 0.58 [−3.15, 4.43] |

The match advantage averages the first and fourth cells and subtracts the mean of the other two. With no list the 7B effect comes largely from a 32.12 point deficit [21.41, 42.88] in direct answers for skills that had examples on replay. With a list this deficit is only 0.41 [−2.60, 3.41]. The 7B match advantage of 15.08 happens to round to the same value as the [separate alphabetical-order study](748_replication.md), where questions and interventions differ.

The [7B difference](../results/program/832/olmo7/effects.csv) across these two deployment lists is 14.70 points [9.35, 19.94]. The [1B difference](../results/program/832/olmo1/effects.csv) is 14.03 [9.90, 18.58]. At both sizes 17 of 18 pairs have a positive difference. Little of the 7B change comes from syntax, where the corresponding difference is −0.41 [−1.45, 0.52]. The three assignment estimates of the 7B difference are 21.96, 9.81 and 12.33. Earlier requests with unseen nonempty calls give a 7B match advantage of 8.77 without names versus 0.74 with names. There are just 113 such requests. Intervals across the full group use 10,000 draws of six pairs from each of three introduction cohorts with repeated requests and interventions kept together.

The cross-display analysis was motivated by the results. The [independent reconstruction](../logs/ed-names832-7857818.log) recovers the earlier 7B and 1B levels and intervals for both conditions from individual cases. An unfamiliar display can suppress a difference, even if it cannot improve performance. This does not show whether the agent would learn about the two cues independently if it experienced both. We next ensure each training record receives both versions of each cue within every step.

