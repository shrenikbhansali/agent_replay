# Which training targets should see demonstrations?

December 17. Results for [the diagnostic](378_assignment_pre.md) and [the intervention](379_pairing_pre.md). See [1B assignment](../results/skills/spider/learn348/refresh363/prob378/plan_1.json), [7B assignment](../results/skills/spider/learn348/refresh363/prob378/plan_7.json), [1B outcomes](../results/skills/spider/learn348/refresh363/prob378/panels379_1/groups.csv), [7B outcomes](../results/skills/spider/learn348/refresh363/prob378/panels379_7/groups.csv). Jobs 7807700–01, 7807707–08, 7807772–75, 7807803–06 and their checks in [the ledger](../QUEUE.md). Grading jobs 7807816 and 7807818 succeeded.

### Manipulation

2,271 approvals, 65,563 target tokens including EOS. The table shows the negative log likelihood per token. D uses the schema directly. M adds three relevant earlier approvals. X uses three other examples. Columns four through six condition on a model already trained on these same targets under D.

| Model | Original D | Original M | Original X | Learned D | Learned M | Learned X |
|---|---:|---:|---:|---:|---:|---:|
| 1B | .642 | .626 | .650 | .275 | .368 | .360 |
| 7B | .265 | .337 | .317 | .119 | .241 | .205 |

The approved targets have higher overall likelihood in the original 7B model without examples, and the reverse holds at 1B. The selected groups still show a large separation. 28 of 1,135 pairs crossed databases at each size. One unpaired approval remained direct. All models used the same targets, learning steps and order at a given size. Totals below measure a single presentation of the unique records, excluding optimization repeats. The assignment score is the increase in mean log probability per token from adding M to each approval in the original model, averaged over the records assigned M.

| Model | Assignment | Score | Fraction positive | Input tokens |
|---|---|---:|---:|---:|
| 1B | Help | .125 | .781 | 740,492 |
| 1B | Hinder | −.085 | .347 | 740,083 |
| 1B | Coin | .021 | .574 | 739,459 |
| 7B | Help | .039 | .596 | 739,458 |
| 7B | Hinder | −.179 | .182 | 741,016 |
| 7B | Coin | −.068 | .399 | 740,964 |

### The same three procedures after training

Each cell is a percentage on 1,244 development questions. Coverage means at least one program passes. Only one answer is selected. D, M, X and the earlier mixture DM are same-seed training controls. Shuffled breaks the associations in the training demonstrations of Coin. Evaluation contexts are unchanged.

| Training | 1B mean | 1B coverage | 1B selected | 7B mean | 7B coverage | 7B selected |
|---|---:|---:|---:|---:|---:|---:|
| Help | 31.70 | 41.08 | 38.10 | 46.62 | 57.88 | 52.97 |
| Hinder | 32.45 | 39.55 | 37.62 | 47.78 | 55.14 | 51.85 |
| Coin | 31.56 | 38.99 | 36.58 | 47.35 | 56.59 | 53.54 |
| Shuffled | 32.40 | 40.35 | 37.14 | 47.13 | 56.19 | 52.33 |
| D | 29.10 | 42.44 | 37.62 | 45.53 | 59.49 | 55.23 |
| M | 30.84 | 40.84 | 37.86 | 47.13 | 55.55 | 52.41 |
| X | 32.18 | 41.24 | 38.10 | 47.75 | 56.59 | 53.38 |
| DM | 31.86 | 39.71 | 37.22 | 47.13 | 56.75 | 53.14 |

At 7B Help has **43 fewer successes in 3,732 attempts** than Hinder and **77 fewer redundant successes**. Their difference gives **34 more solved questions**, of which 20 are lost to additional selection errors. Gains and losses change the winner on 112 submissions, 63 versus 49. Across 10,000 paired resamples of 28 databases, the mean difference is −1.15 points [−2.06, 0.00], coverage +2.73 [1.05, 4.89], chosen +1.13 [−0.23, 2.73]. Treat the upper bound within 10⁻¹⁶ of zero as zero. The corresponding 1B estimates are −0.75 [−1.83, 0.19], +1.53 [−0.31, 3.38], and +0.48 [−1.18, 2.24]. For DMG, DXG and DMXG respectively, the 7B coverage changes are +1.69, +0.64 and +2.65. Chosen differences are +1.85, 0.00 and +1.45. These checks are descriptive.

At 1B, breaking the associations raises coverage by 1.37 [0.61, 2.18]. At 7B, keeping them gives +0.40 [−0.59, 1.34] coverage and +1.21 [0.18, 2.20] selected. No consistent benefit from shuffling. Against the simpler D baseline at 7B, Help loses 2.25 points [−4.15, −0.48] on selected accuracy. Although the manipulation changes the overlap of skills, it is a poor candidate as the standalone algorithm. All results condition on one optimization seed and one repeatedly used development split. Do not promote individual contrasts from this table as confirmatory results.
