# Supervisory source, willingness to switch and the source of edits

[Plans](400_controls_pre.md) · [Fixed edits](401_hand_pre.md) · [Matched changes](../src/switch400.py) · [Two libraries](../src/control401.py) · [Independent verification](../src/grade401.py) · [1B](../results/skills/spider/learn348/tree395/fixed401_1/replica.csv) · [7B](../results/skills/spider/learn348/tree395/fixed401_7/replica.csv)

December 17. All cells below average over the two repeated development seeds 3732 and 3733, with the 3731 pilot excluded. Effects are **changes in the count of correct submitted answers among 1,244 questions** over the same three-call system using D M G. A count of 12.44 corresponds to one percentage point. These comparisons use the same proposals when changing the score in the first table. In the second table, the source of proposals and how they are ordered can also change. This distinction matters.

### A matched number of changes

The real-only score often favors a new alternative, so it could perform badly simply because it makes more changes. Fix a batch switch count and use each score to select the requests with the largest margin between its preferred new answer and the best old one. All methods have access to the same set of valid new outcomes. See the [1B](../results/skills/spider/learn348/tree395/matched400/scores_1/average2.csv) and [7B](../results/skills/spider/learn348/tree395/matched400/scores_7/average2.csv) results. All columns except the last two train on a single source.

| Model | Changes | Real | Synthetic | Probe | Real + synthetic | All three |
|---|---:|---:|---:|---:|---:|---:|
| 7B D | 20 | −1.5 | −5.5 | 0 | 5 | 5 |
| 7B D | 40 | −6 | −16 | −3 | 2.5 | 2.5 |
| 7B M | 20 | 0.5 | 7.5 | 10 | 10 | 10.5 |
| 7B M | 40 | −6.5 | 1 | 6 | 15 | 15 |
| 1B D | 20 | −2 | −2.5 | 3 | 4.5 | 5.5 |
| 1B D | 40 | −3.5 | −14 | −2 | 4.5 | 7.5 |
| 1B M | 20 | −4 | −1.5 | 1.5 | 7.5 | 8 |
| 1B M | 40 | −7.5 | −10.5 | 3.5 | 10 | 9 |

Even at a common number of changes, the combined prefix fit is better than either component in all eight point estimates. This is an empirical interaction between two kinds of supervisory example for a fixed set of edits. We have no general identification of what each example teaches, and we do not infer a universal positive interaction from eight correlated cells. The probe score can do well with less historical context.

### Cross the libraries and scores

The [fixed grammar](../src/hand401.py) was written with knowledge of the common learned operators. It yields 5,251 training errors via 7,775 additional local executions. The P score uses actual errors and the induced library's synthetic errors. H uses actual errors and the fixed library's synthetic errors. Each column uses the indicated score to decide on a new answer given its observed execution. For the first two columns, rank the induced proposals with the historical question similarity and database count. For the other four, rank before execution with the same score used for the decision, imputing the execution metadata from the parent. These are individual decisions with the log(5) margin in [399](399_results.md).

| Model | Limit | History P | History H | Induced P | Fixed P | Induced H | Fixed H |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7B D | 1 | 4.5 | 2 | −7 | −49.5 | 0.5 | 0 |
| 7B D | 4 | 4.5 | −0.5 | −7.5 | −51.5 | −2.5 | 0 |
| 7B M | 1 | 11.5 | 10 | −2.5 | −48 | 1.5 | 2.5 |
| 7B M | 4 | 14.5 | 9.5 | −4.5 | −47 | −1.5 | 3.5 |
| 1B D | 1 | 6.5 | 6 | 0.5 | −39 | 2 | 2.5 |
| 1B D | 4 | 4.5 | 2 | 0.5 | −39.5 | 1 | 2.5 |
| 1B M | 1 | 8 | 5.5 | 4 | −34 | 5.5 | 6.5 |
| 1B M | 4 | 8.5 | 5.5 | 2.5 | −34 | 3.5 | 6.5 |

At 7B M the manual grammar with its own score offers 69 new possible successes compared with 59 for history P. It converts these into a net gain of 3.5 answers. History P gains 14.5. The difference is 0.88 points [0.15, 1.69] by paired resampling of databases. At 7B D the difference is 0.36 points [−0.22, 1.05], and at 1B it is only 0.16 points in both contexts. With one execution history P gains 0.92 points [0.29, 1.60] at 7B M. The difference from fixed H is less certain, 0.72 points [−0.08, 1.58]. All intervals are pointwise. The extreme penalty of using the induced library's score for manually written proposals is evidence of sensitivity to the proposal distribution. At 7B M, applying the P score before execution also loses 4.5 answers on the induced library, where history P gains 14.5. The benefit cannot be attributed to rule discovery without a control that also learns the history for fixed rules. [Next comparison](406_support_pre.md).

The first two grading jobs completed reconstruction and then stopped on duplicated score tokens in the names of the new policies during summary. We normalized the names in the grader and reran it against the same frozen decisions. A missing contrast key also stopped the first pooling script and was restored. All twelve cases independently reproduced the recorded proposals and choices.

