# A particular numerical order explains little of the change on maps

[Planned diagnostic](1149_pre.md) · [implementation](../src/local1149.py) · [report 7899722](../results/program/1149/analysis.json) · [original outcomes](1107_pilot.md). Synthetic enumeration 7899684 passed. This reuses previously fitted runs. The intervention effect is conditional on the original schedule and questions.

## Granite

Two fits each teach both conversions at the **same** step, but on different training requests. We contrast the fits on each of two corresponding groups of test inputs. Positive means it helps when the test case resembles the training request that demonstrated the conversions. For numeric comparisons each of the 200 test pairs includes two worlds with the same numbers in opposite orders. Each world is evaluated in both conflict directions. For the edit or template comparison, hold the test items fixed and compare the impact on the two relevant groups, averaged equally. The second column counts comparisons of fits. Intervals resample the test pairs, jointly across fits and within groups when needed.

| Matching characteristic | Pairs | Test pairs | Accuracy on conflicts and 95% interval | Opposite change | Copying change | Valid change | Accuracy on matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| Longitude below or above latitude | 149 | 200 | +0.38 [0.03, 0.72] | −0.15 | −0.16 | −0.04 | +0.01 |
| Same, opposite signs only | 12 | 45 | +2.87 [0.74, 5.05] | −1.44 | −1.44 | +2.59 | −0.23 |
| Same, both positive only | 19 | 141 | −0.24 [−0.77, 0.30] | +0.10 | +0.10 | −0.20 | +0.01 |
| Requested edit | 233 | 200 | +3.71 [3.17, 4.26] | −3.77 | −3.78 | −0.09 | 0.00 |
| Outer sentence template | 210 | 200 | +0.77 [0.22, 1.30] | −1.21 | −1.19 | −0.49 | 0.00 |

The orientation effect was small compared to a five-point target. The 149 comparisons involve 184 choices in 49 steps, with a similar +0.30 estimate giving each step equal weight. Ascending test worlds show −3.47 points while descending worlds show +4.23. These opposing changes are consistent with differences in the general benefit of a particular training example. The design does not independently change its coordinates. The requested-edit effect is more pronounced. The contrast varies from −2.57 for recoloring to +18.09 for height, again with both the change of example and the change of evaluation group affecting individual components.

## Twenty-four choices per learner

The overlapping stratified sample gives +0.61 [0.31, 0.90] for numeric orientation across seven learners. This comparison also varies the position. By learner the effects are +0.77, +2.01, −2.19, +2.33, +0.97, −0.18 and +0.52 points in report order. The mixed-sign subset gives +3.22 points [2.28, 4.16], based on only seven distinct training edits and 45 test pairs. Both-positive gives −0.09 [−0.51, 0.32]. Matching the requested edit gives +0.78 [0.44, 1.15] and the outer template gives +0.89 [0.52, 1.25]. These diagnostics do not rule out other forms of numerical or semantic dependence.
