# When does sharing a tie help?

[Protocol](1219_pre.md) · [First versus Last](1219_pair.md) · [Complete first seed](../results/program/1219/first.json) · [Linked questions](../results/program/1226/1219_first.json)

All eight runs at seed 119301 now have independent CPU checks. These estimates are descriptive. Both extra training seeds remain necessary for the planned inference. The [earlier comparison](1219_pair.md) and the present analysis use the very same First and Last fits.

## Deployment with a fixed order

Evaluate the whole local benchmark with OLMo's proposal always first and again with Qwen's always first. For each student take the lower of these two accuracies **once per benchmark**. A point in the table is a percentage point. Gain compares Equal to the mean of the First and Last minima. Recompute the minima inside each of 10,000 paired draws of databases. Base is the original student seeing the same two proposals.

| Dataset and learner | Base | First | Last | Equal | Gain [95% interval] | Gain averaged over orders |
|---|---:|---:|---:|---:|---:|---:|
| Spider, OLMo | 62.67 | 69.05 | 67.89 | 72.53 | +4.06 [2.21, 5.68] | +0.63 [−0.24, 1.59] |
| Spider, Qwen | 76.21 | 74.37 | 74.56 | 76.98 | +2.51 [1.04, 3.89] | +1.35 [0.55, 2.17] |
| BIRD, OLMo | 25.68 | 29.73 | 32.01 | 36.70 | +5.83 [3.41, 8.14] | +0.54 [−0.35, 1.47] |
| BIRD, Qwen | 46.15 | 40.09 | 40.03 | 41.46 | +1.40 [0.08, 2.56] | −0.41 [−0.93, 0.13] |

Only one of the four average gains has an interval excluding zero. On BIRD, Qwen **loses** relative to its original performance. It averages 46.54% before training and 41.59% after equal treatment of ties. Even using the Qwen proposal alone gives 43.48% there and 75.82% on Spider. The numbers support testing how to make a trained policy more robust to display order. They provide no basis for recommending unconditional adaptation or replacing the stronger solver.

## Does it reduce dependence on position?

On the precomputed conflicts, Equal's accuracy with the passing proposal first minus accuracy with it last is −1.97, +1.64, +1.75 and +1.53 points in table order. For the original students these preferences are +23.61, −5.57, +29.54 and +0.44. On the full benchmarks the share switching pass status under an order swap falls by 7.93, 4.26, 8.64 and 3.62 points for Equal relative to the mean of First and Last. Differences in validity all stay within half a point.

## Transfer boundary

SQL training does not give a comparable robustness benefit on the arithmetic **conflicts**. In the order OLMo then Qwen, the changes in the weaker fixed display are +0.57 and −1.72 points on GSM8K and −8.33 and 0 on SVAMP. All four intervals include zero. The dearth of conflicting math proposals (87 and 42) limits resolution. These are conditional comparisons. For full arithmetic evaluation see [the separate math training protocol](1220_pre.md).

Analysis job 7946076 combines bx283, bx284, bx291, bx292, bx296, bx297, bx312 and bx313. [Public recomputation](../paper/selection/priority.py) uses the released per-item flags and no model responses.
