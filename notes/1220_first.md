# Sharing credit changes the weaker display very little in arithmetic

[Plan](1220_pre.md) · [First and Last](1220_pair.md) · [All arms and per-task flags](../results/program/1220/first.json) · [Order reversals](../results/program/1226/1220_first.json) · [Deployment decomposition](../results/program/1233/1220_first.json)

At paired seed 119301 we add the untrained student and Equal. The original eight effects in [the pair report](1220_pair.md) reproduce exactly, including every interval. The untrained student sees the same two proposed solutions as the trained students. Untrained does not mean unaided.

## Comparing two notions of robustness

The **weaker display** is the smaller of the two whole-set accuracies with one fixed solver ordering. **Both orders** counts the examples answered correctly regardless of which proposal goes first. The two can differ even if mean accuracy is nearly identical. The gain compares Equal with the mean of First and Last. Intervals resample problems in pairs at this seed. All gains are in points.

| Test | Student | Weaker display, First / Last / Equal | Weaker display gain [95% interval] | Mean gain [95% interval] | Both orders gain [95% interval] |
|---|---|---:|---:|---:|---:|
| GSM8K | OLMo | 91.58 / 91.13 / 91.21 | −0.15 [−0.80, 0.57] | −0.23 [−0.76, 0.30] | +1.33 [0.64, 2.05] |
| GSM8K | Qwen | 91.81 / 91.28 / 91.74 | +0.19 [−0.49, 0.83] | +0.04 [−0.55, 0.64] | +0.83 [0.08, 1.55] |
| SVAMP | OLMo | 95.10 / 94.00 / 94.50 | −0.05 [−0.80, 0.55] | −0.43 [−0.98, 0.10] | +0.40 [−0.30, 1.15] |
| SVAMP | Qwen | 94.50 / 95.10 / 94.70 | −0.10 [−0.95, 0.55] | −0.30 [−0.97, 0.00] | −0.05 [−0.85, 0.75] |

All four intervals for the weaker display include zero, a clear limit on extending [the SQL finding](1219_first.md). On GSM8K more answers are reliable in both orders. Neither comparison generalizes clearly to SVAMP. The untrained Qwen student averages 92.87% on GSM8K and 95.50% on SVAMP, ahead of all three trained versions. Using Qwen's draft if parseable and the other draft otherwise achieves 91.81% and 95.10%.

Strict grading requires a marked final answer line. Equal's both-order gains for that grade are 17.40, 17.82, 19.65 and 22.55 points in table order. These reflect far fewer changes of format under swapping. All four strict means change by less than three points in magnitude. The corresponding untrained Qwen mean strict accuracies of 87.87% and 92.05% fall to 66.68% and 60.40% with Equal. This is a consequence of the specific response protocol. It would be misleading to present it as a large general gain in reasoning.

## Copying and transfer

The share of solutions matching either proposal exactly jumps from 1.48–28.65% before training to 97.23–99.40% across the three assignments. Equal generates no new parsed number on the two complete arithmetic sets for either student. Even the large changes in accuracy on sole-winner conflicts can follow from changes in which solution is copied. The treatment contrast between First and Last identifies the effect of assigning demonstrations on ties. The comparison with Base also changes whether the model is trained at all.

With Equal, D, the success advantage when the better proposal appears first, is −2.30 points for each student on 87 GSM8K conflicts. On the 42 SVAMP conflicts it is +16.67 and −11.90 points. On transfer to Spider and BIRD conflicts the Equal math fits show D of +43.28 and +59.08 for OLMo, −28.20 and −21.01 for Qwen. Simple equal weighting in one task does not reliably neutralize a display effect in another task.

Runs bx309–312 and bx334–337 were independently checked. Jobs 7949354, 7949756 and 7949787 linked the training and test flags, exact order reversals and full-population measurements.
