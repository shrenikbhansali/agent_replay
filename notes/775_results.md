# Keeping every prompt fixed and changing what the agent learns from it

20 December 2026, 22:39 UTC · [Protocol](773_pre.md) · [Token weights](../src/credit773.py) · [Loss](../src/loss774.py) · [Scoring](../src/scored775.py) · [Prior work](782_literature.md)

**The same requests, examples, answers and optimizer batches can produce different reliance on memory.** Starting from the same model before each of three STE updates, we change which target tokens get more supervision when retrieval is present. A second copy gets exactly the opposite weights. Only earlier skills are treated.

Every teaching call has a direct and a retrieved presentation. Let m be its tool-name token count and c its continuation length including EOS. In M, the direct presentation shifts min(m,c) units of loss weight from continuation to tool, uniformly within each segment. The retrieved presentation shifts the same amount back. A reverses M. Every presentation retains its original total mass and every target token receives total weight two across the two views. U and V repeat the operation on a deterministic random set of m token positions. B leaves every weight at one. Update sizes may differ because gradients, step denominators, clipping and optimizer moments depend on the treatment.

## Earlier skills

| Model | Loss emphasis in direct practice | Tool alone without / with retrieval | Exact call without / with retrieval |
|---|---|---:|---:|
| 7B | Method M | 88.07 / 90.28 | 48.04 / 53.69 |
| 7B | Continuation A | 70.51 / 89.33 | 41.65 / 50.68 |
| 7B | Arbitrary positions U | 85.44 / 90.03 | 50.41 / 53.28 |
| 7B | Remaining positions V | 88.20 / 90.27 | 51.59 / 52.75 |
| 7B | Uniform B | **90.49 / 90.91** | **52.35 / 54.06** |
| 1B | Method M | 83.68 / 85.20 | 40.42 / 45.20 |
| 1B | Continuation A | 50.52 / 84.19 | 31.11 / 44.11 |
| 1B | Arbitrary positions U | 70.51 / 85.03 | 39.89 / 46.26 |
| 1B | Remaining positions V | 69.96 / 86.03 | 39.89 / 45.37 |
| 1B | Uniform B | 79.72 / 86.03 | 41.36 / 45.45 |

For each copy, retrieval benefit is the assisted score minus the direct one. The primary effect is how much this benefit changes when we move method supervision from direct to retrieved practice (A minus M). These are differences in points, computed before rounding. Intervals resample APIs within introduction cohorts across fixed fits, retaining each release and question pairing.

| Contrast on earlier tools | 7B | 1B |
|---|---:|---:|
| A minus M, tool | **+16.62 [4.54, 29.80]** | **+32.15 [20.49, 43.61]** |
| V minus U, tool | −2.52 [−8.35, 2.52] | +1.55 [−7.17, 10.62] |
| Difference between the two, tool | +19.14 [4.20, 36.29] | +30.59 [17.04, 45.51] |
| A minus M, arguments | −0.42 [−7.42, 6.09] | +2.65 [−4.16, 8.89] |
| A minus M, exact call | +3.39 [−5.08, 12.45] | +8.21 [1.72, 14.01] |

The primary effect for releases 2, 3 and 4 is +13.54, +19.75 and +16.55 points at 7B and +57.81, +16.00 and +22.64 at 1B. On 608 incoming assessments, which have no change to their loss weights, the primary difference is −1.18 [−2.84, 0.27] and −1.26 [−4.33, 1.79]. The earlier-minus-incoming difference in the tool effect is +17.79 [5.66, 31.01] and +33.40 [21.35, 45.26]. These are single-update copies from the same mixed learner. Outcomes from an altered copy never feed a later transition.

Among 230 earlier questions with nonempty calls absent from teaching, direct exact accuracy is 31.88% (M), 15.14% (A) and 30.82% (B) at 7B, with 17.86%, 8.41% and 16.23% at 1B. These are repeated assessments of familiar tools. The primary sample contains 1,184 earlier assessments. We average questions within API, APIs within release, then releases equally.

## What it does and does not buy

The strongest effect at 7B comes from a deterioration under A. Against uniform supervision, M changes direct tool selection by −2.43 points [−8.08, 1.59] and direct exact calls by −4.31 [−10.03, −0.04]. At 1B it improves direct tool choice by 3.96 [0.82, 7.76], but direct exact calls change by −0.94 [−6.68, 4.31]. These extreme shifts are useful interventions. Uniform mixed practice remains the practical reference. A name prefix may be special because it is emitted first. The random-position control cannot distinguish this from the semantics of tool choice. A follow-up should factor answer order and evaluate actual task execution.

## Checks

The B branches recovered all six expected adapter hashes. A different inference batching of the last 1,600 calls changed 27 generated strings and 6 exact decisions at 7B, and 47 strings and 7 decisions at 1B. At 7B clipping occurred on 184 of 228 steps for M, 178 A, 180 each U and V, 177 B. At 1B clipping occurred on 226 steps per altered condition, 224 for B. One initial CPU scorer [7855189](../logs/ed-read7751all-7855189.log) referenced a parent configuration through the wrong module and failed before constructing any data table. Both completed analyses use the same revised import path. No fitting or output changed.

[7B estimates](../results/program/775/olmo7/all/effects.csv) · [1B estimates](../results/program/775/olmo1/all/effects.csv) · [7B release values](../results/program/775/olmo7/all/stage.csv) · [1B release values](../results/program/775/olmo1/all/stage.csv) · [7B loss accounting](../results/program/775/olmo7/all/updates.csv) · [1B loss accounting](../results/program/775/olmo1/all/updates.csv)
