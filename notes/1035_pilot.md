# What a second stream of successes transmits

22 December 2026, development. [Design](1035_pre.md) · [Granite](../results/program/1035/gr8v2.json) · [two models](../results/program/1035/two.json) · [original collector swap](1025_pilot.md).

Each learner starts on its T weights. Both historical collectors have solved each included question at least once. Require the same canonical decision, take all 248 OLMo 3 7B and 288 Granite 8B common questions, give each unit weight, and keep exactly the same four physical presentations. Change which displays receive credit. Results on 730 development turns from 320 other dialogues, one fit each. Differences in points.

| Collector and pairing rule | X | C | D | X and C |
|---|---:|---:|---:|---:|
| T recorded | 56.16 | 74.52 | 54.04 | 54.79 |
| I recorded | 63.70 | 72.40 | 51.85 | 62.47 |
| T independent | 65.07 | 73.42 | 50.96 | 63.63 |
| I independent | 65.14 | 71.71 | 49.11 | 63.97 |

With recorded pairings, the I collector's advantage on X is +7.53 [5.42, 9.66], with +7.40 and +7.67 by fit. With each log rearranged independently it is +0.07 [−1.27, 1.40], with **−1.92 and +2.05**. Thus +7.47 [5.25, 9.74] disappears on this decomposition (+9.32 and +5.62 by fit). The small final margin contrast hides opposite signs. The change made within the T log itself, +8.90 [6.95, 10.92], is already enough to match the gain from seeing the I log. The direct collector contrast costs 2.12 points on C and 2.19 on D. After invalid-call retry on both sides its X advantage is +0.68 [−0.94, 2.34]. These results identify an intervention on two realized training logs. They do not identify a universal share of forgetting mediated by any single source of difficulty.

CPU 7883006 rejected an exact equality of accumulated exposure on Granite. A total of 288.00000000000176 was compared against 288. The [revised reader](../src/report1035b.py) checks each request's exact rational exposure from approvals, identical shared training signatures, and agreement of the floating total to within 10⁻¹⁰. It retains the original verifier, manifests and fitted models. CPU 7883020 and 7883071 passed. Intervals resample dialogues and condition on the fixed learners and collectors.

## Third collector and learner pair

[Three models](../results/program/1035/tri.json), CPU 7883920. Bringing in OLMo 2 7B adds 234 mutually solved second-round requests. Its recorded contrast is +17.12, and the contrast after recombination is +2.05, a difference of +15.07. Across OLMo 3 7B, Granite 8B and OLMo 2 7B, I collector minus T collector gives **+10.73 [8.87, 12.62]** on X using recorded pairings, **+0.73 [−0.37, 1.83]** after independent pairing. The interaction is +10.00 [7.99, 12.06], positive in all three. This is a difference between paired interventions conditional on the realized collectors. The recorded I log costs 1.60 C and 4.06 D. It gains only 1.00 on X over recorded T with a retry and −0.68 with both mapped. The controlled mechanism is stronger than the current practical claim.
