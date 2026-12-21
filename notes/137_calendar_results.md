# Timing of corrections under constant label counts

20:02 UTC. All 60 histories passed the prespecified calendar checks. CPU 7775395 reproduced the generation, parent manifest, checkpoints and tests and matched hashes for all full training multisets within each comparison. Sorted rows include the complete prompt, target, request, role and view. The schedule moves a single changed assignment between four otherwise balanced services every step. Only where that change is applicable and its corresponding answer can vary on the unrelated background. The per-batch answer histogram and request order, as well as the entire replay stream, agree. The silence control substitutes a blank for any inactive list, including on reviews. Metrics are in percent and paired point differences, mean of the three split means. Same test data reused for development. Costs 8,025 GPU seconds across 30 H100 and 30 H200 allocations. See logs/cl_137*_commands.txt, results/cl/calendar_olmo1 and CPU figure job 7775557.

| Unrelated background | BANKING77 | CLINC150 |
|---|---:|---:|
| F by phases since active, 0 / 1 / 2 / 3 | 91.0 / 71.7 / 71.2 / 64.0 | 95.1 / 76.6 / 74.9 / 70.9 |
| Earliest minus latest F [split range] | −27.0 [−34.9, −14.7] | −24.3 [−26.3, −21.7] |
| Equal service weighting | −27.0 | −24.5 |
| Earliest minus latest D / R / J | +0.6 / +17.8 / −9.9 | +1.3 / +20.2 / −3.7 |
| Earliest minus latest stale action | +28.1 | +24.3 |
| Earliest final F minus F after phase 1 | −20.6 | −19.0 |
| Earliest minus latest F in silence | −3.1 | −4.7 |
| Difference between these timing effects | −23.9 | −19.6 |
| Interleaved minus blocked F [split range] | +7.5 [+5.0, +11.6] | +8.0 [+5.9, +12.1] |
| Interleaved minus blocked D / R / J | +0.04 / −0.5 / +6.8 | +0.02 / +1.2 / +9.2 |
| Interleaved minus blocked J [split range] | [+4.7,+9.1] | [+7.6,+11.6] |
| Equal service weighting gain F / J | +7.4 / +6.7 | +8.2 / +9.3 |
| Minimum service F, blocked → interleaved | 58.4 → 76.5 | 63.3 → 84.8 |
| Minimum service J, blocked → interleaved | 50.6 → 66.2 | 54.7 → 70.3 |
| Old cohort D / F / R / J blocked | 95.9 / 93.1 / 88.5 / 83.6 | 95.2 / 92.1 / 86.9 / 81.0 |
| Old cohort D / F / R / J interleaved | 95.7 / 91.8 / 90.5 / 84.3 | 95.0 / 92.6 / 87.6 / 82.1 |

All forecast thresholds on dataset means pass. The first-versus-last assignment illustrates a tradeoff. The last active service is much easier to override in an irrelevant context too. First versus last J changes sign across splits. In contrast, interleaving improves mean J on all six splits. The separate minima can be reached on different services and are taken before averaging schedules. In silence interleaving changes J by only +0.7 and +2.4 points on BANKING and CLINC. The fall on already learned corrections and the order effect measured on the same examples discriminate continual degradation from forward transfer alone. This establishes a schedule effect in this simulated protocol, with no claim of a causal circuit or an optimal repair. Interleaving here uses future data. A useful method should work on a stream without tomorrow's exceptions.
