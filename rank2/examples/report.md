# Best-of-K table audit

Each prompt has 8 slots. Subsets are uniform without replacement. Every slot has a fixed grade and a score per model. The highest score wins with fixed or uniformly random tie priority.

Rounded cells assume exact subset means before rounding to nearest. The guarantees exclude replay noise and generalization to new samples.

The exact common single-slot mean is 1/2.

The allowed loss is 0.10 percentage points (pp). A candidate on an abstention row is the fallback only if forced.

| K | `Aster` (%) | `Birch` (%) | Candidate | Loss bound (pp) | Decision |
|---|---|---|---|---|---|
| 2 | [63.6350, 63.6450] † | [61.0350, 61.0450] † | `Aster` | 0.0000 | strict |
| 3 | [69.5142, 71.2547] | [66.4027, 68.4149] | `Aster` | 0.0000 | strict |
| 4 | [74.3550, 74.3650] † | [72.1350, 72.1450] † | `Aster` | 0.0000 | strict |
| 5 | [76.7370, 77.8095] | [75.8550, 76.9818] | `Aster` | 0.2447 | abstain |
| 6 | [79.4550, 79.4650] † | [80.3850, 80.3950] † | `Birch` | 0.0000 | strict |
| 7 | [80.5957, 81.9392] | [83.5253, 84.8941] | `Birch` | 0.0000 | strict |
| 8 | [82.9950, 83.0050] † | [87.9950, 88.0050] † | `Birch` | 0.0000 | strict |

† An input cell was supplied. The displayed limits use all reports for that model and round outward. Calculations use exact fractions.

Strict means a unique winner. Co-best allows a tie. The loss bound compares the candidate with the best listed model at that K. Bounds are computed separately by model, so the comparison can be conservative.

**Next budgets to measure** — K = 5. Among targets with missing cells, these have the largest abstention losses. This is a heuristic.
