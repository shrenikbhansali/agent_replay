# Matching the compiler to the actor is a weak effect on the primary diagnostic

20 December 2026 · [Protocol](553_pre.md) · [Crossed scores](../results/program/553/olmo7/bank1/URAF/summary.csv) · [Effects](../results/program/553/olmo7/bank1/URAF/effects.csv) · [List changes](../results/program/553/olmo7/bank1/URAF/changes.csv).

The compiler refits on earlier blocks and is scored on the next block. Over blocks 2 to 6 this gives 8,044 held decisions in successful training histories. No longitudinal probe is used. The central comparison exchanges the two learned lists across the 7B U and R actors while keeping the observed state and memory fixed. Entries are differences in percentage points of command agreement, averaged equally over domains.

| Fitted list relative to | U | R | Mean |
|---|---:|---:|---:|
| Other actor's list, primary | −0.03 | +0.25 | **+0.11** |
| Episode-precision rules, then confidence-gated retrieval S | +0.41 | −0.04 | +0.19 |
| Treating the actor as always failing Q | +2.23 | +2.58 | +2.41 |
| Episode-precision list with memory selectors L | +0.74 | +0.61 | +0.68 |
| Episode-precision plain rules H | +2.05 | +1.17 | +1.61 |
| Direct actor | +10.57 | +28.13 | +19.35 |

There is little evidence that the identity of the fitted actor matters at this operating point, even though the absolute benefit of having assistance differs sharply. The comparison with the actor-independent S is much smaller than the comparison with Q. The swap changes agreement by +0.19 in households, +0.17 on the grid and −0.03 in shopping.

The sensitivity with zero bonus for avoiding a model call gives +2.71 points against exchange, with +0.00 for U and +5.42 for R. It gains only 0.38 over S. It also invokes the actor more frequently. For instance household U automation drops from 54.5% to 29.1%. This sensitivity motivates evaluating value per call and robustness to changed weights. The primary bonus remains fixed in the prospective comparison.

During the original CPU analysis, the actor name and its accuracy count were assigned the same output field. The failed 7847402 produced no results. We separated the fields as reader and actor and reran without changing the fit or score. The two-reader and four-reader versions agree on the primary contrasts. The earlier script digest was ec5c613a9a82a6717775241fcf1be8eceac3c5712a978c8015c3f236d0bb5aa2.
