# Testing local practice against reassigned histories

20 December 2026. [Assignment design](490_pre.md) · [readout](491_pre.md) · [competing work](490_literature.md).

### OLMo draw 3731

The first [audit](../results/program/491/olmo7/one/graded.json) re-executed the archived D/M answers, reproducing all 138 reference arrays from 483. [Natural queries](../results/program/491/olmo7/one/naturalall.csv) use the identical deployed contexts, the 626 requests in their original language and genuine earlier approvals. L practices with the nearest admissible records from the same database. W reallocates the same complete records within database. Neither uses corrupted demonstrations.

| Practice | N, direct (%) | H, with nearest approvals (%) | H − N (pp) |
|---|---:|---:|---:|
| D | 49.52 | 55.43 | 5.91 |
| M | 50.00 | 52.40 | 2.40 |
| L | 46.96 | 51.44 | 4.47 |
| W | 47.44 | 53.99 | 6.55 |

Primary L minus W effect on H minus N is −2.08 [−4.39, 0.17]. On the cyclic misalignment comparison H minus J it is 0.00 [−1.81, 1.78]. L minus D under H is −3.99 [−7.55, −0.19]. The nearest-record strategy misses the +2 point practical hurdle. On [installed fields](../results/program/491/olmo7/one/field.csv) L and W yield 35.41% and 37.22% with history, and on [implicit definitions](../results/program/491/olmo7/one/local.csv) only 2.08% and 2.92%. High separation of record relevance and successful cost checks justify completing the remaining draws under the original protocol. These results make it risky to assume that useful retrieval at service should also be used for every weight update.


### All OLMo draws and initial Zephyr draw

20 December, 06:43 UTC. [OLMo readout](../results/program/491/olmo7/all/graded.json) · [Zephyr draw 3731](../results/program/491/zd/one/graded.json). All 626 requests and 28 development databases are the same in each draw. Values in percentage points are calculated from unrounded, paired responses.

| Reader | Practice | Direct N | Replay H | H − N | H − J |
|---|---|---:|---:|---:|---:|
| OLMo, three draws | D | 49.63 | 55.91 | 6.28 | 2.88 |
| | M | 49.63 | 53.25 | 3.62 | 0.69 |
| | L | 47.76 | 52.18 | 4.42 | 1.06 |
| | W | 47.82 | 53.73 | 5.91 | 1.28 |
| Zephyr, first draw | D | 65.65 | 68.53 | 2.88 | 2.72 |
| | M | 62.30 | 67.57 | 5.27 | −0.48 |
| | L | 64.06 | 68.21 | 4.15 | 0.96 |
| | W | 64.22 | 68.05 | 3.83 | 0.96 |

The prespecified difference between correctly paired local training histories L and the reassignment control W in the gain from replay H over direct N is −1.49 [−3.39, 0.48] for OLMo and +0.32 [−1.91, 2.46] for the first Zephyr draw. Replacing N with mispaired J gives −0.21 [−1.39, 1.16] and 0.00 [−1.68, 1.77]. These are conditional database-cluster intervals. Correct local pairing at training is insufficient as the core method. A direct-training reader given ordinary nearest successes at deployment remains competitive. See [OLMo contrasts](../results/program/491/olmo7/all/naturalall.csv) and [Zephyr contrasts](../results/program/491/zd/one/naturalall.csv).

### Completed Zephyr replication

20 December 2026 at 07:23 UTC. [All three draws](../results/program/491/zd/all/graded.json) · [natural requests](../results/program/491/zd/all/naturalall.csv) · [opaque names](../results/program/491/zd/all/local.csv) · [field reassignment](../results/program/491/zd/all/field.csv).

| Practice | N (%) | H (%) | H minus N (pp) | H minus J (pp) |
|---|---:|---:|---:|---:|
| D | 65.28 | 68.05 | +2.77 | +3.09 |
| M | 62.83 | 67.78 | +4.95 | +0.64 |
| L | 63.79 | 67.52 | +3.73 | +1.12 |
| W | 64.32 | 67.84 | +3.51 | +0.11 |

On the original 626 requests in 28 training databases the difference L minus W in H minus N is **+0.21 [−1.86, +2.54] pp**. It is +1.01 [−0.11, +2.09] using J as the control. The absolute difference between L and W with H is −0.32 [−1.63, +0.93]. The primary result provides insufficient evidence for pursuing correct pairing alone as the method. The differences use unrounded means.

In the constructed implicit-definition diagnostic, three-draw Zephyr accuracy is 44.86% with L and 24.03% with W. Their difference is +20.83 [15.28, 26.25] points. Success under both definitions gains +16.11 [10.56, 22.22] points. Conflict accuracy changes +0.28 [−2.92, +3.75]. In [OLMo](../results/program/491/olmo7/all/local.csv) L and W score only 2.08% and 2.78% on the implicit definition, a difference of −0.69 [−2.08, +0.28]. On reconfigured fields, Zephyr's difference in H minus N is +1.31 [−1.35, +4.07]. The favorable effect is specific to a reader and a diagnostic. The two tasks have different estimands. Do not subtract their effects or treat them as independent replications.

H100 jobs 7844835 and 7844839 failed for insufficient device memory. The unstarted jobs 7844837 and 7844841 were cancelled. The [replacement training](../logs/cl_train490bcfix_commands.txt) and [generation](../logs/cl_past491bcfix_commands.txt) used H200. Jobs 7844904 and 7844905 verified and graded the completed set.
