# Does the agent solve a familiar task on the second visit?

20 December 2026 • [Design](571_pre.md) · [First attempts](570_results.md) · [1B results](../results/program/570/olmo1/bank1/I/UG/repeat/verified.json) · [Counts](../results/program/570/olmo1/bank1/I/UG/repeat/joint.csv)

After the last update each learner repeats the full stream in the same order without any further changes. The corresponding game is excluded at retrieval, masking a record on 288 of 2,400 visits per policy. The adapter and procedure may still contain information from the episode. No second pass outcomes are used for learning. This is a revisit diagnostic inspired by [AgentCL](566_literature.md). The rooms and requests are familiar. The separate 568 panel measures transfer to other games.

## OLMo 2 1B Instruct

CPU aggregation 7848784. The primary split below covers the 2,000 requests in blocks 2–6 of draw 1, interleaved order I. Success in percent weights the three environments equally. F is measured by a single pass using the warm system unchanged.

| Policy | First | Repeat | Repeat − first, points | Repeat − F, points | First, all | Repeat, all | Final block, first → repeat |
|---|---:|---:|---:|---:|---:|---:|---:|
| F | 46.09 | — | — | — | 46.40 | — | 45.36 |
| U | 44.66 | 43.27 | −1.39 [−2.84, +0.08] | −2.82 [−4.60, −0.95] | 45.21 | 43.69 | 42.76 → 44.10 |
| G | 41.55 | 42.91 | +1.36 [−0.18, +2.87] | −3.18 [−5.10, −1.32] | 42.62 | 42.88 | 40.58 → 39.78 |

| Domain | U gains | U losses | G gains | G losses |
|---|---:|---:|---:|---:|
| ALFWorld | 29 | 48 | 50 | 37 |
| BabyAI | 17 | 24 | 19 | 16 |
| WebShop | 16 | 6 | 20 | 12 |

Each gain is a previous loss that becomes a win. The difference between G and U is smaller on the second visit, −0.36 [−1.86, +1.05]. Neither repeat score exceeds the warm reference. The interval convention is the same as [570](570_pre.md) and is conditional on each observed training path. All original per-block, performance and cost information is in the [summary](../results/program/570/olmo1/bank1/I/UG/repeat/summary.csv) and [second-pass ledger](../results/program/570/olmo1/bank1/I/UG/repeat/second.csv).

## OLMo 2 7B Instruct

[CPU aggregation 7849136](../results/program/570/olmo7/bank1/I/UG/repeat/verified.json) used the same 2,000 requests in blocks 2–6 with masked same-game retrieval. There were again 288 masked records per learner over all 2,400 visits.

| System | First, blocks 2–6 | Second, blocks 2–6 | Change in points | Second minus F | All first | All second |
|---|---:|---:|---:|---:|---:|---:|
| F | 57.08 | — | — | — | 57.21 | — |
| U | 53.32 | 53.65 | +0.32 [−1.40, +1.99] | −3.44 [−6.20, −0.99] | 54.08 | 54.22 |
| G | 54.65 | 55.92 | +1.27 [−0.52, +3.16] | −1.16 [−3.69, +1.21] | 55.18 | 56.32 |

The [paired counts](../results/program/570/olmo7/bank1/I/UG/repeat/joint.csv) show 39 gains and 48 losses for U on ALFWorld. G gains 35 and loses 28. On BabyAI the counts are 26 and 20 versus 26 and 18. On WebShop they are 39 and 22 versus 28 and 19. G outperforms U on repeat by 2.28 points [0.31, 4.54]. Its estimate still trails the warm policy and its own estimated change includes zero. The [complete scores](../results/program/570/olmo7/bank1/I/UG/repeat/summary.csv) therefore provide no convincing benefit of repeated experience against a strong frozen deployment at either scale.
