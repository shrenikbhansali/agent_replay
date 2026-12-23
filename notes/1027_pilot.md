# What a budget of 732 calls shows

22 December 2026. [Plan](1027_pre.md) · [paired results](../results/program/1027/twoone.json), CPU 7882569. Two first histories on 730 shared development turns. The full grids were already collected. This study **hides unused attempts** before grading and fitting, so these are simulated collection budgets.

| Collection and training | X | C | Direct D |
|---|---:|---:|---:|
| 183 requests × 4, ordinary | 41.23 | 67.33 | 66.16 |
| 183 × 4, Switch | 58.08 | 65.75 | 65.27 |
| 732 × 1, ordinary | 50.96 | 70.48 | 63.63 |
| 732 × 1, OneMenu | 58.01 | 67.40 | 58.63 |

With four attempts, Switch moves only approval pairs that succeed on the diagonal alone into the opposing cells. Versus ordinary replay at that budget, X improves 16.85 points [14.67, 19.07], +19.86 on OLMo 3 7B and +13.84 on Granite 8B. C −1.58, D −0.89. Relative to all 2,932 attempts with ordinary replay Switch gains 14.45 [12.14, 16.78], C −2.67, D +2.12, and loses 3.22 after alias conversion. The stronger full-budget U baseline still wins by 9.73 on X and 10.34 on C.

Holding attempts at 732, spreading them over more requests with ordinary replay improves X by 9.73 [7.81, 11.69] and C by 3.15, with different numbers of accepted requests and steps. At one attempt per request, re-rendering each successful call with both demonstration vocabularies gains 7.05 [4.67, 9.38] on X, +18.22 on OLMo and **−4.11 on Granite**. Switch versus OneMenu on X is +0.07 [−1.87, 1.97] but on D is +6.64. These are simultaneous design alternatives. Avoid inferring equivalence from an interval spanning zero. [1030](1030_pre.md) uses literal logged text under yet another information constraint.
