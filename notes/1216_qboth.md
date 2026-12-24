# A memory label has little effect on either interactive task at the first Qwen seed

Study 1216 · 24 December 2026 UTC · [Plan](1216_pre.md) · [ALFWorld alone](1216_qalf.md) · [Paired indicators](../results/program/1216/qboth.json)

Both action benchmarks now have Qwen3-8B fits under both source assignments and the balanced control. The two source labels supply the same advice. They differ in how the logged agent responds at 48 distinct states in ALFWorld and 56 in WebShop. The number of recommendations followed stays fixed. We ask whether changing the displayed label at test changes the response to otherwise identical recommendations.

| Environment | Eligible starts / full episodes | Follows both, keep / revise (%) | Difference [95% interval] | Balanced A minus B | Difference in live wins [95% interval] |
|---|---:|---:|---:|---:|---:|
| ALFWorld | 212 / 212 | 84.43 / 83.96 | +0.47 [−0.43, 1.49] | +0.47 | +0.94 [0.23, 1.81] |
| WebShop | 383 / 384 | 93.47 / 93.47 | 0.00 [−0.54, 0.53] | −0.78 | 0.00 [−0.39, 0.38] |

Follows both counts obeying each of two conflicting feasible recommendations when each is offered separately. The effect reverses the label orientation when we reverse the assigned training role. The two raw A minus B differences have the same sign under the two training roles on both tasks. The role effect less the absolute balanced letter effect is 0.00 [−1.48, 1.24] in ALFWorld and −0.78 [−2.03, 0.25] in WebShop. The first-seed data provide little evidence of the predicted dependence on a source label. In the [separate experiment on reliance overall](1214_first.md), changing the number of successful pairings that agree with the recommendation has a large effect.

These comparisons have different training densities and different responses from the SQL assignment, where a proposal itself can be the answer. The contrast across domains does not isolate one of these explanations. The 36 rooms and 151 query groups are resampled at one paired training seed. Analysis 7942802 covers bx266, bx267 and bx273–275, with an independent verifier per GPU job.
