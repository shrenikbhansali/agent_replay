# 1204 · First sensitivity to sampling without replacement

[Plan](1204_pre.md) · [Technical retry](1204_runtime.md) · [Original paired training](1198_qrepeat.md) · [Paired data](../results/program/1204/unique.json). Development comparison, 23 December 2026.

**The sign prediction failed on both environments at seed one.** The solo deficit observed after training on assisted successes no longer appears under a different choice of lessons. It would be premature to conclude that using a helpful assistant to gather experience generally harms a successor.

Keep the same OLMo 3 7B collector, the same successful tasks and all recommendations visible to a fresh Qwen3-8B learner. For each task choose as many corresponding positions from each successful trajectory as the shorter one can supply without repetition, up to the original cap. On ALFWorld each learner now has 434 lessons and 55 updates instead of 528 and 66. On WebShop the change is from 930 and 117 to 785 and 99. The two logs within a domain still have equal sample counts both overall and per task.

| New task | Help on new task | From assisted wins | From solo wins | Difference in points [95% interval] |
|---|---|---:|---:|---:|
| ALFWorld | Absent | 51/212 | 49/212 | +0.94 [−6.80, 9.33] |
| ALFWorld | Present | 181/212 | 70/212 | +52.36 [44.07, 61.70] |
| WebShop | Absent | 72/384 | 70/384 | +0.52 [−3.72, 4.65] |
| WebShop | Present | 103/384 | 74/384 | +7.55 [3.81, 11.43] |

When assistance is available at deployment, the assisted histories have an advantage. Relative to solo use the effect grows by 51.42 points [40.91, 62.30] for household games and 7.03 [2.60, 11.68] for orders. One unchanged model handles both deployments. The household agent trained on assisted experiences gives 25.99 illegal commands per game when deployed without advice and 3.49 with it. Repeated errors within games contribute to this gap.

### What changed?

The solo-log student working unaided previously won 95 household games and 131 purchases. It now wins 49 and 70. The corresponding assisted-log student changes from 60 to 51 games and 58 to 72 purchases. The smaller gap mostly arises when the baseline deteriorates. Simply concluding that repetitions hurt the assisted learner reverses the direction of much of the observed change.

The comparison jointly changes which positions get weight, the number of updates, the peak and decay timing relative to examples, and the repeated use of a position. Also, the new rule still weights tasks by trajectory length. A matched dose or a controlled resampling experiment is needed to attribute a causal effect to repetition. The original experiment and the published-split plan remain unchanged. With further seeds, evaluate the same four deployments as well as replay with recommendations omitted.

Intervals use 10,000 paired draws of rooms or normalized query groups at fixed seed. The analysis job 7935695 includes four separately verified policies in bx161, bx163, bx169 and bx171. Results are conditional on one set of successes in each environment. Neither the absence of a significant effect nor the small point estimates establish equivalence.
