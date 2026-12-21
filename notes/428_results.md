# A conservative test passed over many useful updates

[Protocol](428_tool_pre.md) · [Prior calculation on power](426_tilt.md) · [Public refitting](../src/fit428.py) · [Estimates](../results/skills/graphs/duel428/tests/evidence.csv) · [Results by draw](../results/skills/graphs/duel428/tests/scores/runs.csv) · [Means](../results/skills/graphs/duel428/tests/scores/means.csv)

**The full planner learned from every archive, and the new choices improved transfer on every one of the 144 histories. Always using the update gave higher average transfer accuracy than screening with failed attempts.** This comparison holds at each size, domain and assignment rate. Each group uses twelve random assignments on the same tasks. Rates and sizes share random numbers within a domain. Neither the histories nor the development requests are independent replications of the underlying environment.

The two settings use TaskBench with a typed menu, four distractors and the true number of tools. Success requires matching the entire directed graph. There are 1,970 learning requests in the Hugging Face inventory, 1,351 in multimedia. On each, choose between the incumbent plan A and its top alternative B if available. The pilot probability of A is 50%, 80% or 95%. Fit the planner on its own successful plans only. Its trainable parts are two language model output rows, a collection of scoring rules and a retrieval correction over previously accepted actions. The update can reselect the answer for each task from the pair. Only the evaluator learns what would have worked on the unopened side.

On failed pairs where the new and old policy differ, count the times the agent attempted A. Use the one-sided binomial tail under the actual probability of trying A. At a 5% level, would this test detect a net improvement on those failed requests? Use the decision to deploy on development as a **separate empirical comparison**. The mathematical guarantee concerns the original failures only. For 7B there were 20/24 approvals at 50%, 15/24 at 80%, and 7/24 at 95%. All 72 updates were beneficial on the failed cases and on transfer. The corresponding numbers at 1B were 17, 15 and 5, also with all improvements. In this trial even checking that the change looked good on the fitted successes would have led to using the full update each time.

### Service, assessment and transfer

The first three numbers in each row are the mean number of successes during collection, the mean true net improvement on the original failures after fitting, and the number of accepted changes out of twelve. The next three columns are **percentage point changes on different requests** versus deploying A. Joint uses the new policy for every request, restricted to the two available outputs. Screen uses the new policy only if the historical test passes. Free search lifts the two-output restriction and builds the highest-scoring feasible plan. It is outside the scope of the test. These are changes on 711 and 433 development requests respectively.

| Size | Inventory | A share | Successes | True on failures | Passed | Joint | Screen | Free search |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7B | Hugging Face | 50% | 323.2 | +58.4 | 10 | +6.89 | +5.72 | +15.10 |
| 7B | Hugging Face | 80% | 397.3 | +103.2 | 9 | +6.33 | +4.71 | +13.68 |
| 7B | Hugging Face | 95% | 433.9 | +119.3 | 5 | +5.83 | +2.45 | +12.44 |
| 7B | Multimedia | 50% | 363.6 | +48.2 | 10 | +9.60 | +7.99 | +19.15 |
| 7B | Multimedia | 80% | 482.0 | +84.8 | 6 | +9.20 | +4.68 | +18.82 |
| 7B | Multimedia | 95% | 539.2 | +100.3 | 2 | +9.30 | +1.62 | +18.53 |
| 1B | Hugging Face | 50% | 198.5 | +44.3 | 6 | +4.89 | +2.38 | +14.27 |
| 1B | Hugging Face | 80% | 226.6 | +80.3 | 7 | +4.29 | +2.40 | +11.85 |
| 1B | Hugging Face | 95% | 238.1 | +90.6 | 2 | +3.56 | +0.57 | +9.67 |
| 1B | Multimedia | 50% | 290.8 | +56.0 | 11 | +8.60 | +7.87 | +24.35 |
| 1B | Multimedia | 80% | 363.9 | +99.0 | 8 | +8.78 | +5.89 | +23.69 |
| 1B | Multimedia | 95% | 404.5 | +119.2 | 3 | +8.70 | +2.19 | +23.04 |

Serving everything with A would have solved 448 and 556 training tasks at 7B and 242 and 415 at 1B. At transfer A solved 24.47% and 42.73% at 7B, 14.91% and 30.48% at 1B. The true net gains on failures tend to be larger under high A shares partly because a successful B receives a smaller chance to be observed. The remaining failures form a different population, so this is not evidence of stronger learning. Any benefit from adopting on the old failures is hypothetical.

For equal assignment, the mean failed-vote estimates at 7B were 59.0 and 45.8. Their 95% intervals contained the true values on 11/12 and 12/12 assignments. At 1B the estimates were 41.4 and 58.1 and the counts 12/12 and 11/12. At other rates a raw count interpreted as a fair vote is biased. That invalid test would have approved every full change at 80% and 95%. This set of full changes includes no harmful update to reveal a false positive.

### More approved records can produce a worse model

The 95% assignment gives roughly 111 more successes per 7B Hugging Face history than fair assignment. Nevertheless, it reduces the transfer accuracy of reselecting an answer by 1.07 points [−1.95, −0.28] and that of free search by 2.66 [−4.08, −1.33]. At 1B the analogous changes are −1.32 [−2.22, −0.52] and −4.61 [−6.09, −3.18]. Multimedia is inconclusive for both choices. Changing the collection policy changes both which examples are learned and how many are available. The learner is a particular regularized structured planner. This experiment does not establish what a different weight learner would do with the same examples.

At 7B the reduction in **screened** performance from 50% to 95% is 3.27 [2.32, 4.27] for Hugging Face and 6.37 [4.53, 8.26] on multimedia. See [7B Hugging Face](../results/skills/graphs/duel428/tests/scores/byrate_7_h.csv), [7B multimedia](../results/skills/graphs/duel428/tests/scores/byrate_7_m.csv), [1B Hugging Face](../results/skills/graphs/duel428/tests/scores/byrate_1_h.csv) and [1B multimedia](../results/skills/graphs/duel428/tests/scores/byrate_1_m.csv). Paired intervals resample development tool groups after averaging the twelve assignments on each request. They keep all training outcomes and screen decisions fixed.

### Which component matters?

At 7B with equal allocation the joint update improves over A by 6.89 [4.98, 8.91] on [Hugging Face](../results/skills/graphs/duel428/tests/scores/paired_7_h_50.csv) and 9.60 [6.88, 12.41] in [multimedia](../results/skills/graphs/duel428/tests/scores/paired_7_m_50.csv). Relative to re-fitting just the output rows these gains are 3.22 and 3.60, and relative to training just the rules they are 1.35 and 1.35. Removing memory and refitting leaves differences of −0.02 [−0.19, 0.13] and +0.10 [−0.17, 0.40]. Removing the trained rules without refitting costs 4.85 and 6.64. The three-way interaction has intervals spanning zero. The 1B comparison with rules alone is uncertain in both domains. None of this establishes that all three parts have to change. The largest improvements come from lifting the restriction to the old answer pair. This motivates the [new generative trial](448_inside_pre.md).

[Board and assignments](../src/log428.py) in 7810285 and 7810325. Fits 7810536, 7810553, 7810556, 7810586. [Independent checks](../src/check428.py) in 7811682, 7811683, 7811808, 7811809. [Evidence](../logs/ed-credit428-7811901.log) locked before [private grading](../logs/ed-grade428-7811915.log), which reproduced 1,584 decisions and 192 interaction estimates.
