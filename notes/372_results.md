# Training on unfamiliar attempts changes which errors get fixed

[Protocol](372_replay_pre.md) · [Earlier manipulation](370_results.md) · [Nearest papers](371_repair_prior.md) · [Two-call policies](374_select_pre.md) · [Reproduction and grading](../src/contrastgrade.py) · [1B effects](../results/skills/spider/learn348/refresh363/repair372/panels_1/groups.csv) · [7B effects](../results/skills/spider/learn348/refresh363/repair372/panels_7/groups.csv)

The solver practices reviewing a first attempt and emitting a complete SQL answer. The supervising targets are the exact programs approved earlier on 2,271 training requests. Change the model that supplies the practice attempts. **Seen** has trained on the target database including this example. **Held** has an equivalent workload on different databases. Both use D first calls for practice. At deployment, each sees the same first call from the fully trained solver. An alternative is to make an independent second proposal with a different context. Every outcome is measured against a fresh question on one of 28 other development databases. Scores include unexecutable proposals in the denominator. The selector sees only public information at test and learns from the old record of 1,436 submissions or abstentions. Each size has one training seed.

## Held minus Seen, in percentage points

All intervals use the same 10,000 paired resamples of the 28 databases and are conditional on the trained agents. Recovery means the first answer was wrong but the second works. Damage is the reverse. These are fractions of *all* 1,244 questions, so second-call accuracy equals first-call accuracy plus recovery minus damage. The deployment rule learns whether to keep the original or use the new proposal.

| Size and first call | Second alone | More recoveries | More damage | Learned choice |
|---|---:|---:|---:|---:|
| 1B D | +0.24 [−0.98, 1.40] | +1.85 [0.95, 2.87] | +1.61 [0.98, 2.36] | +1.13 [0.09, 2.28] |
| 1B M | +0.96 [−1.01, 3.13] | +2.65 [0.87, 4.68] | +1.69 [0.91, 2.58] | +2.09 [0.07, 4.31] |
| 7B D | 0.00 [−1.30, 1.26] | +1.61 [0.97, 2.37] | +1.61 [0.67, 2.65] | +1.05 [0.37, 1.77] |
| 7B M | +0.08 [−1.78, 1.75] | +1.77 [0.60, 2.93] | +1.69 [0.65, 2.85] | +0.64 [−0.99, 2.18] |

**The primary second-call test is inconclusive.** With D first at 7B, both second calls work on 607 of 1,244. Held recovers 65 cases to Seen's 45 and damages 42 to Seen's 22. Twenty more corrections and twenty more regressions cancel in the mean. The selector recovers a net 13 additional successes with Held. That increase is a secondary contrast. Giving demonstrations to the initial solver changes the effect on second-call performance by +0.72 [−1.40, 3.11] at 1B and +0.08 [−2.10, 2.16] at 7B, neither reliable.

## Other things we could do with two calls

Percent selected correctly, using the same learned rule family in each condition. Blank trains to propose a fresh answer with no first attempt. Original and Current train on attempts by an untrained and a fully trained first solver respectively. G is a separate untyped-schema call by the same trained first solver. Switch alternates D and M. The standalone D and M first calls score 31.43 and 27.89 at 1B, 46.95 and 46.46 at 7B.

| Size and first call | Seen | Held | Blank | Original | Current | G | Switch |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1B D | 33.36 | 34.49 | 34.41 | 35.85 | 32.88 | 36.98 | 35.69 |
| 1B M | 33.20 | 35.29 | 36.74 | 37.06 | 31.75 | 38.02 | 35.69 |
| 7B D | 49.92 | 50.96 | 50.08 | 49.92 | 49.52 | 50.88 | 52.73 |
| 7B M | 51.21 | 51.85 | 52.17 | 51.69 | 51.29 | 52.17 | 52.73 |

At 1B the untyped branch beats Held after either D or M. For D it gains 2.49 [0.62, 4.49] and for M it gains 2.73 [0.09, 5.32]. At 7B switching beats Held by 1.77 [−0.35, 4.08] after D and 0.88 [−0.78, 2.49] after M. These alternatives avoid the extra review adapter and generating the review curriculum, with different prompt and response lengths. [1B charges](../results/skills/spider/learn348/refresh363/repair372/panels_1/policies.csv) · [7B charges](../results/skills/spider/learn348/refresh363/repair372/panels_7/policies.csv). No evidence here for recommending the more expensive replay approach over the simpler two-proposal alternatives.

The attraction for ongoing learning is that the value of a new skill depends on which earlier mistakes it can fix, how often it breaks earlier correct answers, and which changes the controller will accept. The paired decomposition makes this concrete in a case where the aggregate accuracy of the trained second procedure is identical. These are prototype results on the repeated development panel. No holdout was opened.

