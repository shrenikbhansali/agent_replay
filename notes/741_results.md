# The best agent depends on when we ask it to act

20 December 2026 · [Design and endpoints](738_pre.md) · [Serving](../src/serve739.py) · [Router](../src/consult740.py) · [Scoring](../src/value741.py) · [Last update](743_results.md)

**The best fixed training and deployment pair changes between rollout and final evaluation.** During rollout a learner that always sees the full registry and retrieved examples is strongest. Once the last release enters the weights, a learner that never sees either leads. This ranking uses the initial five training histories crossed with four prompts. These are single-history STE training-source results. They do not establish which system to deploy elsewhere.

## Exact calls on 7B

At each of three releases the agent receives two demonstrations for each new method and all names before the next training block. The rollout panel contains 1,792 time-indexed assessments on 800 distinct requests. Incoming requests from the just-installed APIs contribute 608 assessments. A further 1,184 assessments cover earlier APIs. We average equally across releases, then APIs, then requests. The mixed mean differs from a simple average of its two columns. The final column of accuracies uses all 800 after the last update. One prompt asks for one method with typed arguments. These are offline predictions without service execution.

| Training / serving | Rollout | Incoming | Earlier | Final | Tokens per request during rollout |
|---|---:|---:|---:|---:|---:|
| Direct / direct | 31.92 | 0.00 | 47.41 | 60.13 | 104 |
| Names / names | 38.57 | 11.87 | 53.41 | 54.50 | 420 |
| Examples / examples | 48.51 | 36.55 | 52.68 | 53.25 | 187 |
| Names and examples / same | 51.09 | 41.15 | 55.18 | 53.38 | 503 |
| Mixed / direct | 29.80 | 1.12 | 43.10 | 55.88 | 103 |
| Mixed / examples | 47.29 | 28.46 | 54.14 | 57.00 | 187 |
| Mixed / age rule | 42.14 | 27.64 | 44.02 | 55.88 | 134 |
| Mixed / archive checks | 45.64 | 27.96 | 50.90 | 55.88 | 177 |
| Copy nearest demonstration | 31.01 | 27.99 | 31.26 | 26.88 | 0 model tokens |

Each example gets one direct and one retrieved presentation in the mixed history. The age rule only consults memory when its closest example belongs to an API installed after the last weight update. Archive checks use the model's relative performance on two stored calls per predicted API, with its own request omitted from the candidate demonstrations. Ties follow age. We froze these decisions before grading. Deployment cost includes generated tokens and the apportioned cost of checks. It excludes non-model retrieval, storage and training. Costs of both possible responses during evaluation are distinct from the projected one-pass deployment cost.

## Comparisons against simpler policies

* In the 7B mixed history, using checks instead of age gains 3.50 points [1.33, 5.92] over the three releases. Using checks instead of always retrieving changes accuracy by −1.64 [−3.79, 0.34]. Compared with a learner trained and served with examples only, the gap is −2.87 [−5.22, −0.43]. Checks consume 36.14 tokens per assessment on average. They reduce projected cost by only about 10 tokens relative to always retrieving under mixed practice. In the first release of delayed serving, checks versus age give 45.75% versus 35.50%. Subsequently the corresponding levels are 44.93% versus 44.93% and 46.25% versus 46.00%. The first release accounts for almost the entire average advantage.
* The full names-and-examples specialist exceeds the direct specialist by 19.17 points [14.14, 24.17] on rollout. The difference at the end is −6.75 [−10.38, −3.50]. Differences in rollout composition matter. Restrict both to exactly the last 800 requests with identical available tools and demonstrations. The corresponding levels just before the last training block are 49.00% and 44.13%. This reproduces the change in point ranking on identical requests. The difference between specialists combines their training histories and their deployment prompts.
* Even with names and examples, the 7B incoming accuracy is 41.15%. On the 116 incoming requests with new, nonempty calls the same system gets 25.25%, versus 27.98% for the examples-only specialist, 19.52% for mixed with checks and zero for copying. The subgroup averages are over represented APIs within releases. We cannot select a deployment rule based on these labels.
* Removing demonstrations at inference after exclusively training with them is particularly damaging. The examples-only learner gets 48.51% with its familiar display and 3.23% direct on rollout, then 53.25% and 11.25% at the end. Removing a whole block changes format, content and length. The size of the gap alone does not tell us how much information the model needs.
* At 1B checks improve over age by 4.29 [1.38, 7.54] points and lose to always retrieving with mixed training by 3.35 [1.31, 5.55]. The full specialist leads in deployment at 46.44%, the examples specialist reaches 45.05% and the direct specialist 26.88%. At the end the direct specialist reaches 50.88% versus 49.63% with the full specialist. The latter difference is uncertain.

All quoted intervals are paired percentile ranges from 10,000 API resamples within release of introduction conditional on this fixed set of training histories. The 16 requests for an API stay together across uses and conditions. These are exploratory comparisons with repeated use of the same panel. Checkpoints, policies and initializations share data. A static learner using its familiar display is a stronger competitor than a simple heuristic here.

[7B averages](../results/program/741/olmo7/B_D_R_F_L/means.csv) · [7B by release](../results/program/741/olmo7/B_D_R_F_L/stage.csv) · [7B intervals](../results/program/741/olmo7/B_D_R_F_L/effects.csv) · [1B averages](../results/program/741/olmo1/B_D_R_F_L/means.csv) · [1B intervals](../results/program/741/olmo1/B_D_R_F_L/effects.csv)
