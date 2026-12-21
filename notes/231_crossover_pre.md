# 231 | A change in task score versus a change in what the agent can do

16 December 19:30 UTC. Prespecified extension after development pilot 228–230. In the small pilot, scrambling the identities of goals before LoRA adaptation gave nearly the highest raw success but poor sensitivity to the goal. The swap and replay intervention was mixed. Do not conflate the paired diagnostics with the native task.

## Samples and target

Use only the remainder of the ALFWorld training split, excluding the first 512 episodes entirely. Partition scenes into six disjoint hash folds. Score each episode exactly once. Source tasks come only from other folds. In each fold independently withhold roughly one third of object types by a deterministic hash, keeping the same source rooms and target assignments across learning methods. They can still appear incidentally on visited surfaces. No repeated train draws as independent test observations. Treat scene as the unit of inference, report per-fold estimates, and note overlap of training domains across fitted models and with prior pilot scene identities. No repeated selection on the official validation release.

For each of 1B and 7B the logging policy is the initial model prior. Record only paid-for observations. Compare assisted and unassisted results. No test episode can update any part of the agent. The leading prediction is that a shuffled-goal update will beat the untrained solver on five-inspection success but fall below it on the two-location paired success measure from 230 (both mean accuracy and the two correct fraction). Second, the paired replay loss is predicted to outperform that shuffled weight update on the latter. Its value over unfiltered pairing or direct measurement is open. Treat a null or a failed change of sign as evidence against the thesis. Validate the entire native task separately. Use macro averages within scene as the primary statistic, retaining episode-weighted means.

## Arms

Keep the pilot pre-update, named-goal-only, all, incidental, density and identity-shuffled arms. Add the four matched 230 arms, a direct Bernoulli learner trained from observed locations, and a direct conditional comparison learner on observed locations using own-goal examples only when they provide both hits and misses. The latter is identical to the task-only arm and will not be counted twice. Use exactly 40 steps of 32 text windows at 3e-5 in each case, seven projection families. The Bernoulli sample draws one in two examples uniformly from observed positives and the rest uniformly from observed negatives. Constant case-control sampling changes the intercept while preserving the conditional log odds ratio. Keep strong count-based controls. Store raw action scores, provenance and comparisons before seeing any evaluation rewards. Evaluate the measured count table with a centered model as a simple joint alternative in all cases.

No claim that this ablation constitutes harness evolution. We will need multi-round interaction, an executed choice guided by prior experience, and transfer beyond a single domain to claim a self-evolving agent.

## Resource plan

Fit 10 independent runs from a reset state within a job for each model and fold, with bitwise checks on reset and hashes of original inputs and saved policies. Estimated 1–8 minutes for one job, separate H100 and H200 lanes. Initial 12 jobs, reserve 14 and 24 minutes per 1B and 7B respectively. Budget and local data policy of 226 apply.
