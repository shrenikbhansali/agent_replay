# Is one shared binary draw enough?

**28 December 2026, 14:49 UTC.** A follow-up to the [fixed-marginal construction](v4_uniform_winner.md). The joint maxima, the prompt-local bounds, the 21 majority panels, and their basic screen are known. We have not evaluated this family of joint distributions. The question is whether the existence result really requires elaborate coordination, optimization over files, or access to every rival. This is a deliberately score-aware hypothetical, independent of any historical claim about PPE. It is distinct from renewing an old comparison after one bit of performance feedback per row.

## Distribution

Fix two models on an existing panel, the released runner-up B and winner A. Flip **one shared coin for the task**. The high branch occurs with probability $p$. Independently on each row, take the highest $p$ fraction of the options by a statistic, splitting a tied score uniformly and exactly. On the other branch use the residual mass. Draw independently on different rows conditional on this one bit. This gives every legal local option exactly the original uniform probability. Use no file balancing. There are no changes to the opponents available or prior choices. Compare with fully independent draws.

Test exactly these local statistics first.

* B's number correct (uses **only the target**).
* The negative of A's number correct (uses **only the incumbent**).
* B's number correct minus A's (uses **only that pair**).

Use the original 13 models on the same five PPE tasks and the six joint judges on those five tasks. Primary probability $p=2/3$. Report sensitivity at $1/2, 11/20,3/5,3/4,4/5$ on GPQA and IFEval. Do not optimize these settings per target. Report signed mean differences on each branch, the probability B strictly beats A, and both a lower and an upper bound on B beating everyone. Conditional distributions factor by row. Use integer convolution, the largest rival loss and a union bound for the latter interval. Round all probability intervals outward. Verify conditional probabilities, the common support and full marginal expectations. In particular, an upper bound below one half or an inconclusive interval is a reportable result.

For GPQA, if the public runner-up can win a majority at two thirds, also show what requiring at least one and two percentage points of separation does to that probability. Quantify underperformance on the other branch, and how often that same result would be visible from the unconditional variance test. Do not extend a successful comparison on one panel to all possible winners or assume this describes normal practice.

## Interpretation

This isolates the power of a single common random bit in the presence of fixed per-row score lookups. The cost of constructing a score table is real. A local score-aware rule remains deliberate coordination even when it needs only one model or a few lines of code. The shared-draw examples ordering options independently of scores and all failed transfers remain part of the account.
