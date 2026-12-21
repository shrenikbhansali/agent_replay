# How much can a single response tell the agent about its coverage?

[One-judgment theorem](375_onejudgment.md) · [Limit with adaptive scheduling](376_blindspot.md) · [Variance and design](377_precision.md) · [Exact evaluation](../src/monitor.py) · [7B tables](../results/skills/spider/learn348/refresh363/matrix368_7/monitor377/summary.csv) · [1B tables](../results/skills/spider/learn348/refresh363/matrix368_1/monitor377/summary.csv)

In the 7B pilot [368](368_results.md), replacing D training by M training changed three-call coverage by −3.94 points. An online agent cannot inspect every grade, so could it learn about this drop with a single submission per task? We recomputed the exact expectation and variance over hypothetical randomized collectors for these 1,244 fixed questions and proposals. The judges used for evaluation knew all labels. Only equivalences between observed public outcomes and the pre-existing selectors enter the hypothetical logging design. The old log did not use this randomized design. These are conditional measurement errors, distinct from uncertainty about the other tasks a future agent will encounter.

### Does the change have an unbiased estimate?

| Original panel | Change known without a grade | Exactly knowable with ≤1 grade | Unbiased with ≤1 grade | Mean minimum worst bias in points | Actual bias in points |
|---|---:|---:|---:|---:|---:|
| 7B M − D | 60.85% | 86.90% | 98.55% | 0.362 | +0.020 |
| 1B M − D | 54.82% | 83.52% | 98.15% | 0.452 | −0.050 |

At 7B the absolute coverage of one or both agents has no unbiased estimate on 24 questions. On six of them the difference still does, even though neither individual value does. The sharp worst absolute bias for the aggregate change is 0.362 percentage points. It requires no assumption about the true frequencies of order-sensitive questions. Our particular best affine approximation incurs just 0.020 points of bias on realized grades. That cannot be promised on other tasks. Single-procedure mean success and selected-answer success are linear in the rewards and therefore always have an unbiased estimate given sufficient support. For the change in selection misses, the worst bias is identical to that of coverage.


### What does measurement cost on the first 7B panel?

The fresh collector executes both agents, six attempts total before local deduplication. When no valid submission exists it records a zero. Uniform chooses uniformly among executable ordered results. Focus samples proportionally to absolute coefficients for this particular change. Protect uses Focus with probability 1/4, otherwise choosing the old submission when available. Both use the new choice then any executable answer as fallback, which can outperform abstention. Each cell below gives standard error from random submissions in percentage points, first using the realized grades and then taking a worst possible assignment of grades.

| Proposal distribution | Submitted success | Zero offset | Center at 1/2 | Minimax offset |
|---|---:|---:|---:|---:|
| Uniform | 50.98% | 1.124 / 1.951 | 1.305 / 1.464 | 1.088 / 1.211 |
| Focus | 49.99% | 0.816 / 1.243 | 1.000 / 1.200 | 0.718 / 0.897 |
| Protect | 54.94% | 1.614 / 3.510 | 2.214 / 2.311 | 1.967 / 2.138 |

The old selector alone achieved 55.23%, and the updated one achieved 52.41%. Relative to the old selector, Focus gives up 5.23 points of submitted accuracy in expectation. Protect gives up 0.28 points here. That small difference partly comes from the fallback on invalid old actions. Keeping the fallback even with no exploration gives 56.59%. Against this six-attempt alternative the true cost of Protect is 1.65 points. These are unconditional changes over 1,244 questions, measured on the same examples as the grades. The offset controls variability without changing the logging law. Minimizing worst variance can increase actual variance. For example, at 1B under uniform logging the minimax estimate has 1.146 points realized standard error versus 1.081 with no offset. No prediction of performance on future orders is made.

**Limits.** At 7B, term cancellation recovers only six cases with genuinely nonlinear individual coverage. Most of the practical precision comes from identical answers and linear differences. Always model the cost of obtaining both proposal sets. One answer per task is a restriction on judgment, not on the number of model calls. To monitor a continual learner we still have to choose which alterations to run on each task and which answer to deploy. The task-conditional formulas do not support evaluating an entirely different past learner from a deterministic log.

[Simulation 7B](../logs/ed-measure3777-7807648.log) · [Simulation 1B](../logs/ed-measure3771-7807649.log). Numeric results for all primary and secondary fixed-panel comparisons are in the tables linked above. For the fraction with cancellation of two nonlinear terms, inspect only the union and missed-opportunity rows. For every metric the column counts how often that metric is unbiased while the two individual coverage terms are ambiguous.

