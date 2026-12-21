# Do examples have a better time to arrive?

21 December 2026 · [Protocol](874_pre.md) · [7B tables](875_7b.md) · [1B tables](875_1b.md) · [Dispatch](../src/traffic874.py) · [Scoring](../src/pay875.py)

**For a mixed learner with examples on one quarter of requests, use the clock first and recency second.** On 7B, the two indicators improve over uniform random display in all three development populations. These are policy evaluations using model responses from the same teaching histories. The two primary comparisons were additional value of recency on ALFWorld and Schema-Guided Dialogue. We had already seen a benefit on tool calls and the pattern by training phase in all three domains.

| Task | Unique requests | Proportional by phase | Earlier phase first | Earlier then recent | Additional benefit of recency |
|---|---:|---:|---:|---:|---:|
| STE exact call | 800 | 45.12 | 47.32 | 49.94 | +2.62 [1.32, 4.00] |
| ALFWorld success | 504 | 66.01 | 66.89 | 67.81 | +0.92 [0.60, 1.27] |
| SGD exact call | 520 | 56.74 | 57.44 | 58.43 | +0.99 [0.76, 1.21] |

Each entry gives percent success averaged over 256 disjoint traffic schedules per order. A request is assessed once per schedule, with one release drawn uniformly among eligible releases and one phase chosen by fair coin. All decisions in a dialogue arrive as a unit. Dialogue states are recorded histories. We measure whole calls on them, with no simulation of user replies. Each game uses one generated plan and a fixed controller. Every policy receives the same integer quota at each release, rounded down. All learners receive the same draws. Intervals use 10,000 paired resamples by API within introduction batch, room or dialogue within service. These condition on the schedules, fitted models and curricula. The policy ordering holds for all three household and all five dialogue orders by point estimate. The five SGD orders share calls. Training orders and simulated arrival schedules do not multiply the number of independent tasks.

### Two reasons to temper a method claim

1. Identical display budgets do not imply identical search budgets. Early random scheduling looks up examples for 24.50–24.86% of decisions, while ranking by recency requires 49.88–50.40%. On the [earlier tool workload](840_results.md) recency had an uncertain advantage over a similarity ranking that also requires a lookup. The new comparison isolates the value of searching and using the timestamp together. A proportional policy can run using reservations and no access to future inputs. The experiment assumes known total request counts per release and a batch of inputs at each phase.
2. Rehearsal changes which interventions work. In SGD, an assisted specialist gets 61.51% with universal display but only 14.94% under early scheduling with recency, with a **negative** difference of 0.61 points from early random priority. The mixed agent reaches 58.43%. In ALFWorld, rehearsing entirely without help and then spending the quarter allowance with the recency rule gets **70.34%**, ahead of the mixed agent's 67.81%. At 1B in STE, recency gives an uncertain +1.06 [−0.11, 2.26] points for the mixed model. A claim that every learner should follow the same scheduling rule would contradict these data.

### Checks

[CPU 7859857](../logs/ed-traffic874-7859857.log) sealed all nine dispatch plans after verifying integer rounding, empty and full phase edge cases, correlated arrivals and invariance to changing the later batch's recencies. [CPU 7859887](../logs/ed-pay875-7859887.log) passed constant, planted positive, reverse-recency and unequal-group checks before reading the signed score tables. The scorer also compares the vectorized result with direct indexing for the first and last streams. It checks roster identities and reproduces the recorded recency fields where available. It verifies direct-only and always-assisted counterfactuals. No independent deployment or official labels were used.
