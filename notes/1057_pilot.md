# Learning to choose the authorized source from actual approvals

[Design](1057_pre.md) · [Source counts](1056_pilot.md) · [Paired table](../results/program/1057/two.json), CPU 7885626. Development. Both use the full All training panel. Every intervention honors the three pairwise exposure tables. OLMo 3 7B has 2,778 approved calls from 587 requests and 68 movable requests (27 List, 41 Example). Granite has 2,859 approved calls on 700 requests, just five movable (4 List, 1 Example). Granite misses the planned minimum of 12 for a meaningful restricted analysis. Report the small number without changing the subgroup.

The primary preference prediction **fails**. The signed difference in list preference for Recorded minus Exchange is −0.62 points [−1.94, 0.72], +1.44 on OLMo 3 and −2.67 on Granite after orienting by each model's precomputed sign. The simultaneous correctness prediction fares better. On 730 development turns, both source choices are exactly right on 9.66% of turns after Recorded, 14.86% after Exchange and 15.96% after Half. Half minus Recorded is +6.30 [4.88, 7.73], +9.32 and +3.29 individually. Half minus Exchange is +1.10 [0.00, 2.18]. Giving both alternatives positive weight increases support. Exchange preserves the number of positive rows but can credit a prompt with an existing approval. The intervals condition on two fits with the same resampled dialogues.

| Schedule | Both complete calls | Both methods | Both calls after translation | Both with switched instruction wording | Both with earlier instruction | All six |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | 9.66 | 26.10 | 64.45 | 1.16 | 0.21 | 0.00 |
| Exchange | 14.86 | 40.55 | 62.12 | 3.08 | 0.21 | 0.00 |
| Half | 15.96 | 39.38 | 62.19 | 2.88 | 0.34 | 0.14 |

Even the largest gain in choosing names is brittle to how the instruction is delivered. The [controlled three-input construction](1055_pilot.md) has much higher same-wording competence and a similar limit. This experiment does not support a general claim of learning to obey arbitrary client priorities.
