# 1174 · Can the same suggestions be placed differently?

[Design](1174_pre.md) · [Integer program](../src/marginals1174.py) · [Solver report](../results/program/1174/7925489/checked.json) · [Intervention](1175_pre.md).

Yes. Across 222 games and 1,776 practice decisions, each arm shows exactly four hints per game. Both display the same 888 strings, with the same totals at each of the eight practice positions. A match means that the suggested location is the destination of the next action, irrespective of whether that action was classified as a search. The destination in each suggestion remains the empirical helper's actual output at that point.

| Additional margins held equal | More matches | Fewer matches | Difference | Changed slots | Games affected |
|---|---:|---:|---:|---:|---:|
| Exact target and display count per batch | 355 | 355 | 0 | 0 | 0 |
| Every exact target command | 379 | 309 | 70 | 414 | 136 |
| **Verb at each position** | **411** | **296** | **115** | **464** | **158** |
| Verb, summed across positions | 418 | 283 | 135 | 560 | 165 |
| Required margins alone | 422 | 277 | 145 | 464 | 142 |

CPU job 7925489 found optimal solutions for rows two through five. The batch constraint reached the 90-second solver limit with the null assignment. Its bound was below 48 for the penalized objective. The penalty for changing slots cannot exceed 0.178, so this constraint cannot produce the 100 extra matches required in the study plan. It may allow nonzero changes. The selected design matches action verbs at every position. The exact-command alternative was kept for a sensitivity test.

The optimization concerns exposure, not task success. It does not constrain the past histories to be identical among steps with help. For example, a navigation command can be visiting an unexplored place or returning to a known object. The original target strings and order remain identical over the entire training set. This distinction is why we also use the separately controlled [content exchange](1173_results.md).
