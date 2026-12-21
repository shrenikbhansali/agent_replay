# More history makes the interaction stronger than the decision

20 December 2026 • [Design](644_pre.md) · [Earlier results](631_results.md) · [7B](../results/program/645/olmo7/7850303/syntax/fixed/96/32/outcomes.csv) · [1B](../results/program/645/olmo1/7850304/syntax/fixed/96/32/outcomes.csv)

Take 32 demonstrations each of A (placing two objects) and B (lamp use). In each long run the 96 selected new action positions are distinct before the shared second pass. Keep the original 32 older positions. Hold fixed the early request translator and vary retrieval depth by date, either stopping the archive at eight arrivals per queue or using all 32 arrivals per queue. Each run uses the same development requests and one training order.

## Incoming wins out of 40

Install A or B alongside the early routines, with equal probability. The table gives wins for each practice choice under each installation. The interaction subtracts the advantage of practicing A over B under installation A from that same advantage under B. The policy practices the missing routine. The final column compares its expected wins with a half-and-half update, expressed in percentage points. Brackets are paired room-bootstrap intervals for the main 96-position comparisons. These intervals omit variation across streams and optimizer seeds.

| Size | New positions | Archive | A installed, practice A / B / mix | B installed, practice A / B / mix | Interaction in points | Policy over mix in points |
|---|---:|---:|---|---|---:|---:|
| 7B | 96 | 32 | 15 / 24 / 23 | 27 / 16 / 23 | +50.0 [36.6, 63.3] | +6.25 [1.9, 12.2] |
| 7B | 96 | 8 | 12 / 19 / 19 | 21 / 10 / 16 | +45.0 | +6.25 |
| 7B | 24 | 32 | 15 / 25 / 24 | 25 / 21 / 22 | +35.0 | +5.0 |
| 7B | 24 | 8 | 11 / 19 / 19 | 18 / 14 / 16 | +30.0 | +2.5 |
| 1B | 96 | 32 | 10 / 20 / 26 | 24 / 23 / 23 | +27.5 [8.6, 44.2] | −6.25 [−13.5, 1.6] |
| 1B | 96 | 8 | 9 / 15 / 20 | 18 / 18 / 18 | +15.0 | −6.25 |
| 1B | 24 | 32 | 14 / 21 / 21 | 24 / 23 / 25 | +20.0 | −1.25 |
| 1B | 24 | 8 | 13 / 16 / 17 | 18 / 18 / 19 | +7.5 | −2.5 |

## Why the simpler alternatives matter

The 7B interaction at 96/32 comes from 15 and 19 opportunities for primitive action on the two installations. At 1B the respective counts are 22 and 14. With both new routines installed, there are no primitive opportunities and the practice contrast vanishes by construction. The treatments affect which requests reach the primitive model. The interaction therefore has a mechanical component. Every comparison with an execution-only actor should include both success and inference cost.

Across all 120 requests, at 96/32 the 7B policy wins (83 + 87) / 2 = 85 on average against 83 with mixed practice. The direct primitive policy wins 90 with mixed practice and 90 without an update. The all-routines policy wins 82. At 1B the adaptive policy wins (74 + 78) / 2 = 76 against 78 with mixed practice, 88 with direct mixed practice, 76 with no direct update and 75 with all routines. Within the incoming subset alone, direct mixed practice wins 27 and 26 games at the two sizes. Use that as a budgeted control. The evidence warrants measuring residual demand after a change in the harness. It does not establish a successful strategy of always practicing the unavailable skill.

Changing the available history also changes the sampled positions and the fallback population. The comparison with eight-arrival training rules out repeated **positions** as a necessary condition for observing the interaction. It cannot identify why the interaction changed in magnitude. Repeated words, actions and trajectories remain possible.
