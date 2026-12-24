# 1210 · A different first choice can speed completion yet cost a win

24 December 2026 UTC. [Plan](1210_pre.md) · [Outcome arrays](../results/program/1210/first.json) · [Paired choices](1206_first.md) · [Fitting design](1198_first.md). Development evidence, one Qwen3-8B seed, visible replay, first hashed alternative, OLMo 3 7B collector.

## What changed

Replace the helper's suggestion once at an identical state, then immediately restore the original helper. In ALFWorld this is the first decision. In WebShop the search is standardized and counts as one step. The recommendation concerns a product on that page. We use all 212 household games and the 383 of 384 orders that have an offer. The alternative is a feasible option picked without the outcome. It can be good. The same checked adapter is used in both trajectories. If the agent takes the same action under both prompts, we reuse the exact remaining actions and require the same states and rewards.

| Task | Collector | Different action | Genuine wins | Alternative wins | Wins lost / gained | Genuine minus alternative, points |
|---|---|---:|---:|---:|---:|---:|
| ALFWorld | Assisted | 212/212 | 179 | 189 | 8 / 18 | −4.72 [−9.22, −0.50] |
| ALFWorld | Solo | 46/212 | 123 | 119 | 6 / 2 | +1.89 [−0.00, 4.17] |
| WebShop | Assisted | 383/383 | 103 | 84 | 29 / 10 | +4.96 [1.68, 8.33] |
| WebShop | Solo | 48/383 | 142 | 138 | 7 / 3 | +1.04 [−0.52, 2.75] |

The prediction about actions holds. The prediction about final success has opposite answers. Assisted minus solo collection increases the cost of substitution by 3.92 points [0.26, 7.67] on WebShop and **reduces** it by 6.60 [2.17, 11.33] on ALFWorld. In the assisted ALFWorld student, the genuine suggestion still gives 8.96 points [4.29, 13.90] more wins within ten actions. The alternative gains late completions. A metric that counts only the first ten actions reverses the full-horizon comparison. This does not identify which first action was optimal or prove that recovery explains every preserved success.

These 10,000-draw intervals resample paired rooms or query groups. They condition on one fit, the fixed training logs and one substitute per task. Use the second alternative and the [within-fit intervention](1207_pre.md) to assess stability. Full shopping scores with free search concern a different deployment.

## Verification

GPU and CPU pairs in bx217, bx218 and bx219. The first analysis (7937199) correctly stopped on an overstrict equality check. A fixed product click can match one suggestion but not the other. We now subtract just that first match indicator from the match count before comparing unchanged-action trajectories. All other fields must agree, including successes and rewards. The original simulation, fitting, eligibility and endpoint data were untouched. Job 7938213 verified the result with the [corrected analysis](../src/report1210.py).
