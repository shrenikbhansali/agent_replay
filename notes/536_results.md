# The same memory can repair one agent and disrupt another

20 December 2026 · [Rollout plan](536_pre.md) · [Practice](535_results.md) · [Primary contrast](538_results.md) · [Three-way analysis](../results/program/538/olmo7/bank1/UR_PMHB_all/comparisons.csv) · [Paired path evidence](../results/program/539/olmo7/bank1/PMHB_all/summary.csv).

Each row uses one trained OLMo 2 Instruct 7B adapter. It plays the same held-out development games, conditioned on its own action sequence. U practices a uniform sample. R practices decisions for which an earlier cross-fitted procedure abstained. Memory M gives two earlier demonstrations as whole goal and command histories when they fit. H executes a high-agreement rule before calling the model. B combines execution and demonstrations on the remaining steps. P calls the model unaided. [Per-cell details](../results/program/538/olmo7/bank1/UR_PMHB_all/means.csv) include costs and scored subgroups.

| Domain | Practice | P | M | H | B | Original controller |
|---|---|---:|---:|---:|---:|---:|
| ALFWorld, 120 | U | 101 | 83 | 99 | 92 | 117 |
| | R | 23 | 21 | 95 | 95 | 117 |
| BabyAI, 336 | U | 203 | 192 | 207 | 197 | 192 |
| | R | 206 | 200 | 210 | 204 | 192 |
| WebShop, 384 | U | 77 | 52 | 119 | 106 | 152 |
| | R | 0 | 38 | 129 | 115 | 152 |

## Paired differences

Give each of the three domains equal weight. For fixed practice U, adding these examples to the unaided model costs 8.26 success points [95% interval −11.91, −4.79]. When the procedure executes, it costs 4.06 [−7.72, −0.72]. For R, the corresponding effects are +2.15 [−1.41, 5.60] and −1.81 [−4.71, 1.04]. The best supported overall benefit for U was turning the procedure on without demonstrations, +3.49 points [1.45, 5.47]. It remained 6.38 points below the hand controller [−9.61, −3.47].

Our planned interaction measures whether **the advantage of changing the practice allocation increases when the procedure executes**. At fixed memory, subtract R minus U when the agent chooses every action from R minus U when the procedure acts. Without examples this is +28.11 points [24.09, 31.85]. With examples it is +19.95 [15.68, 24.04]. The three-way contrast is −8.15 points [−12.09, −4.03]. It decomposes into −7.50 in ALFWorld, −0.30 in BabyAI and −16.67 in WebShop. Intervals use [538](538_pre.md) and are conditional on the fitted models and history.

In the shopping game, with no executable helper, memory makes a valid search the first different command in 383 cases where R alone produced an invalid action. Those 383 histories contain every one of the 38 additional successes. This recovers some basic interface behavior. The model still fails most requests. It is also more expensive than using the procedure. With execution the R model wins 115 games when examples are present versus 129 when they are absent.

With both execution and demonstrations on, R beats U by 2.31 points [−0.64, 5.27] and trails the original controllers by 8.13 [−11.72, −4.64]. Thus the three-way dependence does not establish an advantage for the complete system. Memory formatting, learned use of examples, and changes in the action interfaces all matter. The next screen [retrieves a single decision](543_results.md) for [structured execution](544_pre.md). The [changing coverage check](545_results.md) separates a full shutdown of assistance from the typical effect of a new block of history.

## Limits

These 6,720 runs correspond to 840 distinct games and eight decisions about how to train or deploy. Do not treat the arms as different tasks or initializations. At this stage collection is external and policy training occurs once. These are developmental interventions, unsuitable for ranking against published test scores.
