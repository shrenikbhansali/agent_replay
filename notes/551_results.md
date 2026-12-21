# The value of an override changes with the actor

20 December 2026 · [Greedy scoring plan](550_pre.md) · [Cache validation](550_runtime.md) · [Counterfactual plan](551_pre.md) · [Reader matches](../results/program/551/olmo7/bank1/URAF/match.csv) · [Changes](../results/program/551/olmo7/bank1/URAF/changes.csv) · [Pairing](../results/program/551/olmo7/bank1/URAF/paired.csv).

## The diagnostic

Give each OLMo 2 7B Instruct adapter the visible prefix of every successful external T game from 548. Predict the next command greedily with no assistance. Score the exact post-parser command and separately compute whether each content token is the most probable given its teacher prefix. Use the same 9,727 states for each actor. This includes 36 inadmissible demonstration targets. The [subsequent training stream](555_results.md) omits those targets.

| Actor | Exact commands | Valid commands | Disagreements between the two match indicators | Generated tokens |
|---|---:|---:|---:|---:|
| Uniform practice U | 6,581 | 9,605 | 96 | 72,706 |
| Residual practice R | 4,412 | 8,899 | 106 | 67,849 |
| Full supervised A | 7,606 | 9,642 | 67 | 73,611 |
| Frozen F | 2,435 | 7,104 | 158 | 83,770 |

For U and R the token proxy disagrees with the command match decision 202 times in 19,454 cases, about 1.04%. WebShop U has 61 of its 96 disagreements. Format normalization, the stopping token and batching can change exact command identity. Even a reliable match indicator on historical states is insufficient for estimating actual reward.

## Net change in exact command agreement

Apply H (the original learned list) or S (H followed by structured memory on abstentions) to these same states. If they act, replace the actor's command. Count a gain when the intervention produces the demonstration target where the model missed it. Count a loss in the reverse case. Report 100 times the net change divided by all states of this domain. Each cell shows H / S.

| Domain | U | R | A | F |
|---|---:|---:|---:|---:|
| ALFWorld | +1.50 / +1.49 | +29.69 / +29.83 | −1.01 / −1.23 | +25.57 / +26.85 |
| BabyAI | +0.07 / +4.91 | +0.21 / +2.78 | −0.36 / −3.20 | +5.62 / +26.90 |
| WebShop | +24.24 / +26.14 | +53.68 / +55.08 | +8.61 / +9.91 | +67.60 / +72.31 |

An identical external controller can displace a correct action of an actor trained on more data and restore an action for a less practiced one. On the 1,405 grid states, S corrects 108 U commands and costs 39. For A it corrects six and costs 51. This reversal motivates adapting the procedure to the current actor. The reference action is only one way to solve a goal. The [list swap](553_results.md) tests whether the dependence is useful for compilation. The [actual deployment](558_pre.md) is a separate outcome.
