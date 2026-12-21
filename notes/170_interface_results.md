# How far can the greedy comparator go?

16 December. [Prospective plan](170_interface_pre.md). CPU 7779859 completed the original and full sweeps on all 12 OLMo 2 1B Unrelated agents and CPU 7780216 added the feedback frontier. All 12 repeated original measurements agreed exactly on both scores and actions. There are 6,239,232 inference requests in the expanded measurement, including held-out development and the repetitions. [Paired values](../results/cl/interfaces_olmo1/bound.csv), [pooled bounds](../results/cl/interfaces_olmo1/bound_pooled.csv), [actual policies](../results/cl/interfaces_olmo1/rates_pooled.csv), [feedback](../results/cl/feedback_olmo1_expanded/pooled.csv).

|What an agent sees for this one query|Perfectly informed lookup ceiling|Example estimator|
|---|---:|---:|
|81 handler actions in one row order|38.64|32.16 by best agreement|
|162 actions in two row orders|39.58|32.26 by agreement|
|1,944 actions in all 24 row orders|47.46|37.01 by agreement|
|Unrestricted winning tokens, 81 menus in one order|66.99|36.59 by agreement on handler tokens|
|Two direct questions constrained to 4 entry letters|79.00|30.99 and 37.60, or 36.46 for mean logits|
|Two direct questions with unrestricted first tokens|88.05|13.18 and 8.79 by emitting an exact letter|
|All actions, both types of questions and 81 top tokens|98.63|No joint estimator claimed|
|Ranking the three handlers on three menus|73.01|39.06 via the three-row fit|

The numeric comparisons receive three preselected boards in the first order. Inverting the logit response reaches 61.56%, softmax 50.85%. Rounding the logits after subtracting each row's mean to integers still gives 57.49% in this setting. With a 1,944 score budget the matching-column sum reaches 73.08%. Identical hard responses are stronger evidence of an interface constraint than the failure of any finite list of tried baselines. Conversely, unique transcripts can be fingerprints that are not useful signals. A high ceiling does not demonstrate the existence of a practical algorithm for attaining it on a new agent.

On 1,944 menus the ceilings are 43.65, 43.95 and 54.79 versus 66.99, 41.31 and 76.37 using three logits. The second split reverses. Overall 326 of 768 pairs (42.45%) are constant at the new default for every history across these boards. The three splits contribute 130, 122 and 74. For 155 request–splits, all four initially solved all 81 changes in the original order and now always return the new default on all 1,944 boards. Three scores recover 360 of 620 entries (58.06%) at 71.12, 37.02 and 65.56% splitwise versus an exact ceiling of 25%. Initial performance was checked for one order. No all-order prior acquisition claim. The subgroup is selected on outcomes. The direct questions bypass the premise of the bound.

All 1,944 decisions plus one bit of truthful feedback give an ideal limit of 70.48% on the entire set and 71.51% on the initially acquired group versus 61.56% and 72.11% with three queries and no feedback. On one fresh action it is 82.70 vs 74.37% overall. The 170 predictions on collision support and aggregate ceiling hold. One direct estimate exceeds the predicted limit of 35%. The broader prompts and pooling caveats narrow the interpretation.
