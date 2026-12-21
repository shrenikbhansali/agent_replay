# Consistency improves the 1B all-menu metric. The 7B result is negative.

[Plan](186_contract_pre.md), [OLMo 2 1B](../results/cl/reopen_olmo1_contract/pooled.csv), [7B](../results/cl/reopen_olmo7_contract/pooled.csv). CPU 7785688, 7785822 and 7786396 checked 60 and 36 fits and the [1B](../results/cl/reopen_olmo1_contract/route_mean.csv) and [7B](../results/cl/reopen_olmo7_contract/route_mean.csv) routed combinations. Initial attempts 7785003–7785008 stopped at a provenance test before optimization due to two manifests sharing a name. Retried after copying the exact bytes to an unambiguous filename and updating the reference. All elapsed costs count.

Fixed step 256. For each held-out request, exact requires every one of the 81 assignments correct. Full adds blank, unrelated and review. Single averages over assignments. Strict exact requires the [prior population](182_results.md). Stable is exact on rehearsed A, measured on separate test requests. Three scores estimates a single entry after training. The last column joins the repaired live answers with the damaged model's responses to the three fallback conditions using only the public service and mode. A is served entirely by the damaged model in this comparison. These are counterfactual routes on paired predictions.

|OLMo 2|Method|Exact|Full|Single|Strict|Unrelated|Stable|Three scores|Routed full|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1B|Anchor|52.47|51.79|84.99|67.10|97.20|92.61|82.10|51.86|
|1B|Sequence|73.01|57.36|84.59|89.61|79.62|90.59|76.92|72.33|
|1B|Marginal|57.91|55.08|86.85|72.84|94.04|92.45|83.40|57.32|
|1B|Confidence|52.83|39.00|72.03|61.58|76.27|89.88|65.14|52.12|
|1B|No A|55.44|35.74|72.28|60.71|62.92|69.17|58.59|54.43|
|7B|Anchor|56.93|56.61|87.16|64.62|98.05|93.10|83.59|56.67|
|7B|Sequence|56.54|49.87|72.47|66.01|87.27|91.63|58.79|55.86|
|7B|Marginal|60.29|59.47|87.83|68.63|97.43|93.55|84.47|59.93|

Anchor preserves stable services within two points at each scale while gaining 6.70 and 17.15 points over [practice without them](182_results.md). At 1B Sequence beats Marginal in all three splits on exact (+10.84, +32.13, +2.35) but loses 2.26 on single. Gains concentrate on making all answers agree with one rule. It fails the rejection target. Explicit routing largely fixes this loss if the extra adapter and service boundary are available. Blank, unrelated and review are different prompts and the gain cannot be computed from independent averages. The next study [188](188_reject_pre.md) introduces rejection practice inside the learner.

At 7B Sequence vs Marginal is −12.31, −2.15 and +3.22 exact. Single falls 15.36 points, full 9.60 and three-score identification 25.68. The pooled exact decline coexists with a large direct improvement over the damaged model. Consistency alone is not a reliable objective across scales. At either size a cheaper release may keep an executable table if per-task calibration is available. No model or step selection. [190](190_balance_pre.md) compares constraints under exactly fixed inputs without the first 128 updates.
