# Scaling and replication of the local rule contrast

20 December 2026, 03:52 UTC. Initial 469 7B D, M, X, B scores are known. D solves both implicit versions of a pair on 33.3% of cases versus zero for M. Both 466 7B controlled scores and all 469 scores at other sizes are unknown. Use the same [procedure](469_pre.md) and [inputs](../results/program/469/inputs.json) with the historical OLMo-2 1B adapters and base and the 466 Zephyr 7B D/M adapters and base on all three draws. Zephyr will omit X unless useful, because random-context training is diagnostic for the first two sizes. No tuning on confirmation tasks.

The small model or another architecture may be unable to apply a new rule at all. Compare D/M differences in solving both implicit variants, average accuracy, validity, E changes and the accuracy cost of conflicting demonstrations. Preserve denominators and report training draws separately. Estimate across patterns conditional on the four fixed schemas. These are dependent replications on the same authored requests. A different pretraining lineage is a model replication. Another environment and natural tasks are still required to claim generality.

