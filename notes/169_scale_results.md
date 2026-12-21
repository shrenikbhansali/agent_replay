# Which initial agents actually learned the convention?

[Design](169_alias_scale_pre.md), [1B development](165_full_results.md) and [feedback analysis](175_1B.md). 16 December 01:30 UTC. The Unrelated replication uses the same requests, answer order and history permutation as 165 for OLMo 2 7B (CPU 7779339, secondary 7779984, early split 7779712) and SmolLM2 1.7B (7779449 and 7780113). There are 24 fits and 3,072 changing request–history cases per date for each model. The policies were applied to one agent at a time. The oracle uses the population to give an exact upper bound to an agent given all 81 choices in the specified order, for the same request. A new prompt or a different request requires a different bound.

|Model, date|Ordinary|One assignment|All 81|Always default|3 scores|4 isolated|81 scores|
|---|---:|---:|---:|---:|---:|---:|---:|
|OLMo 2 1B initial|97.43|92.35|75.94|0.16|90.07|90.40|90.66|
|OLMo 2 1B later|97.75|36.77|1.40|85.16|61.56|64.00|68.78|
|OLMo 2 7B initial|97.62|94.40|85.90|0.00|92.02|92.02|92.06|
|OLMo 2 7B later|98.08|38.73|3.35|81.25|72.66|75.75|77.21|
|SmolLM2 1.7B initial|96.32|57.58|0.81|0.13|35.48|34.83|37.30|
|SmolLM2 1.7B later|96.45|33.46|0|93.10|24.84|25.91|25.62|

These are percentages on affected services, three equal splits. On unchanged services 7B exact all-81 rises from 88.93 to 94.66 and three-score identification from 94.63 to 97.30. SmolLM2 on unchanged services goes from 0.39 to 44.60 and 32.39 to 77.31 respectively. On affected services SmolLM2 never acquired most of the rule and has no group with all four histories initially successful. It misses the forecasts on acquisition and recovery. Its after-update recovery is below the ideal decision bound on each split (26.46 vs 28.91, 24.41 vs 28.03 and 23.63 vs 33.50). No general claim of enhanced recovery, even less of forgetting, for this setting. Studies [177](177_duration_pre.md) and [178](178_transfer_pre.md) test acquisition and possible positive transfer separately.

At 7B all initial predictions are met. After Unrelated, 2,232 of 3,072 entries recovered by three queries versus 1,309 under the decision bound. The split-wise numbers are 70.80 vs 45.31, 80.66 vs 48.63 and 66.50 vs 33.89. For one random future menu, 81.77 versus 68.18. With a truthful binary question the ideal limit rises to 66.70 for the entry and 80.69 for one menu. The strict group contains 306 request–split pairs with all four histories initially successful and now choosing only their new default. Here the fit recovers 922 of 1,224 entries (75.33%), while the ideal decision bound is 25% and a bit lifts it to 50%. All 549 initially acquired cases taken together give 78.46% vs 40.30% and 64.71%. At 7B too, four single-entry probes improve on the three-score inverse. Neither inverse optimality for actual models nor broad access claims follow.

[7B source](../results/cl/alias_olmo7_other/signatures.csv), [1.7B source](../results/cl/alias_smol17_other/signatures.csv), [7B pooled comparisons](../results/cl/feedback_olmo7/pooled.csv), [1.7B pooled comparisons](../results/cl/feedback_smol17/pooled.csv). The detailed rates, costs and per-agent outputs are next to the signature files.
