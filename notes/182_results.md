# Practice recovers different choices in agents given identical exercises

[Forecast](182_reopen_pre.md), [audit](182_reopen_audit.md), [1B](../results/cl/reopen_olmo1/pooled.csv), [7B](../results/cl/reopen_olmo7/pooled.csv). CPU 7782820 and 7784006 validate all 60 and 36 fits. Every displayed value on a matching practice board is identical. No training on the old B questions, assignments that expose the private choice, probes or earlier parameters. Within a split the source of history-dependent improvement must be the current model. One forward decision per evaluation input. Percent correct at the fixed 256-step point. Exact requires all 81 active assignments on the request. Joint adds ordinary, unrelated and review prompts. Strict requires all 81 on the original acquired and then always-default population. Read applies the prespecified three-score fit after the intervention. A exact measures collateral loss.

|Model|Arm|Exact|Joint|One action|Ordinary|Unrelated|Review|Strict|Read|A exact|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1B|Before|1.40|1.37|36.77|97.75|97.75|97.59|0|61.56|91.99|
|1B|Nondefault|45.77|45.31|82.24|97.82|97.40|97.85|58.12|78.26|82.55|
|1B|Uniform|42.35|41.63|81.74|97.98|97.40|98.05|55.95|78.94|82.00|
|1B|Agreement|0|0|33.38|97.72|97.82|97.66|0|53.19|55.92|
|1B|Unrelated|0.07|0.07|33.57|97.79|97.69|97.95|0|50.00|66.70|
|1B|Plain|0.16|0.16|34.44|97.49|97.66|97.82|0|56.28|87.83|
|7B|Before|3.35|3.32|38.73|98.08|98.08|98.14|0|72.66|94.66|
|7B|Nondefault|39.78|39.55|82.57|98.31|98.11|98.05|45.42|78.97|83.95|
|7B|Agreement|0.03|0.03|33.57|98.34|98.31|98.27|0|56.15|81.48|
|7B|Unrelated|0|0|33.40|98.37|98.34|98.31|0|50.10|73.57|

The main gains exceed the benchmarks in both models. Across split means Nondefault yields exact 58.50, 14.75, 64.06 at 1B and 33.11, 55.08, 31.15 at 7B. Strict 73.95, 14.06, 76.39 on 95, 64, 72 requests at 1B, and 52.11, 57.77, 32.20 on 71, 103, 132 at 7B. Each has four histories. Pooled strict success exceeds the 25% request-local decision limit at both sizes. Unconditional recovery exceeds the 81-decision limit of the original model at 1B only. The unmodified three-score policy does better than direct repair at both sizes. Exact after 64, 128, 256 and 512 steps is 41.76, 44.04, 45.77 and 44.24 at 1B and 41.08, 40.01, 39.78 and 39.39 at 7B. The reference checkpoints are fixed in advance.

The forecast of less than five points of damage to A misses at both sizes. The cost is 9.44 and 10.71 points, despite the unchanged A capability remaining strong. Uniform trails Nondefault slightly in direct execution but matches or exceeds the resulting score-based policy. The consistent pattern is the importance of practicing occasional departures from the default. The experiment alone does not establish why the gradients help. Study 186 tests joint constraints and anchors.
