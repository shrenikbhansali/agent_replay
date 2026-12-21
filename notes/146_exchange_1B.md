# How much can a common action preference explain?

15 December 22:12 UTC. 7777055, CPU only. [Protocol](146_exchange_pre.md). Two initial split pilots CPU 7776008 and 7776014. The former stopped at reporting due to an import collision. Full study 144 inputs, no further training. [Prediction of unobserved assignments](../results/cl/exchange_olmo1/fit_means.csv), [swaps](../results/cl/exchange_olmo1/effects_means.csv), [margins](../results/cl/exchange_olmo1/margins_means.csv).

On actual and rotated live assignments excluded from fitting, action agreement from a constant plus one strength per key fitted on nine other assignments reaches 98.16/98.12% on Unrelated and 98.05/97.70% on Blank, CLINC/BANKING. Relative to the constant alone it explains 94.82/92.02 and 95.88/95.48% of residual energy, respectively. Unrelated agreement from the constant by itself is already 78.0/82.6%. No claim that a reader computes these factors internally.

| Change | Initial F | Gain | Gain swapping mean only | Gain swapping residual only | Mean contribution | Residual contribution |
|---|---:|---:|---:|---:|---:|---:|
| CLINC unrelated to blank |48.34|30.83|13.51|16.28|14.03|16.80|
| BANKING unrelated to blank |37.89|44.37|14.75|26.66|16.23|28.14|
| CLINC earliest to latest |70.86|24.29|12.52|12.99|11.91|12.38|
| BANKING earliest to latest |64.03|26.99|13.77|15.72|12.52|14.47|

Contributions average over replacing each component first and last. This arithmetic uses like-for-like prompts. A swap operates on observed scores from trained histories. It requires a second checkpoint and is neither a deployable method nor a causal intervention on hidden layers. Mean alone accounts for 43.8%/33.2% of the gap when installed first. Only the first meets 40%. The expectation that mean contributes more than half fails in both. Both timing forecasts on contributions pass. Distinguish the loss of influence of a correct key from complete disappearance of information about the key. See 155–159 for the exhaustive finite comparison.
