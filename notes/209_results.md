# Can ordinary generated answers guide repair?

16 December 11:29 UTC. [Plan](209_greedy_pre.md) · [score table for 7B](../results/cl/visits/responses_olmo7/scores_mean.csv) · [1B](../results/cl/visits/responses_olmo1/scores_mean.csv) · [uniqueness](../results/cl/visits/responses_olmo7/capacity_mean.csv). CPU 7789911 and 7789913. Six seeds, attention-only, two opposing histories, same 208 visits. Each method is allowed the exact set of 20 anonymous profiles.

| Evidence after Shuffle |7B mistakes|1B mistakes|
|---|---:|---:|
|Best generated JSON, agreement on all fields|1.282|1.339|
|Best generated JSON, field voting|1.027|1.114|
|Extra generations with a forced field|0.700|0.794|
|Most likely legal configuration|1.344|1.363|
|Best legal response after centering|0.304|0.601|
|Borda by legal log score|0.385|0.522|
|Probability mass|0.164|0.427|
|Length-normalized score|0.102|0.272|
|Log score on just one probe per service|0.226|0.448|
|Log score on all four|0.097|0.242|

Original Hard makes more errors than the extended response rule on all six splits at each size. Full scores save over 0.2 on every split relative to Hard. The one-probe mean is within 0.25 of full as predicted. It saves three quarters of the candidate calls. The 320 implicit generations produce 17.50 distinct user signatures on average at 7B and 17.33 at 1B. The 1,600-request expanded bundle distinguishes every customer at both sizes. There is no information-theoretic claim that a hard-response procedure must fail. A better decoder could exist. Greedy generations are much costlier per token than parallel scoring, and the Borda and centered methods need the same scoring interface. Across four checkpoints, 2 histories, 6 seeds, total time in generation was 1,475 s for 7B and 726 s for 1B according to the measured [GPU report](../results/cl/visits/responses_olmo7/cost.csv), excluding startup and adapter loading. The seven-projection study is pending.
