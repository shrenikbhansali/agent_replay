# Disjoint clients and executable calls

16 December. [Plan](197_calls_pre.md) · [audit](197_audit.md) · [unexpected scope of trainable layers](207_projection_pre.md). The comparison here uses rank-eight **attention-only** updates to OLMo 2 Instruct throughout. We inadvertently used a helper that called this setting “all”. The [seven-projection replication](207_projection_pre.md) is the design originally intended. We preserve both. All six seeds in order are 101, 137, 173, 191, 227, 257. Both histories are averaged per seed. Pilot results from seed 101 were inspected. CPU 7789094 and 7789186 checked all 168 fits and 215,040 full calls for returning customers, in addition to other cohorts and probes.

Percent of previously unseen requests for returning customers on which the assistant independently generated a valid, complete and exactly correct tool call. Rows use eight requests per customer and service without explicit preferences, then four with all preferences explicit. All unlabeled recommendations here are simulated. The four original schemas and source language come from [APOLLO](https://aclanthology.org/2026.findings-acl.1676/). This is an adaptation.

| Checkpoint | 1B | 7B | Both histories correct 1B | Both correct 7B | Explicit 1B | Explicit 7B |
|---|---:|---:|---:|---:|---:|---:|
| Initial |99.41|99.79|98.83|99.58|99.95|99.84|
| Steady |59.60|76.05|37.37|59.09|100|100|
| Shuffle |23.96|26.60|4.56|5.49|100|100|
| Familiar |44.49|52.62|20.00|26.20|100|100|
| Permuted |21.35|21.33|2.99|3.36|100|100|
| Fresh |13.40|22.80|3.15|5.86|75.99|83.59|
| Randomized |16.82|15.60|4.64|0.13|92.27|98.28|

The initial assignments differ for every customer in every service. Subsequent updates for those histories have identical data. For 7B all six within-seed gains from stable names in the second phase are positive, by 38.59 to 54.69 points over shuffling. Steady is still below Initial. In the third phase without access to those original customers, stable names on familiar tools help in every seed at both sizes. The practice cohorts themselves are learned to 99.45% or higher accuracy in every stable condition on average. This does not settle whether the role of the identifier matters when the competing task is just as learnable. See [210](210_source_pre.md).

| Contrast, percentage points | 101 | 137 | 173 | 191 | 227 | 257 |
|---|---:|---:|---:|---:|---:|---:|
| 7B Familiar minus Shuffle |21.48|17.03|33.83|28.05|27.42|28.28|
| 7B Familiar minus Permuted |25.55|30.23|37.89|35.63|28.12|30.31|
| 7B Fresh minus Shuffle |−9.61|−14.06|9.45|−13.28|3.67|1.02|
| 7B Fresh minus Randomized |1.48|0.31|17.34|0.31|10.86|12.89|
| 1B Familiar minus Shuffle |5.16|21.80|20.39|13.36|30.70|31.80|
| 1B Familiar minus Permuted |17.42|17.34|16.33|21.48|33.67|32.58|
| 1B Fresh minus Shuffle |−17.58|−1.64|−10.62|−13.83|−5.08|−14.61|
| 1B Fresh minus Randomized |−3.98|5.23|−5.70|−1.25|−6.80|−8.05|

The forecast concerning entirely new tools failed. At 7B the 7.20-point advantage over its control coexists with −3.80 relative to no practice and a 16.41-point loss on explicit instructions. On implicit inputs only 50.57% of its calls pass validation. Explicitly rendering from centered scores with a known public resource gets 51.35% at Fresh vs 55.73% at Shuffle. An intervention affecting the ability to render the call can depress free generation independently of which defaults the current parameters indicate.

## When two different histories became behaviorally identical

Select paired implicit calls for which both histories originally succeeded and both now produced the same valid call after Shuffle. This involves 2,032 requests across 414 (seed, person, service) groups at 7B, 1,846 across 388 at 1B. Score pooled requests as a descriptive check. At 7B mean accuracy on these changes from 21.48% to 51.06% after Familiar, and both calls are right in 24.02% vs 2.61% after Permuted. At 1B the analogous accuracy changes from 19.64% to 43.07%, both right 18.69% vs 4.01%. This rules out a renderer using no history information for the cases with both right when the same decision function is used on both identical inputs. We have not restricted all possible queries to agree across the two states.

[7B raw summaries](../results/cl/calls_olmo7/calls_mean.csv) · [paired contrasts](../results/cl/calls_olmo7/calls_diff.csv) · [strict subset](../results/cl/calls_olmo7/paired_mean.csv) · [1B](../results/cl/calls_olmo1/calls_mean.csv) · [paired contrasts](../results/cl/calls_olmo1/calls_diff.csv) · [strict subset](../results/cl/calls_olmo1/paired_mean.csv). [Offline interactive case browser](../demo/memory.html) produced by CPU 7789534 and checked on all 40,320 execution paths by CPU 7789540. Shared text, individual settings and pseudonyms are simulated. No action is sent anywhere.
