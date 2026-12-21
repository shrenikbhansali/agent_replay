# First matched control for key identity and position

16 December, seed 101 only. The [seven-projection replications](207_projection_pre.md) are checked by CPUs 7789321 and 7789338. The [matched customer/account tests](210_source_pre.md) are checked by CPUs 7789512 and 7789558. [7B complete baseline](../results/cl/calls_olmo7full_first/calls_mean.csv) · [1B](../results/cl/calls_olmo1full_first/calls_mean.csv) · [7B dual prompt control](../results/cl/sourcekey_olmo7_first/order_mean.csv) · [1B](../results/cl/sourcekey_olmo1_first/order_mean.csv).

| Free implicit calls, % | 1B | 7B |
|---|---:|---:|
| Initial |100|100|
| Steady |82.97|87.42|
| Shuffle |32.89|26.02|
| Familiar |59.92|65.86|
| Permuted |19.14|19.92|
| Fresh |24.77|62.42|
| Randomized |17.81|21.33|

Transfer using disjoint tools is strong in 7B seed 101. In the attention-only series we saw weak or negative effects on the same central comparison. This is the most important outstanding replication. At 1B there is an advantage over the matched control, yet a loss relative to the point before practice.

For each follow-up fit, 20 new users and 20 new accounts share the same name vocabulary. Either key can define a correct call. Every model gets **100%** when the two roles conflict on held-out queries for these new people. They also obtain 100% on fully explicit old calls. In each pair the only systematic change is which name is predictive. Below, all values are unaided correct execution on the first cohort of customers, without a visible account. The first two rows begin at Initial, the last two at Shuffle. Both histories are averaged.

| Update and field shown first | 1B Customer predicts | 1B Account predicts | 7B Customer predicts | 7B Account predicts |
|---|---:|---:|---:|---:|
| Retain, customer first |89.53|57.03|87.42|64.22|
| Retain, account first |83.28|83.83|82.50|88.75|
| Recover, customer first |57.19|20.62|62.27|26.88|
| Recover, account first |46.56|52.97|48.28|40.78|

Both 7B retention and 1B recovery effects change sign with role order. In the retention arms, one assignment based on score probes and an intact public list recovers the entire profile for every original person at both model sizes. In recovery at 7B the matched full-profile scores are 100% vs 42.5% when customer precedes account and 85% vs 95% when account precedes customer. This leaves open whether the model is using a role, position, or features of the full input surrounding the identifier. All six seeds and both histories remain required for the stated interventions. No stopping or changes to the inputs.
