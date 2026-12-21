# Controlling the default cannot recover every response

[Protocol](191_offsets_pre.md) · [code](../src/cl_offset_oracle.py) · [1B](../results/cl/offset_oracle_olmo1_reopen_contract/pooled.csv) · [7B](../results/cl/offset_oracle_olmo7_reopen_contract/pooled.csv). CPU 7786531 verified 100 LP solutions independently against cycle means, constructed the optimal offsets, checked the model lineage, and evaluated the prespecified checkpoints. This is a diagnostic on fixed outputs. A condition imposed on output logits is more restrictive than a general intervention in representations. [Palit et al.](https://arxiv.org/abs/2610.08718) make a different, mechanistic claim.

## An upper bound even with labels

Give a calibration oracle the actual desired menu responses. Permit one arbitrary real-valued shift per output action, changing freely across requests and agents. Shifts are constant over all 81 menus of a given request. The smallest cycle mean of the three-action contrast graph gives the optimal achievable worst-case margin. Positive margin is necessary and sufficient for exact success, even with deterministic lowest-index tie breaking. This is the classical difference-constraints criterion. Cost per request is the initial pass over scores plus enumeration of five simple cycles.

|OLMo 2|Stage|Greedy|Centered|Oracle|Three scores|Three scores alone|Oracle alone|
|---|---|---:|---:|---:|---:|---:|---:|
|1B|Warm|75.94|78.84|85.09|90.07|5.11|0.13|
|1B|Damaged|1.40|25.72|32.88|61.56|28.87|0.20|
|1B|Strict damaged|0|27.38|34.96|65.58|31.17|0.54|
|1B|Nondefault|45.77|55.76|63.31|78.26|14.97|0.03|
|7B|Warm|85.90|86.46|89.81|92.02|2.44|0.23|
|7B|Damaged|3.35|41.08|49.90|72.66|22.85|0.10|
|7B|Strict damaged|0|40.20|48.69|75.33|26.88|0.25|
|7B|Nondefault|39.78|45.54|62.40|78.97|16.57|0.00|

Rates in percent across requests and histories. Centered subtracts each action's average logit across the 81 inputs. Last two columns partition the disagreements on the same inputs. The oracle is allowed labels unavailable to the learner and uses 81 observations. The three-score fit predicts one entry and delegates to the menu. The distinction is between two execution rules for exact success and need not hold for average single-decision error. The oracle closes 31.9% and 48.2% of the gap to perfect execution at 1B and 7B. The damaged advantage of three scores on impossible cases appears in all three splits (33.20, 25.00, 28.42 at 1B and 24.61, 17.38, 26.56 at 7B).

## A large shared shift can coexist with impossible corrections

Remove the arbitrary action mean at every prompt. Fit a menu-invariant vector to the change in the remaining logits. A global vector per model explains 15.48% of the squared change at 1B and 11.12% at 7B. Fitting one vector per current blank prediction explains 65.79% and 56.06%. Fitting one per request explains 76.14% and 63.83%. Equal agent weight. The latter is a large fraction even though it leaves many decisive errors.

Of all damaged cases (3,072 history–requests per size), 22.07% at 1B and 14.42% at 7B could not be corrected by any such additive shift yet [Nondefault](182_results.md) restores all their decisions. On strict cases these rates are 30.74 and 21.16%. For [Anchor, Marginal, Sequence](186_results.md) the unconditional pairs are respectively 27.02 and 21.71%, 31.12 and 23.37%, 44.08 and 26.43%. These are overlaps of events on individual cases, avoiding any inference from comparing two marginal success rates. On these cases practice must have changed a menu-dependent component of the final decision function. No claim of a particular internal circuit or a universal limit on calibration.
