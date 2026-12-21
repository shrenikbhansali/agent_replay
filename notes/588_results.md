# The prospective selector changes decisions without improving them

20 December 2026 • [Primary contrast](582_pre.md) · [History check](582_results.md) · [Prespecified prediction](587_pre.md) · [Analysis](../src/source588.py) · [7B verification](../results/program/588/olmo7/7848208/verified.json) · [1B verification](../results/program/588/olmo1/7848209/verified.json)

**Decision.** Stop using the remaining fraction of decisions as the selector in the main proposal. It has negligible benefit at both scales. The dependent training path is a stronger fixed choice at 7B. An external controller can save calls even when it does not change success. Preserve this as a diagnostic. A prospective intervention on practice still has to justify its value.

## Changing the source of one component

Each of eight independently initialized bundles supplies 28 harder target layouts and 36 complementary layouts. The same layouts are scored under all 27 combinations. These are training-source BabyAI layouts with curricula inspired by [AgentCL](https://arxiv.org/pdf/2606.02461). This is a separate mechanism experiment. The letters denote the source for adapter training, bounded executable rules and retrieved memory respectively. D is the simpler dependent stream, C a curriculum of equal length drawn from conventional tasks with target families excluded, and 0 the unchanged instruction model or an absent external component. Training consumes uniform samples from the hand policy's successful demonstrations.

| Target performance | OLMo 2 7B | OLMo 2 1B |
|---|---:|---:|
| No learning, 000 | 41 / 224 | 6 / 224 |
| Only external state, 0DD | 66 | 54 |
| Weights only, D00 vs C00 | 108 vs 99 | 106 vs 101 |
| D rules and memory, DDD vs CDD | 108 vs 95 | 107 vs 106 |
| Homogeneous CCC | 100 | 111 |
| Authored policy, hash control | 145, 68 | 145, 68 |
| D00 minus C00, points | +4.02 [−2.23, 9.38] | +2.23 [−4.02, 7.14] |
| DDD minus CDD, points | +5.80 [1.34, 9.82] | +0.45 [−3.57, 4.46] |
| **Change between these contrasts** | **+1.79 [−4.91, 8.04]** | **−1.79 [−5.36, 2.68]** |
| DDD minus CCC, points | +3.57 [−2.23, 8.48] | −1.79 [−5.80, 1.79] |

The primary 7B change has the opposite sign from the hypothesis of substitution. It is imprecise. With only D rules or only D memory, each estimate is +0.45 points. The respective 95% intervals are [−4.02, 5.36] and [−5.80, 7.14]. Removing the 36 literal instruction matches leaves 188 target layouts with an estimated joint change of +3.19 [−4.95, 10.61]. On the 288 complementary layouts the change is +0.69 [−2.08, 3.47]. [7B contrasts](../results/program/588/olmo7/7848208/contrasts.csv) · [1B contrasts](../results/program/588/olmo1/7848209/contrasts.csv).

DDD compared with D00 at 7B yields the same number of successes, 2.31 fewer model queries per layout [1.63, 3.13] and 566 fewer prompt tokens [380, 774]. At 1B it saves 2.20 calls [1.28, 3.08] and 505 prompt tokens [294, 708]. At 7B the hand policy exceeds DDD by 16.52 points [12.95, 19.64] and wins the comparison in every bundle.

## Choosing an already trained adapter

The [7B decision test](../results/program/588/olmo7/7848208/comparison.csv) averages the eight external settings that use at least one nonempty source assignment. The rule and memory components can still abstain. Predictions were fixed before outcomes. On 1,792 paired layout and setting combinations, conditioning the text selector on anticipated remaining model work changes 116 choices. Only 12 changes help and 11 harm. This is **+0.06 points [−0.78, 1.06]** or one net win. On the 188 distinct-text targets the change is +0.20 [−0.80, 1.39]. The [1B replication](../results/program/588/olmo1/7848209/comparison.csv) has six gains and seven losses and a mean difference of −0.06 [−0.50, 0.33]. Empty external state leaves both selectors identical as required.

| Average success on target layouts | Conditioned | Text only | Always D | Always C | Matched random | Hindsight per layout |
|---|---:|---:|---:|---:|---:|---:|
| [7B](../results/program/588/olmo7/7848208/routing.csv) | 46.43 | 46.37 | 48.83 | 43.86 | 46.74 | 54.41 |
| [1B](../results/program/588/olmo1/7848209/routing.csv) | 47.49 | 47.54 | 47.99 | 47.60 | 47.90 | 54.30 |

Always D has the highest mean among the two fixed 7B choices for each setting. The conditioned selector trails it by 2.40 points [0.45, 5.08]. The 7B gap to an outcome-informed per-layout oracle includes information the policy can never see. Neither the [forecasts nor the 7B outcomes](../results/program/588/olmo7/7848208/rank.csv) have a strict family-level reversal between 00 and DD.

## Variation across source bundles

| Net wins in bundle order 0 through 7 | 7B | 1B |
|---|---|---|
| D00 minus C00 out of 28 | 0, 4, −1, 3, 2, 2, 3, −4 | 1, 2, −3, 2, −3, 2, 2, 2 |
| DDD minus CDD out of 28 | −1, 3, 2, −1, 3, 4, 2, 1 | −1, 0, 0, 1, −3, 3, 0, 1 |
| Change in the D advantage | −1, −1, 3, −4, 1, 2, −1, 5 | −2, −2, 3, −1, 0, 1, −2, −1 |
| Conditioned minus text over 8 × 28 | −1, 0, 6, −2, 4, −1, −3, −2 | 2, 0, −3, 0, 0, −1, 0, 1 |

Intervals use 10,000 resamples of the eight paired bundles. Leaving out one family at a time moves the primary 7B history interaction between +0.52 and +2.60 points and the selector contrast between −0.20 and +0.26 points. Training either adapter on different successes or exposing one of the mixed systems to both histories can change its information budget. This design addresses source effects and an inference decision. A later comparison of learning rules requires allocating the actual updates prospectively.

Both first analysis jobs stopped during the configuration check, before any returns were read by the analysis. The configuration builder derives the seed. The [initial code](../logs/source588_pre_config_check.py) also passed it as an extra argument. Removing that extra argument while retaining the equality check on the entire receipt fixed it. Jobs 7849588 and 7849589 verified all nine groups per model, all 512 layouts per combination and the 27 assignments before computing any effects.
