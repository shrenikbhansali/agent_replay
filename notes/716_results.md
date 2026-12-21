# Relative judgments redistribute errors as tools arrive

20 December 2026 • [Plan and notation](714_pre.md) · [Problem setting](705_controls.md) · [Trainer](../src/rect715.py) · [Scorer](../src/rank716.py) · [7B](../results/program/716/7/DJKRUVW/effects.csv) · [1B](../results/program/716/1/DJKRUVW/effects.csv)

**Decision.** Keep the paired rule as a diagnostic of what previous experience can teach about new tools. It does not yet justify the algorithmic claim. A simpler ranking control matches the primary benefit, and the version that scores more tools as irrelevant is stronger on earlier requests. There is no reason to choose the proposed rule using only the incoming metric.

## Controlled comparison

The [EvoHarnessBench](https://arxiv.org/pdf/2609.04280) training-source adaptation uses eight domains with two complementary folds per domain. Results below average requests within domain then domains, pooling first across the two disjoint assessment folds. The older column is reference recall in ten slots at the final checkpoint on 161 earlier requests. On 120 later requests, measure recalled newly introduced and earlier reference tools separately at their arrival checkpoint and show total recall for the request. These are different request sets. Each request has at least one newly available tool in its supplied target at arrival. A reference can be one of several ways to solve a task. We did not execute enterprise actions.

| 7B, live lists | Earlier | New on arrival | Old on arrival | All on arrival | Complete @16 earlier | Complete @16 on arrival |
|---|---:|---:|---:|---:|---:|---:|
| J, mask previously unavailable | 72.08 | 70.80 | 75.49 | 74.51 | 42.08 | 55.50 |
| K, mark all omissions negative | 73.68 | 68.67 | 77.30 | 75.79 | 44.45 | 57.85 |
| D, compare paired assignments | 71.87 | 72.30 | 75.48 | 74.65 | 41.65 | 54.37 |
| R, rank within request | 70.85 | 72.39 | 74.96 | 74.36 | 39.16 | 53.89 |
| U, rank within tool | 71.29 | 72.19 | 75.91 | 75.04 | 42.31 | 55.62 |
| V, four individual decisions | 70.74 | 71.36 | 76.29 | 75.45 | 41.60 | 51.81 |
| W, add just the new tools used now | 72.80 | 70.11 | 76.21 | 75.15 | 42.08 | 53.89 |
| Two models, combine J and K ranks | 72.67 | 70.91 | 76.11 | 75.23 | 40.56 | 55.98 |

**Numerical controls first.** J computes the same loss as the earlier M but evaluates all alternatives before masking. J minus M is +0.07 [−0.25, 0.38] on earlier requests and +0.21 [−0.48, 1.10] on incoming new tools at 7B. K minus the corresponding C is +0.04 [0.00, 0.13] and 0.00. At 1B J minus M is +0.20 [−0.43, 0.78] and **−1.95 [−4.45, −0.24]**. K minus C is +0.06 [0.00, 0.18] and 0.00. The choice of backward graph can matter at this scale.

The planned 7B D minus K difference for incoming new tools is +3.63 points [1.12, 7.26]. This is three positive domains and five ties. For earlier requests, D minus J is −0.21 [−0.99, 0.47]. This comparison has no prespecified equivalence margin. D minus K on the same earlier requests is **−1.81 [−2.93, −0.71]**. D minus J on new tools is +1.50 [−0.74, 4.65]. Relative to R the changes are −0.09 [−2.05, 1.44] new and +1.02 [−0.70, 2.93] earlier. D minus W buys +2.19 [0.16, 5.13] new at a cost of −0.92 [−1.57, −0.27] earlier. A higher share of later tools enters old lists, 17.69% for D versus 14.46% for K.

| Domain | D−K new, 7B | D−J earlier, 7B | D−K new, 1B | D−J earlier, 1B |
|---|---:|---:|---:|---:|
| Calendar | 0 | +0.89 | +8.33 | +1.92 |
| CSM | +8.97 | +0.92 | +1.28 | −1.36 |
| Drive | 0 | −2.16 | +33.33 | +3.94 |
| Email | 0 | 0 | 0 | −1.81 |
| HR | +8.97 | +0.21 | +12.82 | +0.40 |
| Hybrid | 0 | 0 | 0 | +0.48 |
| ITSM | 0 | +0.13 | 0 | +1.32 |
| Teams | +11.11 | −1.66 | 0 | 0 |

At 1B the new-tool D minus K effect is +6.97 [1.04, 15.30] and the earlier D minus J effect is +0.61 [−0.52, 1.84]. One domain supplies most of the headline incoming difference. R recovers 61.09% of new tools versus 57.92% for D. D has earlier recall of 64.72%, R 63.70% and K 64.81%. The bootstrap samples eight domains 10,000 times. It describes conditional domain variation on a single training seed. Ties and small domains make exact percentages important. The same folds informed method design.

## Cost and verification

The seven new arms use 762 steps per model and policy over all domain/fold histories. Each visits 1,314 teaching positions, with 552 earlier positions, 68,156 scored candidates and 1,159,398 packed training tokens. The older M control visits 57,516 candidates with 1,055,566 packed tokens. Reading the current and diagnostic histories adds 40,639 candidate scores per arm. Combining J and K uses both fits. The 7B D training and read phases together take about 262 seconds across folds according to the model ledger, excluding initialization and validation. See the [7B counts](../results/program/716/7/DJKRUVW/fees.csv), [1B counts](../results/program/716/1/DJKRUVW/fees.csv), [7B means](../results/program/716/7/DJKRUVW/means.csv) and [1B means](../results/program/716/1/DJKRUVW/means.csv) for every cutoff, rank fusion with memory, and alternative history display. The earlier three-arm analysis is nested in this run. No fit was selected by its assessment result.
