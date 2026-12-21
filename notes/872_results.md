# Can prompt confidence replace an archive?

21 December 2026 · [Plan](870_pre.md) · [Prompt selection literature](869_literature.md) · [7B point estimates](../results/program/872/olmo7/means.csv) · [Contrasts](../results/program/872/olmo7/effects.csv) · [Disagreement](../results/program/872/olmo7/conflict.csv) · [Cost](../results/program/872/olmo7/cost.csv)

At 7B, choosing list order with the [archive rule](865_results.md) improves whole calls by **2.07 [0.39, 3.81] points** over minimum entropy on the query. The two rules disagree on 36.47% of requests under the analysis weighting. The 1,169 development queries use the same precomputed free generations as in the earlier study. This estimates selection performance. Entering the archive in the prompt or constraining generation to the highest-scoring name would be different actions. Scores give equal weight to each tool and average all 18 fits from three seeds, with paired resampling of the earlier tool pairs and other tools as in 862.

| Choice of order for the frozen model | Success, % | Archive advantage, points |
|---|---:|---:|
| Better fixed order, chosen in hindsight for each fit | 52.77 | 3.66 [0.87, 5.23] |
| Minimum entropy over 50 normalized name probabilities | 54.35 | **2.07 [0.39, 3.81]** |
| Largest normalized probability | 54.46 | 1.97 [0.26, 3.71] |
| Largest raw probability | 54.62 | 1.81 [0.07, 3.67] |
| Minimum entropy after correction with the archive marginal | 54.77 | 1.66 [0.31, 3.18] |
| Minimum entropy after correction with the whole query population | 55.46 | 0.96 [−0.24, 2.19] |
| Actual sign from the practice log | 55.79 | 0.63 [0.16, 1.20] |
| Sign inferred from archived requests | **56.43** | Reference |
| If an oracle chose the correct call whenever possible | 60.09 | −3.66 [−5.70, −2.19] |

The **novel nonempty calls** give a smaller and uncertain advantage over uncorrected entropy of 1.15 [−1.20, 3.75] points across 176 requests for 24 tools. On the 833 calls for 36 earlier paired tools, it is 3.17 [0.88, 5.57]. Across all tools, name identification is 88.24% with the archive and 85.13% with entropy. The analogous argument scores are 57.74% and 56.26%. Syntax is over 99.7% for both.

We cannot claim reliable superiority over a transductive method using the marginal distribution of the entire unlabeled assessment set, or over a model that rehearses with both orders. The latter achieves 55.85% with a fair coin and 56.78% with entropy corrected by placeholder requests. With the separate aid-presence experiment, the archive beats plain entropy 56.48% to 53.54%. Models trained with both presence conditions are competitive there too.

### Measurement costs

For each frozen adapter, query-specific scoring examines 2,338 prompts for the order decision, with 116,900 candidate names, 671,006 scored prefix positions including 2,338 roots (668,668 extra positions) and 1,833,576 total packed positions. The archive uses 100 saved requests once per adapter to estimate the order preferences, and an E5 search for each new query. It uses the current model for one generated call at serving. A cached score costs something to prepare and becomes stale after updates. The selection study does not measure online latency. The scripts check candidate mass and independent choice calculations before joining the free calls. [Verifier and scorer](../src/choose872.py) · [7B receipt](../logs/ed-select8727-7859920.log).

### Does it transfer to the other models?

The estimator stays fixed, including the direction of comparison. These are the order task, six assigned adapters and one balanced adapter per secondary model. There is a single seed for each. Entries are percentages on the same 1,169 requests with equal tool weights.

| Model | Archive | Plain entropy | Archive minus entropy | Corrected with future population | Balanced, entropy | Balanced, coin |
|---|---:|---:|---:|---:|---:|---:|
| [OLMo 1B](../results/program/872/olmo1/effects.csv) | 50.58 | 46.94 | +3.64 [1.39, 6.10] | 49.24 | 50.47 | 49.35 |
| [OLMo 7B](../results/program/872/olmo7/effects.csv) | 56.43 | 54.35 | +2.07 [0.39, 3.81] | 55.46 | 55.31 | 55.85 |
| [OLMo 13B](../results/program/872/olmo13/effects.csv) | 57.22 | 55.96 | +1.26 [0.00, 2.60] | 56.31 | 58.39 | 57.64 |
| [Zephyr 7B](../results/program/872/zd/effects.csv) | 59.32 | 58.68 | +0.64 [−0.51, 2.04] | 59.00 | 59.14 | 59.18 |

At 13B the lower limit is 1.8 × 10⁻¹⁵ percentage points, computationally zero. Treat this interval as touching zero. The comparison with balanced practice plus entropy includes zero at each size. The archive has value for an agent that already specializes. We have little evidence for deliberately training that way in preference to showing both orders. The 1B result against the population-corrected benchmark is +1.35 [0.13, 2.75], a secondary result across many tests. Additional receipts for [1B](../logs/ed-select8721-7860153.log), [13B](../logs/ed-select87213-7860457.log) and [Zephyr](../logs/ed-select872z-7860238.log).
