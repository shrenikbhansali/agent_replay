# Planning a new validation population

20 December 2026, [implementation](../src/power476.py) · [all calculations](../results/program/476/planning.csv) · [reproduction receipt](../results/program/476/audit.json).

**What can be checked now?** Leaving out each of the 30 logical patterns in turn, M minus D on 7B implicit accuracy ranges from −42.82 to −39.37 points. The 466 strict coverage interaction ranges from −2.33 to −2.00. Leaving out each of 28 databases in the 461 independent panel gives −4.01 to −3.43 points. These are influence checks on familiar populations.

**What would be needed for a fresh study?** For descriptive planning, let each independent cluster contribute its centered sum divided by the average number of items per cluster. This is the linearization of the request-weighted mean, and reduces to the centered cluster mean at equal sizes. Use the sample SD of those contributions as σ. The 90% target assumes a two-sided 5% normal test, with cluster count rounded up from ((1.960 + 1.282)σ/δ)². The sensitivity column instead budgets for two endpoints at 2.5% each and uses the larger of σ and its 90th percentile under 10,000 cluster resamples. The δ values below are planning magnitudes chosen *after* seeing development results. They do not certify substantive value. No correction for selection across earlier studies is implied.

| Endpoint | New effect to detect | Independent unit | 90% | Sensitivity |
|---|---:|---|---:|---:|
| 461 I on coverage | 2 pp | database | 42 | 62 |
| 461 I on submission | 1.5 pp | database | 58 | 95 |
| 466 I on 32-world coverage | 2 pp | language pattern | 18 | 27 |
| 466 I on repeated wrong result | 2 pp | language pattern | 40 | 60 |
| 466 I on repeated named alternative | 0.5 pp | language pattern | 54 | 110 |
| 469 M minus D on implicit accuracy | 10 pp | rule pattern | 104 | 143 |
| 469 M minus D on both variants | 10 pp | rule pattern | 91 | 131 |
| 469 M minus D on explicit conflicts | 5 pp | rule pattern | 177 | 280 |
| 469 M minus D on effect of conflict | 2.5 pp | rule pattern | 219 | 391 |

The units are distinct design clusters. Replacing each of 30 rule patterns with 10 paraphrases does not produce 300 clusters. Extrapolating 30 authored patterns to 391 independent new patterns is especially uncertain. For any confirmation, use independent environments with a defensible sample frame. Budget first for the larger implicit and paired effects. Treat small conflict effects as secondary unless wider coverage becomes feasible. Fit new cost and power simulations **from complete history replicates** before confirming any continual policy. Current calculations condition on selected models, training draws, deployment questions and pilot regimes. There is no estimate here of between-sequence variance for an agent updating on its own outcomes.

