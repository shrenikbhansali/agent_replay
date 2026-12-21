# The rehearsal effect transfers to Zephyr

20 December 2026, 23:37 UTC · [Plan](745_pre.md) · [OLMo experiments](748_replication.md) · [Zephyr contrasts](../results/program/748/zd/1_AO/effects.csv) · [Independent reconstruction](../results/program/766/zd/1/means.csv) · [Error decomposition](../results/program/792/zd/748/1_AO/effects.csv)

The Mistral-based [Zephyr 7B beta checkpoint](../env/zd.json) uses a different tokenizer and model family. We repeated the three complementary assignment pairs and a balanced control on its first prescribed initialization for both display changes. The panel contains the same 833 previously enrolled requests for 36 earlier tools in 18 pairs. The [scoring receipt](../results/program/748/zd/1_AO/checked.json) covers 32,732 generations across all 50 tools. Job 7856035 independently reconstructed both estimates.

| Change | Matched | Conflicting | Balanced | Gap [95% interval], points | Positive pairs |
|---|---:|---:|---:|---:|---:|
| Show or remove list | 58.08% | 37.54% | 55.86% | 20.54 [12.87, 28.47] | 15 / 18 |
| Reverse list only | 57.50% | 45.39% | 55.57% | 12.11 [7.45, 17.03] | 16 / 18 |

The order effect is 9.59 points for 176 nonempty calls absent from training and 10.30–12.56 when removing any single tool from the main analysis. It is positive for 26 of 36 tools. Comparisons where all four responses parse contribute 12.13 points using the full denominator. The access and order effects differ by 8.43 points [3.63, 14.00], conditional on the fitted policies. There is one Zephyr seed. The task, data, training algorithm and introduction order are common to the OLMo study. Grouping by the true tool after generation is unavailable in deployment.
