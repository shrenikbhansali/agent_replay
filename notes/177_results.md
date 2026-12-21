# Starting proficiency changes recovery

[Plan](177_duration_pre.md). CPU reports 7782188, 7782189, 7784155 and 7784344 verified the 96 additional fits on the same utterances, with optimizer resets at each boundary. [OLMo 2 twice](../results/cl/duration_olmo1_2/rates_B.csv), [three times](../results/cl/duration_olmo1_3/rates_B.csv), [SmolLM2 twice](../results/cl/duration_smol17_2/rates_B.csv), [three times](../results/cl/duration_smol17_3/rates_B.csv). Values are percent. Strict read is the mean of split rates, not weighted by the number of qualifying requests. Qualifying counts in parentheses. For three initial passes at OLMo 1B only two splits have qualifying examples. Pooled strict read rates are 80.39%, 76.83%, 59.13% and 55.43% in table order. Counts and pooled rates use the request-level rows directly. Read uses three action-score vectors. Decision uses all 81 greedy choices under one order, with an ideal procedure told the correct mapping for distinct responses.

|Initial passes|Initial exact|Initial read|After update exact|Ordinary|Decision limit|Read|Strict read|
|---|---:|---:|---:|---:|---:|---:|---:|
|OLMo 1B × 2|89.71|93.75|11.95|97.95|69.04|79.85|82.86 (102)|
|OLMo 1B × 3|90.98|94.47|27.47|97.95|76.63|82.06|76.60 (82)|
|SmolLM2 1.7B × 2|67.12|88.15|3.26|97.49|52.83|53.45|53.15 (63)|
|SmolLM2 1.7B × 3|82.23|92.42|6.09|97.36|52.05|61.36|61.89 (138)|

Recovery is neither monotone in initial performance nor guaranteed to substantially exceed the ideal decision comparator. SmolLM2 reaches the acquisition, collapse and strict estimates forecast at three passes, but misses the ten-point gap at 9.31. OLMo passes acquisition and the ten-point gap at two passes. All changes are the same new date in the 165 synthetic environment. This is evidence against architecture-only interpretations. Initial learning matters.
