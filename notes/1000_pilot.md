# When a verifier selects matching versions

Development. See the [data protocol](1000_pre.md), [intervention](1001_pre.md), [first two collections](../results/program/1000/two.json) and [first completed training comparison](../results/program/1001/o37.json). Results use existing split 942, no reserve. Each of two agents made a new greedy proposal on every one of 733 practice turns under each H/old or A/v1 menu and example pair. This four-attempt design deliberately offers 50% matching pairs on every item.

| Agent | HH | HA | AH | AA | Matching among accepted | Matching with same within-item margins |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B |537|348|80|478|70.34%|49.92%|
| Granite 8B |688|579|13|265|61.68%|49.97%|

Across 2,988 successes from 5,864 attempts, matching accounts for 65.86% of successes. Independent pairing of the very same accepted menu and example counts for each request gives 49.94%. Difference +15.92 points [14.88, 17.00], across 320 practice dialogue clusters conditional on these histories. This intervention assigns 11.30% of the training weight to previously unsuccessful views, using a verified target rendered in the language of a successful menu. Three outcomes on HH per model differed from the old readout under new batching. The fresh reads determine all comparisons.

The OLMo 3 7B **I versus T** comparison gives the first link between the filtering effect above and later use of another vocabulary. On new requests with a v2 menu and v3 examples or vice versa, X rises from 37.95% to 54.25%, +16.30 [13.21, 19.38]. U, which also changes exposures to each source, gives 56.16%. The parent already gained with T, from 17.12%. C +0.55, E +27.81, D −1.51 and six-way intersection +20.00 under I versus T. I's advantage against T with a simple stale-example filter is +1.37 [−1.80, 4.41]. Against T with retry it is −2.19 [−5.21, 0.67]. This is evidence about *which training experience matters*, with a strong cheap competitor in this setting.

The one-attempt policy has different support and cannot identify within-item dependence from a single success. Report that policy separately. All estimated intervals condition on the fitted agents. These studies do not observe natural client traffic frequencies.

## Seven models and the first two updates

The [expanded collection](../results/program/1000/seven.json) covers OLMo 3 7B, Granite 3.3 8B, OLMo 2 7B, OLMo 2 13B, Phi-4 14B, Mistral Small 24B and OLMo 3.1 32B, one history each, CPU 7881462. The exact count is 11,125 accepted of 20,524 attempted. Matching pairs are 66.90% of the approved stream versus 49.44% under independent pairing of the same conditional margins, difference +17.47 [16.62, 18.34]. Within agent, excess agreement is +20.42, +11.72, +27.51, +26.49, +19.70, +8.44 and +16.04, respectively. New positive credit on previously failed presentations under I amounts to 13.53%. This is pooled by successful call. These are structured interventions on traffic presentations, not empirical client frequencies.

[First two models after one update](../results/program/1001/two.json), CPU 7881390. Per-request I − T is +10.89 [8.86, 12.95] on X, +16.30 and +5.48 by model, C −0.75, E +18.97, D −1.64, six-way intersection +14.18. Its change relative to filtering T is +0.41 and relative to retrying T −3.56. Balancing the two source frequencies as well (U) improves over T by +24.18 [21.62, 26.78] on X, +7.67 on C, giving up 5.34 on D. The extra U benefit is concentrated on Granite. Report this separately from the controlled dependence contrast. T itself gains +34.32 over the parent on X. A story in which replay generally degrades the model would be misleading.

## Five independent-pairing fits and three uniform updates

[Five T/I comparisons](../results/program/1001/five.json), 7881818. OLMo 3 7B, Granite 8B, OLMo 2 7B and 13B and Phi-4 14B. X 42.63 to 56.33, +13.70 [12.20, 15.22] or +16.30, +5.48, +23.01, +19.45 and +4.25. C −0.79, original D −3.01, E +20.30, joint +16.79. X relative to T plus filtering +1.62 and relative to T plus retry −2.19. [Uniform](../results/program/1001/triu.json), 7881819 and earlier 7881623. For the first three models U − T on X is +25.30 [23.31, 27.33], C +6.07, D −6.12. U relative to T with retry gains +7.76. Relative to I, U gains +10.37 on X, with individual gaps +1.92, +24.66 and +4.52. I isolates the joint pairing, U is potentially the more practical choice when D can be protected.

## Five uniform updates

[Five-model three-arm table](../results/program/1001/fiveu.json), 7882218. Uniform U − T on conflict X is +21.10 [19.51, 22.71] with +18.22, +30.14, +27.53, +24.11, +5.48 across the above five models. It gains 4.05 on C and 24.74 on the six-way intersection, gives up 6.03 on D, and beats T with retry by 5.21. This is a strong practical baseline with changes to marginal exposure and support. It gains +7.40 on X against independent replay alone.

[Two histories per model](../results/program/1000/paired.json), CPU 7883204. Across OLMo 3 7B, Granite 8B and OLMo 2 7B there are 8,106 approved calls. The share of matching sources exceeds that with independent pairing of each request's successful margins by +18.39 [17.34, 19.45] points. Per-model first and second history values are 20.42 and 20.72, 11.72 and 6.99, and 27.51 and 26.61. This is a success-weighted estimate. The cluster intervals hold these six fits fixed.
