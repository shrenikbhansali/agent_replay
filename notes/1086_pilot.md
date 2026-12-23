# Keeping the same version frequencies while changing which versions work together

[Plan](1086_pre.md) · [training](../src/migrate1086.py) · [audit](../src/report1086.py) · [first fit](../results/program/1086/start.json) 7888216 · [two fits](../results/program/1086/two.json) 7888250 · [first three](../results/program/1086/three.json) 7888282. Development. Use one earlier acquisition for each agent. All previously accepted training targets stay fixed. Profile C now appears during practice. Client A is WMS 1.1.1 with EPSG:4326, B is 1.3.0 with EPSG:4326 and C is 1.3.0 with CRS:84. Only B uses latitude first.

## What we keep fixed

Start with independent reweighting on A and B. Each positively credited AA prompt is eligible to share weight with CC. **Local** does this for every AA exposure. **Mix** puts that same mass on AC and CA for half the eligible questions, ranked by hash, with AA and CC on the rest. All four prompts physically enter both schedules, including rows without credit. The earlier block headed A or C contains an identical numerical export. The target is identical for both current clients. We check the four required renders on each eligible question before training. The C profile is known to have the same axis convention as A, an assumption a caller could also use for conversion.

| Agent | Eligible questions | Positive AA rows | Active rows per policy | Distinct active prompt and answer pairs | Padded training tokens before / after expansion |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 256 | 417 | 2,123 | 1,425 | 452,754 / 779,406 |
| Phi-4 | 256 | 484 | 2,464 | 1,280 | 519,365 / 895,226 |
| OLMo 2 13B | 253 | 308 | 1,663 | 1,457 | 363,376 / 607,600 |

Local and Mix have the same number and order of training steps, physical rows, per-response client frequencies, active support, per-step weighted token histograms and actual padded charge. The preceding two-client study is cheaper. Differences relative to that study can include numerical changes due to extra zero-weight rows.

## Which cases improved?

| Outcome | Two-client prior | Local | Mix | Mix minus Local |
|---|---:|---:|---:|---:|
| All sixteen | 51.17 | 50.83 | 98.67 | +47.83 [44.67, 50.83] |
| Original eight A/B | 98.83 | 98.67 | 98.83 | +0.17 |
| Four A/C | 51.83 | 51.50 | 99.67 | +48.17 |
| Four B/C | 99.33 | 99.17 | 99.00 | −0.17 |
| Opposite map on individual A/C | 24.88 | 24.42 | 0 | −24.42 |

The first all-sixteen differences are 0, +83 and +60.5 points in table order. Two of these agents were already known to struggle on A/C. All the benefit occurs on newly taught A/C handoffs. B/C has very little headroom. The interval resamples regions, keeping all learners fixed. The [next comparison](1088_pre.md) keeps A/C absent in both main arms and tests learning via B.

## Seven models, primary comparison

[Five](../results/program/1086/five.json) 7888597 and [all seven](../results/program/1086/primary.json) 7888900. The full comparison uses one acquisition per model. Percentages below require all sixteen maps in two geographic worlds.

| Model | Two-client prior | Local | Mix | Mix minus Local |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 98 | 98 | 98 | 0 |
| Granite 8B | 99.5 | 97.5 | 98 | +0.5 |
| OLMo 2 7B | 94.5 | 94 | 99.5 | +5.5 |
| OLMo 2 13B | 32.5 | 37.5 | 98 | +60.5 |
| Phi-4 14B | 23 | 17 | 100 | +83 |
| Mistral Small 24B | 32.5 | 36.5 | 100 | +63.5 |
| OLMo 3.1 32B | 99 | 99 | 99 | 0 |
| Equal mean | 68.43 | 68.50 | 98.93 | **+30.43 [28.50, 32.29]** |

The eight familiar maps improve by 0.36 points. The four A/C handoffs go from 69.29% to 99.79%, while the four B/C handoffs stay at 99.07%. The exact opposite region appears on 14.80% of A/C calls under Local and zero under Mix. Three models account for almost all the gain. Simply displaying the new version equally often achieved little in these fits. The benefit accrues to precisely the A/C transformations made visible to Mix.
