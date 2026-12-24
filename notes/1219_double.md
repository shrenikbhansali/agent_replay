# SQL priority survives a second training seed

[Design](1219_pre.md) · [First seed](1219_first.md) · [Two paired seeds](../results/program/1219/double.json) · [Reversals](../results/program/1226/1219_double.json) · [Ordering rules](../results/program/1233/1219_double.json) · [Partition by success of drafts](../results/program/1239/1219_double.json)

Seeds 119301 and 119302, two students and three policies per seed. The untrained reference is reused. These are intermediate results from public tasks. Intervals cross paired training seeds with database or problem identities in 10,000 draws. All quantities are percentage points except counts and rates identified as percentages.

## New problems with a single winner

| Benchmark | Reader | First D | Last D | Half-difference [95%] | Stricter [95%] | Both executable |
|---|---|---:|---:|---|---|---:|
| Spider | OLMo | 33.61 | −40.16 | 36.89 [29.68, 45.15] | 35.00 [28.20, 43.10] | 39.14 |
| Spider | Qwen | 22.30 | −18.69 | 20.49 [13.85, 26.18] | 19.18 [12.15, 25.08] | 27.23 |
| BIRD | OLMo | 38.95 | −42.89 | 40.92 [30.39, 51.27] | 36.27 [26.90, 45.30] | 36.98 |
| BIRD | Qwen | 19.58 | −16.19 | 17.89 [11.25, 24.73] | 16.52 [10.39, 23.04] | 22.60 |
| GSM8K | OLMo | 20.69 | −5.75 | 13.22 [7.47, 19.54] | 7.47 [0.57, 13.79] | — |
| GSM8K | Qwen | 11.49 | −14.94 | 13.22 [1.72, 24.71] | 10.34 [2.87, 17.82] | — |
| SVAMP | OLMo | 10.71 | −7.14 | 8.93 [0.00, 19.64] | 2.98 [−5.95, 14.29] | — |
| SVAMP | Qwen | 3.57 | 0.00 | 1.79 [−8.33, 11.90] | −3.57 [−11.90, 4.76] | — |

Each D is the advantage of putting the winning proposal first. The SQL estimates weaken with a second seed, yet all four retain sizeable effects with opposite first and last preferences. SVAMP Qwen moved from +7.14 at seed one to −3.57 at seed two by the ordinary grade. A claim of transfer to both math tasks is unsupported.

## What an operator would see

| Benchmark | Reader | Aligned / opposite of total | First minus Last with OLMo first | Qwen first | Mean | Gain from Equal, weaker order [95%] | Gain from Equal, both orders [95%] |
|---|---|---|---:|---:|---:|---|---|
| Spider | OLMo | 154 / 0 of 610 | −6.19 | 6.24 | 0.02 | 2.95 [0.90, 5.12] | 3.63 [1.99, 5.96] |
| Spider | Qwen | 86 / 2 of 610 | −2.85 | 1.98 | −0.44 | 2.15 [0.87, 3.48] | 3.19 [1.73, 4.74] |
| BIRD | OLMo | 266 / 1 of 914 | −11.31 | 8.38 | −1.47 | 4.55 [2.12, 7.42] | 3.96 [2.41, 5.71] |
| BIRD | Qwen | 96 / 0 of 914 | −3.06 | 3.59 | 0.26 | 1.27 [0.14, 2.25] | 1.16 [0.34, 2.00] |

Reversals count question by seed pairs on the original conflict sets. A strict aligned reversal requires the First student to succeed only with the correct proposal first and the Last student only with it last. The remaining columns use the complete 1,034 and 1,534 problems. Both-order success requires the student to solve a question in both displays. The weaker order takes the lower whole-task accuracy at each seed. Both gains compare Equal to the average of First and Last. The mean changes with Equal have intervals including zero in three of four comparisons. The validity fallback without a student remains competitive (76.4% Spider and 44.4% BIRD).

## What is lost

On BIRD, OLMo with Equal gains 7.72 points over Base overall, although it loses 1.37 points from solving fewer cases when neither draft passes. Qwen loses 4.86 overall [−6.81, −2.84], including 3.49 points from this same source. On the 228 problems with two executable incorrect drafts, recovery falls by 2.41 [−4.47, −0.99] and 3.95 [−6.46, −1.90] points respectively. Both decreases persist on 112 similar Spider problems. The loss is relative to the untrained reader shown the same two drafts. We are separately evaluating [unaided prompts](1240_pre.md) and [a different assignment of training credit](1241_pre.md).
