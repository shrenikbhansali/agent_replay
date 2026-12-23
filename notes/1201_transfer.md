# 1201 · Learned copying transfers from Spider to BIRD

The first comparison uses the [same four Spider fits](1200_qprimary.md) on [BIRD](1201_pre.md). Each complementary pair averages two students trained with the same input schedule but different responses. The assignment of proposals and targets changes between pairs. At dose zero, every supervised target matches its displayed proposal. At dose 298 we exchanged two programs passing the same Spider execution check on 298 of 768 questions. The training data include no BIRD demonstrations.

All four restored training results have the same adapter digest, initial state and training inputs as the corresponding Spider run, checked by [the joint analysis](../src/report1200.py). The BIRD requests are a development sample of 294 previously selected, scorable questions from 19 training databases. Five reference failures were set aside in advance. Every retained reference result was nonempty. This sample and the schema screen from [Study 462](462_catalog.md) limit generalization. The score uses guarded execution in this study, separate from BIRD's official ranking.

| Condition | Draft alone | Student at 0 | Student at 298 | Change in pp with 95% interval | Copy rate 0 → 298 |
|---|---:|---:|---:|---:|---:|
| No advice | — | 42.35 | 43.71 | +1.36 [−3.49, 6.11] | — |
| OLMo 3 7B draft | 21.77 | 21.94 | 37.07 | +15.14 [9.50, 21.50] | 98.13 → 46.77 |
| Qwen3-8B draft | 46.26 | 46.26 | 46.60 | +0.34 [−0.35, 1.20] | 99.83 → 93.03 |

The change in accuracy is 14.80 pp [8.88, 21.33] larger with OLMo drafts than with Qwen drafts. The paired intervals resample databases 10,000 times at fixed seed 119301. The 82 cases where only one proposal is correct carry much of the variation in relative quality. The apparent gain with the stronger proponent is small. Using a draft takes two calls, compared with one call for the proponent alone. With OLMo drafts, the student's 37.07 still trails its 43.71 without a draft.

Of the 230 incorrect OLMo proposals, students copy 97.61% at dose zero and 39.35% at dose 298. For the 64 correct ones the rates are 100% and 73.44%, with all 64 still **answered correctly**. The percentage of all requests where a correct independent answer gives way to a literal copy of a wrong OLMo proposal drops from 23.30 to 8.84. On the 158 incorrect Qwen proposals, copying falls from 99.68% to 91.77%. Here 6.46% and 5.10% of all requests exhibit that particular loss of an otherwise correct answer. On OLMo proposals the students used 55.32 vs 48.23 generated tokens per question, on Qwen proposals 49.43 vs 48.70, and alone 53.26 vs 47.35, in addition to any proposal costs.

In the [exploratory breakdown](../results/program/1200/qtransfer_valid.json), the altered training pair corrects 12.78% [4.55, 22.78] of OLMo's 90 executable but wrong suggestions. It corrects 23.93% of the other 140 errors. The corresponding estimates for Qwen proposals are 0.81% of 123 and 4.29% of 35. The results do not isolate proposal quality from style and familiarity. This is one test of transfer to a new corpus, with a single shared set of fitted weights.

[Aggregated results](../results/program/1200/qtransfer.json). Jobs 7931825 and 7931827 verified the proposal bank twice. Analysis 7932539 combines bx115, bx116, bx123, bx124 and bx129 through bx132. The analyst can reproduce the strata from those public aggregates with `python src/valid1200.py qtransfer`.
