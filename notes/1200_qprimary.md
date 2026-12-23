# 1200 · Pairing correct programs changes how a student uses advice

[Design](1200_pre.md) · [Audit](../results/program/1200/audit.json) · [Paired results](../results/program/1200/qprimary.json) · [Additional error breakdown](../results/program/1200/qprimary_valid.json).

A first-seed result with Qwen3-8B. We used 768 Spider questions with two drafts that both give the reference execution result. For each question, both training programs and both proposals occur exactly once across two complementary fits. We changed the pairing of proposed and target programs on 298 of the 595 questions where the texts differ. Within each fit the prompts and order are fixed. The answer distribution is held fixed **across the pair**. An individual model does receive different targets. The two fits share a training seed and are averaged as a unit.

### New questions

On 1,063 requests from 30 different Spider training databases, give the student a frozen proposal or no proposal, then run the student's query. Each proposed answer costs one model call in addition to the student's own. Do not compare the two-call system to another system with a one-call budget without stating the cost. Percentages use the strict execution scorer.

| At deployment | Draft alone | Student, 0 exchanges | Student, 298 | Paired change in pp | Exact copy 0 → 298 |
|---|---:|---:|---:|---:|---:|
| No proposal | — | 70.98 | 74.55 | +3.57 [1.15, 5.94] | — |
| OLMo 3 7B | 55.22 | 55.22 | 68.53 | +13.31 [11.02, 15.78] | 99.39 → 61.90 |
| Qwen3-8B | 75.63 | 75.63 | 76.34 | +0.71 [0.10, 1.33] | 100.00 → 93.04 |

The contrast between the two assisted changes is +12.61 pp [10.28, 15.19]. The identical starting result with a proposal comes largely from reproducing its text. A student that sees different correct targets recovers a large part of the cost of weak advice, but still achieves **6.02 points less** with OLMo drafts than on its own. Average student output tokens per request change from 33.59 to 28.93 alone, 33.95 to 30.25 with OLMo, and 29.17 to 28.93 with Qwen. The proponent costs are shared across doses.

### Are the corrections just syntax repair?

We split errors after seeing the primary result. Of OLMo's 476 incorrect or incomplete outputs, 278 executed but produced a wrong answer. The 298-exchange student corrects 21.04% [16.22, 26.00] of these and 43.94% of the other 198. It still gets 99.32% of OLMo's 587 correct cases right. On Qwen proposals the corresponding values are 3.57% of 238, 7.14% of 21, and 99.69% of 804. If we exclude empty reference results and drafts accepted under column permutation, the valid-but-incorrect correction rates are 21.60% of 250 and 4.13% of 206. The zero-exchange students correct none in any of these groups.

The cost of acting on executable errors remains appreciable. On the 278 OLMo errors the 298-exchange student gets 47.30% alone and 21.04% with that proposal. On the 238 Qwen errors it gets 13.45% alone and 3.57% with the proposal. These selected sets differ in difficulty. The two proposal sources differ in style, quality and similarity to the student's own outputs. This contrast cannot identify a learned ability to estimate correctness separately from these factors.

Intervals resample the 30 databases 10,000 times. The endpoints are conditional on the observed fits and example selection. This is a development mechanism test. It has no official leaderboard interpretation. The additional study of executable errors [uses](../src/valid1200.py) only the public result arrays. The original model comparisons ran under bx115, bx116, bx123 and bx124, with independent verification and analysis 7932152. The same-grading BIRD transfer experiment and the reverse student comparison address different questions.
