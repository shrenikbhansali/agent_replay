# 1208 · What one student learns when each batch contains the same solutions

[Plan](1208_pre.md) · [Training](../src/step1208.py) · [Analysis](../src/report1208.py) · [First four paired outcomes](../results/program/1208/quick.json). Training-source tasks. One seed, 119301. Development evidence.

In one fit, a learner sees two correct drafts of each of 768 Spider training requests. First it learns to output each draft. In the comparison fit, it gives the other successful answer for 298 requests selected by a fixed random order. Each of those exchanges changes two associations. Every question has exactly the same inputs, answers and exposure within one AdamW step under both conditions. The comparison does not estimate the effect of choosing better proposals. All training drafts pass a single-database execution check. They may be semantically different and the two drafts are already identical on 173 questions.

Each fit has 192 steps and 1,536 equally weighted responses. OLMo 3 7B receives 452,125 prompt tokens and 39,246 response tokens in each condition. Qwen3-8B receives 459,330 and 39,771. Identical total tokens would not suffice. The [checks](../src/report1208.py) require ordered identical token inputs and identical pairs of tokenized targets for each question. The association between them can affect padding and numerical reduction order.

## When the two advisers disagree

An OLMo draft passes and a Qwen draft fails, or vice versa, on 301 of 1,063 evaluation questions in Spider and 82 of 294 in BIRD. We separately display each proposal on the same request to the very same updated model. The first column asks how often it copies both, even though the answers conflict. The final two columns ask whether the learner solves the task under either presentation or fails regardless of presentation.

| Test and recipient | Copies both at 0 → 298 | Change [95% interval] | Solves both at 0 → 298 | Fails both at 0 → 298 |
|---|---:|---:|---:|---:|
| Spider, OLMo | 98.01 → 24.92 | −73.09 [−79.35, −67.13] | 1.00 → 24.58 | 0.00 → 14.29 |
| Spider, Qwen | 99.67 → 54.82 | −44.85 [−50.21, −39.80] | 0.00 → 33.89 | 0.00 → 0.66 |
| BIRD, OLMo | 93.90 → 23.17 | −70.73 [−80.00, −60.81] | 0.00 → 9.76 | 4.88 → 34.15 |
| BIRD, Qwen | 98.78 → 52.44 | −46.34 [−61.25, −33.67] | 0.00 → 29.27 | 0.00 → 3.66 |

All values are percentages or differences in points. Restricting to disagreements where **both SQL queries execute** leaves 177 Spider and 35 BIRD cases. Changes in copying both proposals are −72.32 and −36.72 on Spider, −68.57 and −37.14 on BIRD, in OLMo and Qwen order. These results cannot be explained solely by detecting programs that do not run. The student receives no execution feedback.

## What changes in task execution?

Changes in percentage points over **all** requests in each dataset. Positive values favor exchange. The original two advisers also provided training drafts. Gemma 4 12B never supplied a lesson.

| Test and recipient | Solo | OLMo drafts | Qwen drafts | Gemma drafts |
|---|---:|---:|---:|---:|
| Spider, OLMo | +0.28 | +6.21 | −0.85 | −8.00 |
| Spider, Qwen | +13.45 | +10.82 | +0.66 | +1.60 |
| BIRD, OLMo | +2.04 | +2.04 | −5.44 | −10.88 |
| BIRD, Qwen | +4.08 | +11.56 | −0.68 | −2.72 |

On Spider, changing the pairing increases Qwen's success with OLMo drafts by 10.82 [8.62, 13.19] but the resulting 66.04% trails its own 75.54% without a draft. BIRD gives a gain of 11.56 [6.10, 18.00], reaching 33.33% compared to 44.56% unaided. At the other extreme OLMo with Gemma drafts loses 8.00 [4.90, 11.15] and 10.88 [7.42, 15.05] points on Spider and BIRD. This is a change in how one agent uses help. It is insufficient for recommending that people always teach it to rewrite.

All intervals use 10,000 paired database draws conditional on fitted policies. Training used no BIRD examples. The independent-practice, dose, unseen-recipient, numerical and fit-seed controls have separate roles. Neither these training-source tests nor the [earlier complementary fits](1205_transfer.md) establish generalization to published splits. The [public development plan](1209_amendment.md) replaces the 17 overlapping training questions before generating any published-split evaluations.

Jobs 7934775, 7934798, 7934800 and 7934833 with their separate verifiers, bx195–197. [Analysis 7936629](../src/fast1208.py) caches vocabulary length across a read-only panel, checks it again at the end and retains every response token check.
