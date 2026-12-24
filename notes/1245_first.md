# What happens when we take away both worked solutions?

[Unaided design](1240_pre.md) · [Full scores](../results/program/1240/math_equal.json) · [Echo diagnostic](1245_pre.md) · [Flags and intervals](../results/program/1245/math_equal.json) · [Independent repeat](../results/program/1245/math_equal_checked.json)

Study 1240 and diagnostic 1245, paired seed 119301 only. Train on 720 GSM8K problems with two complete proposals. The student receives each possible display order twice. On the 692 distinct correct ties, each order has both successful responses as training targets with equal weight. There is no directional tie rule. This test asks a different question from First versus Last. Does showing an acceptable solution on every training example change how the student responds when no one offers a draft?

## Answering unassisted

The prompt hashes under withdrawal match the original solvers. The training histories, bills and adapter digests match the existing assisted students. Each cell uses every question. The outcome is last-number accuracy, with the two draft orders averaged for assisted performance. Change is in percentage points. Interaction subtracts the change unaided from the change assisted.

| Dataset | Student | Assisted before → after | Unaided before → after | Unaided change [95%] | Interaction [95%] |
|---|---|---:|---:|---:|---:|
| GSM8K | OLMo 3 7B | 91.96 → 91.43 | 88.78 → 88.10 | −0.68 [−2.50, 1.06] | +0.15 [−1.74, 2.12] |
| SVAMP | OLMo 3 7B | 94.95 → 94.55 | 92.00 → 89.00 | −3.00 [−4.80, −1.10] | +2.60 [0.50, 4.60] |
| GSM8K | Qwen3-8B | 92.87 → 91.85 | 91.58 → 9.02 | −82.56 [−84.61, −80.52] | +81.54 [79.23, 83.78] |
| SVAMP | Qwen3-8B | 95.50 → 94.75 | 94.70 → 12.90 | −81.80 [−84.20, −79.30] | +81.05 [78.30, 83.70] |

The two students diverge sharply. On both tasks Qwen still returns a completed response with a readable number on at least 98% of questions. Less than half a percent reaches the token cap. Those checks alone would miss the failure.

## The response can be the request

Having inspected eight examples, we defined a literal test for returning the question, the question with the closing instruction, or the complete user message. Both original solvers and the fitted OLMo return zero exact echoes on both tasks. Under the fitted Qwen model we obtain the following.

| Task | Echo rate [95%] | Question and closing line | Full user message | Accidental credit | Score with no echo credit | Strict correct |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | 1,076/1,319 = 81.58% [79.45, 83.62] | 1,060 | 16 | 26 | 7.05% | 0.30% |
| SVAMP | 818/1,000 = 81.80% [79.40, 84.10] | 804 | 14 | 18 | 11.10% | 1.90% |

Every exact echo ends by giving the user their own instruction back. The last number in the question sometimes coincides with the answer. The original score is therefore generous to these responses. Removing credit preserves the original denominator. The strict grade requires a specific final line, so it can also miss real solutions.

All intervals draw 10,000 paired samples of questions at one seed. The withdrawal results are descriptive and the echo analysis was motivated by inspection. Independent CPU jobs 7951093 and 7951135 produced and recalculated the contrasts. Jobs 7951202 and 7951205 independently rebuilt the pointwise echo flags. No training or test text accompanies the released flags.

This is a loss of **unaided performance in this interface**. A change in generation behavior can be sufficient. A general claim about lost arithmetic ability would require other prompts, training seeds and models. [Study 1246](1246_pre.md) intervenes on the unaided prompt. A separate priority is to compare what students learn under the same target distribution when some training examples omit the drafts.
