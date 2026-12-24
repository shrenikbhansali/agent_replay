# One changed token teaches the spelling rule, with little transfer to SQL execution

[Design](1230_pre.md) · [Intervention checks](1230_inventory.md) · [First paired seed](../results/program/1230/first.json) · [Scoring](../src/report1230.py)

In the one-token experiment, each of 703 successful training pairs has **one program spelled two ways**. On 2,812 supervised sequences changing First to Last changes only the first target token, SELECT versus select. All other training targets remain fixed. The same new students answer two kinds of questions on Spider and BIRD. In a spelling check the two drafts differ only in that same token. On the ordinary conflict set one draft passes and one fails. Both begin with the same keyword and case on every conflict.

Each contrast in points is half the difference between the First-trained and Last-trained students' signed order effects. For spelling we ask whether uppercase moves with the uppercase draft. For execution we ask whether success moves with the winning draft. Intervals resample databases 10,000 times at training seed 119301. The last column gives the original [different-program comparison](1219_pair.md) for scale.

| Task and student | n | Spelling | Both orders match the assigned text (%) | Execution [95% interval] | Stricter grade | Both executable | Different programs |
|---|---:|---:|---:|---|---:|---:|---:|
| Spider OLMo | 305 | 100.00 | 99.34 | −0.66 [−2.13, 0.77] | −0.82 | −2.08 | 40.49 |
| Spider Qwen | 305 | 99.67 | 98.69 | −1.97 [−3.62, −0.35] | −1.64 | −2.98 | 22.95 |
| BIRD OLMo | 457 | 100.00 | 99.02 | 1.75 [0.09, 4.11] | 1.31 | 1.20 | 47.16 |
| BIRD Qwen | 457 | 100.00 | 99.12 | −0.88 [−1.57, −0.11] | −0.77 | −1.20 | 21.44 |

The probe measures reproducing the assigned text on both presentations, averaged over the two fitted policies. No student reproduced the opposite draft on both orders of a probe. The both-executable subsets have 168 Spider and 167 BIRD conflicts. With the same convention, ordinary execution effects are small and mixed in sign. Several intervals exclude zero in the reverse direction. This experiment does not establish exact invariance. It also changes the diversity of successful proposals and targets compared with the earlier experiment. We cannot infer how many different tokens are necessary for transfer.

| Transfer conflicts | n | OLMo last number [95% interval] | OLMo strict | Qwen last number [95% interval] | Qwen strict |
|---|---:|---|---:|---|---:|
| GSM8K | 87 | −4.60 [−10.92, 1.15] | −1.15 | 6.32 [1.15, 11.49] | 2.87 |
| SVAMP | 42 | 2.38 [−5.95, 10.71] | 4.76 | 9.52 [2.38, 17.86] | 5.95 |

For arithmetic the intervals resample questions. Both strict Qwen intervals include zero. These small secondary panels leave room for transfer outside SQL. The predeclared test of generalization to ordinary SQL awaits all three seeds.
