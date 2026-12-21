# Which verified solution should the agent store?

[Design](360_witness_pre.md) · [Construction](../src/witness.py) · [Selection](../src/witnessselect.py) · [Grading](../src/witnessgrade.py) · [Tables](../src/answers360.py)

The 7B collector's four-draft history and every training bit are fixed. There are 3,016 approved questions and 2,110 with multiple extracted programs producing exactly the same ordered rows. Change the successful program retained in the recipient's copy of the archive. This leaves the indexed training questions, model initialization, optimizer seed, minibatch order and training prompts unchanged. Scripts that agree on one instance can be semantically different. The numbers below measure execution on our development split, a separate 1,244 questions on 28 databases within Spider training. All are exploratory comparisons to the same baseline, with a single training seed.

- Actual retains the submitted query. Short and long measure the extreme output lengths in tokens. Rand samples one distinct program per request.
- Easy and hard minimize and maximize mean token loss under the indicated untrained recipient and the identical deployment prompt. Full minimizes total sequence loss. The realized training lengths include repeated and truncated epochs and EOS. Each learner sees 3,072 presentations at 192 steps.
- The change is in percentage points, with paired 95% intervals resampling databases. Executed requires a statement accepted by the local interpreter. Nonempty counts correct nonempty results, and new wins were unavailable from any of the given student's four original proposals. Changed compares the extracted statement to that of the learner trained on the actual program. Nonempty and new changes use the full development denominator.

| Student and list | SQL tokens | Solved | Rate | Change | Executed | Nonempty | New wins | Predictions changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B actual](../results/skills/spider/learn348/teach354/options360/dev_1_3541_base/summary.csv) | 87994 | 427 | 34.32 | — | 821 | 414 | 232 | 0 |
| [1B short](../results/skills/spider/learn348/teach354/options360/dev_1_3541_base/summary.csv) | 84148 | 431 | 34.65 | 0.32 [-1.53, 2.15] | 845 | 416 | 225 | 685 |
| [1B long](../results/skills/spider/learn348/teach354/options360/dev_1_3541_base/summary.csv) | 105157 | 365 | 29.34 | -4.98 [-7.76, -2.75] | 774 | 350 | 204 | 1139 |
| [1B rand](../results/skills/spider/learn348/teach354/options360/dev_1_3541_base/summary.csv) | 93975 | 397 | 31.91 | -2.41 [-4.31, -0.57] | 810 | 385 | 212 | 911 |
| [1B easy1](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | 93021 | 409 | 32.88 | -1.45 [-3.37, 0.36] | 818 | 393 | 221 | 885 |
| [1B hard1](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | 94805 | 379 | 30.47 | -3.86 [-6.18, -1.84] | 800 | 367 | 207 | 1074 |
| [1B full1](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | 87383 | 432 | 34.73 | 0.40 [-1.34, 2.08] | 823 | 416 | 236 | 807 |
| [1B easy7](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | 93900 | 434 | 34.89 | 0.56 [-1.33, 2.35] | 822 | 421 | 237 | 997 |
| [7B actual](../results/skills/spider/learn348/teach354/options360/dev_7_3541_base/summary.csv) | 87994 | 597 | 47.99 | — | 1014 | 580 | 73 | 0 |
| [7B short](../results/skills/spider/learn348/teach354/options360/dev_7_3541_base/summary.csv) | 84148 | 594 | 47.75 | -0.24 [-1.91, 1.60] | 1032 | 574 | 77 | 538 |
| [7B long](../results/skills/spider/learn348/teach354/options360/dev_7_3541_base/summary.csv) | 105157 | 551 | 44.29 | -3.70 [-6.19, -0.87] | 1018 | 534 | 60 | 1003 |
| [7B rand](../results/skills/spider/learn348/teach354/options360/dev_7_3541_base/summary.csv) | 93975 | 593 | 47.67 | -0.32 [-1.81, 1.36] | 1033 | 574 | 63 | 749 |
| [7B easy7](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | 93900 | 597 | 47.99 | 0.00 [-1.76, 1.99] | 1033 | 581 | 65 | 879 |
| [7B hard7](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | 94357 | 599 | 48.15 | 0.16 [-1.19, 1.59] | 1029 | 581 | 83 | 881 |
| [7B full7](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | 91767 | 598 | 48.07 | 0.08 [-1.89, 2.32] | 1033 | 581 | 64 | 856 |
| [7B easy1](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | 93021 | 589 | 47.35 | -0.64 [-2.21, 1.19] | 1026 | 573 | 64 | 757 |

| Change vs submitted | Success, nonempty | Success, new | Valid execution |
| --- | ---: | ---: | ---: |
| [1B short](../results/skills/spider/learn348/teach354/options360/dev_1_3541_base/summary.csv) | 0.16 [-1.54, 1.82] | -0.56 [-1.65, 0.57] | 1.93 [-0.37, 4.05] |
| [1B long](../results/skills/spider/learn348/teach354/options360/dev_1_3541_base/summary.csv) | -5.14 [-7.82, -2.93] | -2.25 [-4.34, -0.39] | -3.78 [-8.31, 0.61] |
| [1B rand](../results/skills/spider/learn348/teach354/options360/dev_1_3541_base/summary.csv) | -2.33 [-4.16, -0.50] | -1.61 [-3.14, -0.08] | -0.88 [-4.01, 2.20] |
| [1B easy1](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | -1.69 [-3.61, 0.22] | -0.88 [-2.40, 0.69] | -0.24 [-3.22, 2.81] |
| [1B hard1](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | -3.78 [-6.07, -1.84] | -2.01 [-3.87, -0.27] | -1.69 [-5.35, 1.69] |
| [1B full1](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | 0.16 [-1.45, 1.71] | 0.32 [-0.96, 1.57] | 0.16 [-1.83, 1.97] |
| [1B easy7](../results/skills/spider/learn348/teach354/options360/dev_1_3541_loss/summary.csv) | 0.56 [-1.33, 2.39] | 0.40 [-1.33, 2.13] | 0.08 [-3.22, 3.01] |
| [7B short](../results/skills/spider/learn348/teach354/options360/dev_7_3541_base/summary.csv) | -0.48 [-2.07, 1.24] | 0.32 [-0.56, 1.33] | 1.45 [-0.72, 3.76] |
| [7B long](../results/skills/spider/learn348/teach354/options360/dev_7_3541_base/summary.csv) | -3.70 [-5.80, -1.44] | -1.05 [-2.27, 0.33] | 0.32 [-2.82, 3.43] |
| [7B rand](../results/skills/spider/learn348/teach354/options360/dev_7_3541_base/summary.csv) | -0.48 [-1.78, 0.93] | -0.80 [-1.73, 0.25] | 1.53 [-0.26, 3.47] |
| [7B easy7](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | 0.08 [-1.47, 1.80] | -0.64 [-1.96, 0.71] | 1.53 [-1.66, 4.71] |
| [7B hard7](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | 0.08 [-1.22, 1.44] | 0.80 [-0.23, 2.05] | 1.21 [-1.00, 3.52] |
| [7B full7](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | 0.08 [-1.78, 2.17] | -0.72 [-1.81, 0.46] | 1.53 [-1.55, 4.64] |
| [7B easy1](../results/skills/spider/learn348/teach354/options360/dev_7_3541_loss/summary.csv) | -0.56 [-2.04, 1.09] | -0.72 [-1.73, 0.36] | 0.96 [-1.35, 3.37] |

### Findings

The longest program costs 4.98 points at 1B and 3.70 at 7B. The shortest saves some training tokens and has little detectable effect on downstream success. Random changes cost 2.41 points at 1B, with an uncertain effect at 7B. The hardest according to the recipient's mean token loss decreases 1B by 3.86 points. At 7B the analogous change is +0.16 points. Neither mean nor total likelihood reliably improves over the submitted answer. The [matched question count alone](354_results.md) does not determine training value. The total number of output tokens, style, difficulty, and semantic validity on other possible databases may all change. No randomized effect of length alone is established. In particular the long programs consumed about 20% more output tokens and there was no fixed token budget comparison.

The 7B short decode initially failed in cuDNN attention. The H100 retry exceeded memory during training. A complete run under the same configuration on another H200 was graded. Both partial runs were excluded. [Ledger](../QUEUE.md).
