# Which successful workflows does the learner discover?

[Design](338_transfer_pre.md) · [Archive exporter](../src/gifts.py) · [Recipient](../src/giftfit.py) · [CPU replay](../src/giftcheck.py) · [Scoring](../src/giftstats.py)

A strict positive-only learner whose training file contains no rejected proposals can benefit from a collector that learned from failure. With fixed-size archives, the result is clear on the Hugging Face split and weaker on multimedia. These are controlled workflow predictions on repeatedly used development data. Numbers in the table are differences in exact success in percentage points. No execution claim.

## Intervention

Each of the four settings starts from two collection streams with identical public inputs, ordering and first proposals. P uses only positive log likelihood for the workflows confirmed by the evaluator. B uses the likelihood of each binary response. Each has one attempt per training request. The collector exports approved workflows. A fresh recipient sees the same public unlabeled menus, its own pretrained representations, the selected archive and a fixed algorithm. The recipient never gets rejected candidate identities or optimized source states. Its training loss includes only approved workflows. The archive itself reveals which requests were accepted. This is not a privacy or information-hiding guarantee.

| Collector | P successes | B successes | Shared | P only | B only | Selected total per arm with length match |
|---|---:|---:|---:|---:|---:|---:|
| 1B multimedia | 615 | 630 | 574 | 41 | 56 | 611 |
| 7B multimedia | 699 | 714 | 667 | 32 | 47 | 692 |
| 1B Hugging Face | 453 | 552 | 373 | 80 | 179 | 447 |
| 7B Hugging Face | 601 | 667 | 516 | 85 | 151 | 597 |

For each match, keep every shared example and sample uniformly from the remaining examples to equalize the number approved in each of the four collection blocks. Length matching also conditions on the number of required tools. Uniform sampling removes any example, including shared examples, to match within blocks. Average each paired difference over the same fixed 24 draws for every development task, then bootstrap by required tool set, holding the histories fixed. The first arm has fewer successes in each later block, so one side often needs no thinning.

| Collector → learner | Full gap | Keep shared, match by round [95%] | SD across draws | Also match length | Uniform | Positive draws / 24 |
|---|---:|---:|---:|---:|---:|---:|
| [HF 1 → 1](../results/skills/graphs/gift338_1_1_h_v1_groups.csv) | 6.61 | 5.10 [3.07, 7.21] | 0.66 | 4.77 | 6.22 | 24 |
| [HF 1 → 7](../results/skills/graphs/gift338_1_7_h_v1_groups.csv) | 4.78 | 3.74 [1.98, 5.54] | 0.57 | 3.66 | 4.88 | 24 |
| [HF 7 → 1](../results/skills/graphs/gift338_7_1_h_v1_groups.csv) | 3.94 | 2.65 [0.88, 4.49] | 0.48 | 2.68 | 3.49 | 24 |
| [HF 7 → 7](../results/skills/graphs/gift338_7_7_h_v1_groups.csv) | 5.91 | 4.40 [2.51, 6.44] | 0.56 | 4.47 | 5.49 | 24 |
| [Media 1 → 1](../results/skills/graphs/gift338_1_1_m_v1_groups.csv) | 2.08 | 1.86 [0.34, 3.43] | 0.41 | 2.09 | 1.81 | 24 |
| [Media 1 → 7](../results/skills/graphs/gift338_1_7_m_v1_groups.csv) | 0.00 | 0.35 [−1.35, 2.04] | 0.33 | 0.23 | 0.13 | 17 |
| [Media 7 → 1](../results/skills/graphs/gift338_7_1_m_v1_groups.csv) | 0.23 | 0.61 [−0.70, 1.95] | 0.33 | 0.47 | 0.39 | 23 |
| [Media 7 → 7](../results/skills/graphs/gift338_7_7_m_v1_groups.csv) | 1.85 | 1.56 [0.13, 3.06] | 0.53 | 1.16 | 1.77 | 24 |

On HF 7 → 7, training on only the 516 shared demonstrations gives 38.12%. Adding 85 examples discovered only by P yields 38.40%. Adding 85 examples discovered only by B yields 42.80% on average. Another 66 examples from B bring this to 44.30%. On 1 → 1 the analogous sequence is 32.21%, 31.36%, 36.46% and 37.97%. This is a comparison of *which examples the same learner can use* under an explicit sampling intervention. The additional volume of the B archive accounts for 1.51 [0.52, 2.52] and 1.51 [0.54, 2.55] points respectively under that intervention.

The audit replayed all 672 distinct fits, recomputing every objective and development decision on CPU. All eight same-size full-archive fits reproduced the corresponding positive column of [337](337_results.md) without a single decision mismatch. The other direction and size pairs share development tasks and the same collector, so the draws and cells are dependent. Neither broad transfer across learner architectures nor repeatability on new collection streams has been established. See [339](339_deep_pre.md).
