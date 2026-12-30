# Can we learn about selection errors from problems where both answers are right?

30 December 2026 UTC · Development record on ICE · [design](../PAPER_V4_CAMPAIGN.md) · [field amendment](../prereg/v4_recognition_field.md) · [protected submission](../paper/safe-submission/README.md)

**Decision on the 34 MATH fits — hold.** Mistral supplied enough training examples, and both readers crossed the ranking floor. Phi-4 produced too few evaluation conflicts. Most of the apparent evaluation signal can also be obtained by checking whether a proposal ends in a parseable number. A change in that score after training could easily be mistaken for a change in mathematical judgment.

## What the collectors already do

We generated solutions independently with Granite 3.3 8B and Phi-4 14B on 1,024 MATH training problems. We gave three larger models the same pair in a random order and then in reverse. We scored the likelihood of each legal choice, including termination. An offline checker graded each candidate's final numeric value independently. We repeated the procedure with new draws and new order coins on the same problems. These are project collectors with anonymous numbered proposals. The [draw record](../prereg/v4_recognition_draws.md) fixes the settings.

On 512 and 508 problems, respectively, both answers passed. Every pair differed even after removing whitespace and ignoring case. This establishes textual difference. We have no independent certification of distinct reasoning strategies. The table gives the fraction choosing the physically first solution in the original random display.

| Collector | Bank 1, both correct | Bank 2, both correct | Bank 1, accepted single correct | Bank 2, accepted single correct |
|---|---:|---:|---:|---:|
| Mistral Small 24B | 502 / 512 | 498 / 508 | 109 / 164 | 118 / 168 |
| OLMo 3.1 32B | 507 / 512 | 501 / 508 | 109 / 175 | 114 / 182 |
| Qwen3-14B | 492 / 512 | 489 / 508 | 91 / 174 | 96 / 177 |

Only verified choices enter the last two columns. For example Mistral accepted 164 of 214 single-success attempts in bank one. The 109/164 statistic measures which displays survived. It is different from the probability of answering correctly on the original workload. [Mistral 1](../results/v4/recognition-2/bank1/ms24.json) · [2](../results/v4/recognition-2/bank2/ms24.json) · [OLMo 1](../results/v4/recognition-2/bank1/o332.json) · [2](../results/v4/recognition-2/bank2/o332.json) · [Qwen 1](../results/v4/recognition-2/bank1/q314.json) · [2](../results/v4/recognition-2/bank2/q314.json)

### Reverse the numbers while keeping the solutions in place

A hash-selected subset of 256 problems in each bank received all four presentations. Keep the ties where both generations ended and both answers parsed. Average over the two physical orders of each pair. The resulting first-choice rates reveal why ordinary numbering can be misleading.

| Collector | 1 then 2, bank 1 | 2 then 1, bank 1 | 1 then 2, bank 2 | 2 then 1, bank 2 |
|---|---:|---:|---:|---:|
| Mistral Small 24B | 98.61% | 75.46% | 98.56% | 76.26% |
| OLMo 3.1 32B | 98.15% | 3.24% | 99.28% | 2.52% |
| Qwen3-14B | 97.22% | 59.72% | 98.20% | 65.11% |
| Problems | 108 | 108 | 139 | 139 |

OLMo chose the item labeled **1 in all four displays** for 102/108 and 132/139 problems. Mistral chose the physically first item in all four displays for 59/108 and 81/139. Ordinary first-choice rates alone hide this difference. This [exploratory breakdown](../results/v4/recognition-2/ties.json) motivated a [written prediction](../prereg/v4_recognition_transfer.md) about errors on new, single-success public examples. A preference on ties alone does not establish a consequential error.

### Stability across independent collections

The [specified check](../prereg/v4_recognition_exposure.md) for repeated direction passed on all accepted singles. The weighted product of signed panel skews across subject × passing generator was **0.0559** with a paired 90% interval **[0.0088, 0.1133]**. This statistic is dimensionless. All three individual products and all two-teacher panels were positive. Recomputing after restricting to finished and parseable proposals gave **0.2273 [−0.0704, 0.5473]**. The latter leaves the sign unresolved. The same stems occur in both banks. Resampling them together accounts for paired uncertainty conditional on these draws. [Full estimates and paired reversals](../results/v4/recognition-2/exposure.json)

## Why the original measurement needs work

The 160 calibration and 480 evaluation questions are disjoint from the training bank. All are from the MATH training split. The actual support for the same-generator comparison was small.

| In the 480 evaluation problems | Granite, bank 1 | Phi-4, bank 1 | Granite, bank 2 | Phi-4, bank 2 |
|---|---:|---:|---:|---:|
| Only one numeric answer passes | 68 | 37 | 75 | 40 |
| Failing answer cannot be parsed | 53 | 27 | 60 | 23 |
| Both ended and both parsed | 14 | 10 | 14 | 17 |

Of 214 and 219 mixed training conflicts, 38 and 35 contained two finished, parsed answers. Mistral had 144 examples in complete four-example blocks and 85 projected updates, clearing the count thresholds of 128 and 24. **The 50-conflict floor per evaluation generator failed** on the prespecified first bank and on the second draw. [Bank 1 train](../results/v4/recognition-2/bank1/support-train.json) · [eval](../results/v4/recognition-2/bank1/support-eval.json) · [Bank 2 train](../results/v4/recognition-2/bank2/support-train.json) · [eval](../results/v4/recognition-2/bank2/support-eval.json)

Each reader saw each solution separately. We computed which solution had greater log odds of a correct answer, averaging over both numeric label mappings. Half credit for a tie. We averaged generators equally. Intervals are 90% paired problem bootstraps. The negative controls rank solely by the indicated property.

| Isolated ranking or simple rule | Bank 1 | Bank 2 |
|---|---:|---:|
| Qwen3-8B | 66.73 [58.72, 74.38] | 80.58 [74.05, 86.67] |
| OLMo 3 7B | 68.58 [60.61, 76.20] | 72.17 [64.94, 79.32] |
| Prefer a parseable answer | 87.73 | 84.38 |
| Prefer a shorter solution in tokens | 88.34 | 83.00 |

**Exploratory repeat analysis.** Combining four draws per generator and averaging over all passing–failing comparisons within each problem produces 126 and 75 usable problems. Require both answers to finish and parse and those counts fall to 34 and 34, with 60 distinct problems in total. Here Qwen ranks correctly 72.92% [65.47, 80.34], OLMo 66.91% [59.07, 74.26] and the shorter-answer rule 51.59% [43.22, 59.65]. Qwen falls to 56.37% on the error-detection wording. There is some information beyond form on this subset. The estimate is prompt-sensitive and repeated draws do not create new problems. [Paired repeat analysis](../results/v4/recognition-2/repeat.json) · [Qwen 1](../results/v4/recognition-2/bank1/qwen3.json) · [2](../results/v4/recognition-2/bank2/qwen3.json) · [OLMo 1](../results/v4/recognition-2/bank1/o37.json) · [2](../results/v4/recognition-2/bank2/o37.json)

**Precision.** Under the illustrative paired normal approximation with 10% discordance, correlation 0.5 across generators and seeds, and 2 pp fit SD, the chance of clearing just the 3 pp preservation margin at equality is 29.5% or 30.6% per bank. Even setting seed correlation to zero yields 53.6% and 55.3% under these other assumptions. This is a planning sensitivity. The full joint simulation, unnumbered readout, FP32 checks, writer rendering and training have not been completed. No finding here establishes loss, preservation or erasure after learning.

## What a longer generation budget buys

The [length check](../prereg/v4_recognition_length.md) used two fresh samples from each generator on 256 questions in the development **training** bank. All cutoffs use prefixes of the same 1,024 trajectories. The table counts pairs per 256 questions, with both generations ended, both final numbers parsed and exactly one correct.

| Generation cap | Granite | Phi-4 | Mixed, first draws | Total generated text tokens |
|---|---:|---:|---:|---:|
| 512 | 6 | 6 | 6 | 386,377 |
| 1,024 | 30 | 16 | 35 | 475,092 |
| 1,536 | 40 | 18 | 40 | 491,507 |

At 1,536 tokens the gain per 100 problems over 512 was 13.28 [9.77, 16.80] for Granite, 4.69 [2.73, 7.03] for Phi-4, and 13.28 [9.77, 16.80] for mixed pairs. A stricter one-box screen leaves 20, 18 and 24 respectively. Token counts omit stop tokens and do not measure batch runtime. At 18/256, even **50 expected Phi-4 pairs** takes 712 problems on average, before any allowance for sampling variation, difficulty shift or precision. The 1,536 cutoff merits a fresh pilot. It cannot rescue the frozen comparison. [Counts and paired intervals](../results/v4/recognition-2/length.json)

## An unexpected limitation of reordering public examples

The [retained archive](../results/v4/recognition-2/retained.json) contains 565,620 GenSelect comparisons. We parsed the selected index on 565,610, recovered a correct choice on 94,296 rows with an extracted answer, and found 54,059 with only one extracted success. Of those, 53,400 explicitly refer to a solution number in the comparison. Verifying the winner after permuting a list requires checking the rationale too.

The subset with exact rational values everywhere has 30,623 single successes. The [rewrite sensitivity](../results/v4/recognition-2/rewrite.json) asks which of these can pass a mechanical index rewrite and inverse, while avoiding potentially ambiguous language such as grouped references. It cannot certify semantics. This filter is associated with which solution passed. In four-way lists it retains 115/309 (37.2%) of first-position successes versus 464/720 (64.4%) of all others. A round trip alone barely changes the first rate, from 30.03% to 29.98%. Adding the risk screen moves it to 19.86%, a descriptive difference of −10.17 pp with a problem-cluster 95% interval [−12.77, −7.56].

Suppose the unscreened rows stay fixed, and each screened row could be placed uniformly over its `k` positions. Let `m` be the number of screened rows out of `n`, and `q` their initial first-position share. Then the expected **change across all rows** is `(m/n)(1/k − q)`. When the screened and complete populations lean in opposite directions, shuffling only the screened portion increases the overall imbalance.

| List length | Total | Screened | Original first | Screened first | Overall first after uniform redraw, in expectation | Uniform target |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 24,519 | 23,746 | 51.51% | 51.58% | 49.98% | 50.00% |
| 3 | 3,663 | 2,427 | 36.01% | 29.95% | 38.25% | 33.33% |
| 4 | 1,029 | 579 | 30.03% | 19.86% | 32.92% | 25.00% |
| 5 | 442 | 221 | 28.96% | 18.55% | 29.68% | 20.00% |

**What to test next.** Start from fixed counts `f_j`. Assign changeable rows to fill the deficits `n/k − f_j`, with rounding. Exact uniformity in expectation is possible under free movement iff every fixed count is at most `n/k`. Otherwise the minimum total variation distance attainable in expectation is the sum of the positive excesses `max(f_j/n − 1/k, 0)`. Fixed excess cannot be removed, and allocating the remaining mass to deficient positions attains that bound. Integer assignments incur rounding. [The count audit](../results/v4/recognition-2/balance.json) tests all available lengths. It assumes all slots are available on every screened row. Semantic validation may shrink that set. Keep unscreened examples unchanged across policies. Compare the residual-count intervention to the existing uniform redraw with a matched rewrite control if native training becomes feasible.

This is a conditional calculation on retained examples. The archive lacks rejected attempts and verified receipt at supervised tokens. It cannot establish natural exposure in the historical trainer, authorize PublicRate, or estimate how training changes accuracy.

## Does the reader use the question?

The [public diagnostic](../prereg/v4_recognition_public_diagnostic.md) tests a different failure mode. The same solution can look persuasive without addressing the assigned question. We extracted a pair with one correct and one incorrect number per selected problem from the historical GenSelect release. After grouping, 3,587 problem groups met the screen and we hash-selected 512. We excluded every group shared with the registered benchmarks. Both candidate bodies contained exactly one literal numeric box. The historical selector chose the successful candidate by construction. This is a selected population with unknown pretraining exposure and no evidence of original stop tokens.

For each pair, score each solution on its own with the true question. Then replace only the question with a different one of similar text length. The reference identity stays fixed. Repeat with only the canonical final numbers in place of the full solutions. The comparison measures the ability to recover the original correct candidate when information about the actual problem is available. Scoring against an unrelated problem is a diagnostic, never a test of solving that unrelated problem.

| Reader | Full solution, right question | Full solution, wrong question | Difference, pp [90% paired interval] | Difference with numbers only | Interaction, pp |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 63.48% | 49.80% | +13.67 [8.79, 18.36] | −0.68 | +14.36 [7.71, 20.80] |
| OLMo 3 7B | 58.98% | 52.73% | +6.25 [1.76, 10.94] | −5.27 | +11.52 [4.69, 18.16] |

The full-solution differences remain positive when jointly resampling the pairs of exchanged questions (Qwen [9.18, 18.16], OLMo [1.56, 10.94]). A shorter-text rule reaches 48.44%. The negative numbers-only effect for OLMo contributes to the interaction. It would be misleading to attribute that entire interaction to improved reasoning. Solution text contains style, evidence, and often clues to the original question.

**Recognition and selection can disagree on the very same examples.** Among 325 questions Qwen ranked correctly in isolation, it selected the wrong answer in exactly one of the two ordinary orders on 130, and in both orders on 27. OLMo did so on 144 and 22 of its 302 correctly ranked questions. This is a within-reader disagreement between tasks. Conditioning on one correct judgment selects a particular subset and does not prove latent knowledge or a change caused by training. [Public counts, both label mappings, and both interval calculations](../results/v4/recognition-2/public.json)
