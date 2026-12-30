# Can we learn about selection errors from problems where both answers are right?

30 December 2026 UTC · Development record on ICE · [design](../PAPER_V4_CAMPAIGN.md) · [field amendment](../prereg/v4_recognition_field.md) · [protected submission](../paper/safe-submission/README.md)

**Best lead.** On APPS, OLMo 3.1 32B selected the correct program 215/269 times with it first and 215/269 times with it second. The two equal accuracies hide **66 decisions that changed correctness**. Reversing only the numerical labels exposed an 82.5 pp gap. The preference on MATH ties failed to predict the direction. [See the cross-domain experiment](#a-direct-counterexample-on-apps) and [all tables](V4_RECOGNITION_TABLES.md).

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

For planning a different experiment, suppose each independent problem supplies one paired indicator difference per fit. Give that difference variance 0.10 at equality, correlation 0.5 across fits for the same question, and add a separate 2 pp fit component. For k fits on n independent questions, use variance 0.10 × [1 + 0.5(k − 1)] / (nk) + 0.02²/k. Under this illustrative model, 80% power for **one** preservation requirement at equality requires a standard error no greater than 0.03 / (1.645 + 0.842). Using unrounded normal quantiles gives 916 questions at five fits, 589 at eight. These are hypothetical independent disagreements, not total prompts or views. Requiring multiple endpoints and both students changes the calculation.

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

## Testing whether a tie diagnostic predicts actual errors

Ordinary lists always put number 1 in the first position. To separate the two, present the same two answers in both orders with both numberings. Let `a, b, c, d` be accuracies with the passing answer in (first, 1), (first, 2), (second, 1) and (second, 2). Define

~~~text
P = (a + b − c − d) / 2                  physical position advantage
L = (a + c − b − d) / 2                  numeral advantage
ordinary gap        = a − d = P + L
reversed-number gap = b − c = P − L
~~~

These equalities hold for any response surface on complete four-view blocks. They require no linearity assumption. They do **not** imply that a model's `P` and `L` on tied solutions predict its response on mistakes. The additional, falsifiable idea is that a verifier facing errors sometimes relies on the same relative mix of cues as on ties. Multiplying both components by a common factor preserves the ratio of the two gaps.

We [recorded the six directional and three conditional predictions](../prereg/v4_recognition_transfer.md) in commit `f3d4a69f` before the first crossed public job began. We already knew D0 outcomes including conflicts. The same signs and ordering were specified for [APPS](../prereg/v4_recognition_apps_transfer.md) before observing the public contrasts. Both are exploratory, and the conditional magnitude prediction uses ordinary accuracy gaps on the target distribution. Neither is an independent confirmation campaign.

- **GenSelect.** The same 512 paired problems used in the question diagnostic. Every retained pair has one success, and the original public comparison favored it. Our [five-model test](../prereg/v4_recognition_public_choice.md) evaluates the released candidates under our anonymous selection interface. It cannot reproduce the public trainer or historical serving process.
- **APPS.** We reused the archived function panel and checked the old program and grade digests. Excluded 18 registered test-overlap groups, five capped outputs and 39 identical programs. Among the resulting 738 pairs, 152 had two successes, 317 had none and 269 exactly one. Of those 269, 70 had two programs that passed the first two checks, and 189 had two that executed on the entire suite without errors. No hidden test outcome or source name was given to the collector. The problem statement may itself include examples. Execution correctness is relative to this test suite.
- **What counts as an error.** Each model sees two candidate solutions, with a forced choice between legal indices. Primary scores include the termination token. Check the first token both with and without the legal-choice constraint. An invalid first token counts as an error in the unrestricted check. The tested decision is a selection. A model writing its own program could beat a perfect selector.
- **A cheap potential intervention.** [Estimate one offset](../prereg/v4_recognition_offset.md) from historical MATH comparisons by averaging the ordinary log odds for answer 1 across both orders, then taking the median across pairs per bank. Freeze the average of bank medians. Subtract it from the log odds for answer 1 at serving. Compare against equally many unlabeled examples, a larger unlabeled archive, in-domain cross-fitting and pooling multiple orders. The offsets from ties versus equally sized ungraded panels are 1.47 vs 1.03 for Mistral, 7.52 vs 4.64 for OLMo and 10.00 vs 5.16 for Qwen. These are log odds, not percentage points. [Frozen estimates](../results/v4/recognition-2/offset.json)

### A direct counterexample on APPS

On 269 problems with exactly one passing program, **OLMo 3.1 32B selected the passing program 215 times when it came first and 215 times when it came second** under ordinary numbering. Its marginal accuracy gap is exactly zero. Reverse only the printed numbers and those counts become **262 and 40**. An audit of the original marginal gap misses a dependence that is easy to expose with two more views. A [post hoc count of paired decisions](../results/v4/recognition-2/transitions.json) confirms the cancellation under **ordinary numbering alone**. Of 269, OLMo was correct in both orders on 182, wrong in both on 21, correct only when the passing answer came first on 33, and correct only when it came last on 33. Thus 66/269 (24.5%) switched correctness. Even on the 189 problems where both programs ran without errors, 49 switched. These changes are directly detectable by a question-level order consistency check. We cannot claim that every conventional diagnostic would miss them.

| Collector | Ordinary gap, pp | Reversed-number gap, pp | Reversed gap when both execute | Reversed gap when both pass the first two checks |
|---|---:|---:|---:|---:|
| Mistral Small 24B | +34.9 | +40.1 | +37.0 | +54.3 |
| OLMo 3.1 32B | 0.0 | +82.5 | +84.7 | +88.6 |
| Qwen3-14B | −17.7 | +96.7 | +96.8 | +94.3 |
| Questions | 269 | 269 | 189 | 70 |

OLMo's two components are +41.3 pp for position and −41.3 pp for the numeral. Qwen's are +39.5 and −57.2 pp. This is a description of the four observed cells. It cannot by itself determine whether the model misread the mapping, preferred a number or assigned trust to an earlier program. The reversed layout is a controlled stress test. It is an unusual interface, and we do not know how often real users encounter it.

The effect is consequential for these selectors. OLMo's single-success accuracy falls from 79.93% to 56.13% and Qwen's from 80.39% to 51.67%. Their ordinary one-view scores over **all** 738 pairs are only 49.73% and 49.90%. Phi-4 alone earns 404/738 (54.74%) and the perfect selection ceiling is 421/738 (57.05%). Neither pooling both ordinary orders nor pooling all four displays surpasses that single solver here. The simple best-solver baseline remains important.

The proposal strengths are highly unequal. Phi-4 passes on 252 of the 269 disagreements, Granite on 17. This severely limits practical headroom. OLMo changes 60/252 decisions where Phi-4 passes, split 29 versus 31, so most of the cancellation occurs even with the passing source held fixed. Claims about other proposer mixtures need new evidence.

This fails the forecast from MATH ties, most visibly for OLMo. Even on APPS itself the both-pass pairs differ from the single-success pairs. On 152 APPS ties, OLMo chose the physically first program 60.9% under conventional numbering and 65.1% after renumbering. A stress test with one type of candidate set cannot certify safety on another. The APPS and math comparisons also differ in proposer distribution, prompts and selection. The difference cannot be attributed uniquely to subject matter.

### What transferred and what failed

![Ordinary versus reversed numbering on MATH ties, GenSelect and APPS](figures/v4_recognition_transfer.png)

[Vector figure](figures/v4_recognition_transfer.pdf) · [Full tables and control readouts](V4_RECOGNITION_TABLES.md) · [Forecast errors](../results/v4/recognition-2/transfer.json)

**The prediction failed in both domains.** Primary legal-choice scoring got 4/6 signs on the GenSelect sample and 3/6 on APPS. The proposed ordering failed twice. Mean absolute error for the predicted reversed-number gap was 67.1 pp for GenSelect and 68.4 pp for APPS. Simply predicting no change from the ordinary gap did better at 60.1 and 67.3 pp. These are descriptive summaries for three teachers. The MATH tie profile alone is a poor deployment forecast.

**One pattern does repeat.** On GenSelect Qwen3-14B switches from a −27.3 pp first-position disadvantage under ordinary numbering to a +99.4 pp advantage under reversed numbering. On APPS the corresponding figures are −17.7 and +96.7 pp. The unrestricted top token gives +99.4 and +96.7 pp in the reversed layout. The large switch survives removal of the termination score and of the forced binary comparison. Small effects are less stable. OLMo 3.1 32B's reversed gap on GenSelect is +2.1 pp [−3.1, 7.2] under primary scoring and −4.9 pp [−10.2, 0.4] on the unrestricted top token. Both intervals include zero. Treat that direction as unresolved. The smaller readers had no transfer predictions. Both reproduced the independently batched ordinary scores exactly on all 1,024 math presentations each.

**Calibration can make things worse.** The one-call historical tie correction reduced accuracy in all six teacher–workload cells. On GenSelect the changes ranged from −1.3 to −13.2 pp, with Mistral's interval spanning zero. On the full APPS workload they ranged from −6.5 to −10.5 pp. It also lost to matching the sample size without checking whether answers passed. In contrast, scoring both ordinary orders, mapping back to candidate identity, and pooling log odds improved the point estimate for all six cells. This costs a second scored comparison. Four views did not uniformly improve over two. The [fixed-offset test](../results/v4/recognition-2/offset-eval.json) and the [primary data](../results/v4/recognition-2/choice.json) suggest checking the actual deployment distribution before applying a historical correction.

## What should change in the paper?

Keep the causal training manuscript intact. The new evidence is strongest as a **test of what a collection rule means**, not a demonstration that training damaged mathematical reasoning. The original controlled paper establishes what historical assignment can teach. This wave establishes a complementary fact about unadapted selectors. Even when aggregate pass rates are identical across slot order, the actual solutions a teacher accepts can depend strongly on presentation. A convention learned from ties may be a poor guide to behavior when one answer is wrong.

A possible opening is *What Do Agents Learn When Both Answers Are Correct?* Follow it with the 215/215 example, the 33/33 cancellation, and the prediction that failed. An ordinary swap already changes real decisions. Reversing labels reveals how those changes can grow, but its artificiality makes it unsuitable as the only evidence of practical harm. The [reviewers](../reviews/v4/campaign/spotlight/README.md) asked for consequences in credible training workflows. The new data still do not link a particular teacher's errors to downstream learning in a native pipeline.

### Next decisions, in order

1. **Separate a cue preference from a mapping failure.** On a separately registered development sample, give the same inputs two independent addresses. Compare conventional numbering, explicitly labeled IDs in a random order, letters, and an unchanged output-vocabulary control. Require the selector to reproduce a specified ID for a highlighted answer in each layout. Include exact-answer matching and an explicit instruction audit. If the gap is explained by interpreting the request as ordinal position, report that boundary. Do not infer trust in a displayed source.
2. **Test an actual consequence under ordinary numbering.** Compare the per-problem pair of acceptance outcomes. In the 33/33 case, a policy can have perfectly balanced aggregate counts while tracking which content was shown where. On fresh proposal banks, separate row-level assignment from the marginal count using the existing logged, randomized-with-restored-counts and balanced treatments. Compare with a policy that already pools the two ordinary orders. Verify independent task accuracy and costs, including the best available solver. This is the link back to the safe manuscript's matched learning intervention.
3. **Rebuild evaluation support before training.** Preserve the failed D0 decision. Plan a separate long-generation pilot, with eligibility fixed before scoring, and an independent set of naturally finished wrong answers. Exclude these 512 GenSelect groups from every future protected sample and do not double-count alternate generations. Revisit actual power for clustered changes across tasks, students and fit seeds. Do not reallocate the reserved MATH training or test groups. If the necessary candidate support is unavailable, retain a measurement study and close the damage claim.
4. **Preserve the external validity bar.** A native collection and trainer trace, semantic rewrite checks and a replication beyond these candidate distributions are still missing. The stronger result would show that a policy learned from ordinary verified records affects future errors on unseen workloads, and that an affordable intervention prevents them. The present evidence supports none of those training claims by itself.
