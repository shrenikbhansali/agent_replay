# What can change while every answer stays the same?

**Paper 1 submission choice** · The expanded training paper below is [draft D, pinned with its reviews and replacement criteria](../safe-submission/README.md).

**29 December 2026 · Two working editions on `acl-v4`**

**[Next revision and experimental priorities](../../PAPER_V4_OUTSTANDING.md)** · [Post-review evidence and strategy memos](../../reviews/v4/outstanding/README.md). Both reviewers recommend bringing the inference-time exchange and the symmetric control into the training paper’s main text. Keep the editions below as reviewed.

| Active original from `e376c19` | Working edition with later experiments | Where the scientific claim grows |
|---|---|---|
| [One Token of Training Credit Can Decide When a Model Copies the Wrong Program](../one-token/branch.pdf) | [Read the paper](training.pdf) · [Source](training/training.tex) | Section 5 follows the same intervention into the computation of an absent answer and through another learner. Sections 7–8 test complete tasks and released training lists. |
| [Every Ranking from the Same Answers](../every-ranking/matching.pdf) | [Read the paper](ranking.pdf) · [Source](ranking/ranking.tex) | Section 8 follows a ranking through model selection to outcomes on other questions. Section 9 examines a second choice a user of a benchmark might make, how many candidates to score. |

The original directories contain exact copies of the editable papers and PDFs. Each original received 4 from Codex and 3.5 from Claude in the [first independent reads](../../reviews/v4/VERSIONS.md). Both working editions received the same overall scores in a [fresh blind round](../../reviews/v4/extensions/README.md). The linked report separates the initial ratings from subsequent checks. Preserve the [intermediate training](../branch/), [arithmetic](../calculation/), [teaching](../relay/), [evaluation](../matching/) and [shuffle](../shuffle/) drafts. Later experiments answer questions that were open when the originals were written.

## Scientific direction

**Lead with training.** When a verifier accepts two solutions, which future errors can a training pipeline teach without ever giving a wrong answer on those examples? This version can trace a particular error to a single training decision, change the number the model computes by changing an operand, and follow the preference into another model through verified replies. It also has a test on a real collection. These pieces answer different parts of the question. Keep the original program result as the cleanest identification.

The evaluation paper has a separate contribution. A benchmark can permit any ranking while its winner remains highly predictable under ordinary sampling. A decision maker needs to know which freedom actually changes the outcome of a later task. Keep the sharp construction, quantify the chance of change and finish with the cost on new prompts within the benchmark.

The shared idea is that counts of inputs and outputs omit how they are associated. The training intervention assigns a target to a display. The evaluation intervention assigns an opponent to an answer. Each paper has its own outcome and proof obligations. The data do not establish a general loss of knowledge or diversity over generations.

## Training evidence

**The same intervention goes beyond copying.** On programs, the paired failure occurs on 456 of 957 problems in at least one model and seed pairing, falling to two problems when the intervention moves one token later. On mathematical problems the model sees two expressions. Neither final value is present as a numerical literal. We change credit at the first disagreement between two correct sequences of intermediate values.

* Across Qwen3-8B and OLMo 3 7B on GSM8K, SVAMP and TabMWP, the half-difference in order gaps is 20.7–45.4 percentage points when writing all results and −0.8 to +3.9 when asked for the answer alone. This statistic measures sensitivity to training. It is distinct from a gain in mean accuracy. See [the six panels](../calculation/tables/path.tex), [paired intervals](../calculation/tables/ci_path.tex) and [operand edits](../calculation/appendix.tex).
* On 625 of 5,544 problem, model and fit comparisons both writers give the correct and predicted incorrect results in opposite positions. The mirror pattern occurs eight times. In 240 cases both writers also solve the problem independently and execute both expressions correctly in isolation. Selecting a position and executing the expression is sufficient. There is no evidence here that a writer combined two plans.
* With OLMo teaching Qwen, the two students get **54.9% and 55.5%** across all 1,319 GSM8K problems averaged over orders. Yet on 247 conflicts the gain from putting the right calculation first is **+59.0 and −49.1 points**. Both teachers supplied the same multiset of verified traces per retained question. This is a joint filter designed to isolate the assignment. The full data include [both transfer directions](../calculation/tables/crosspos.tex), [all tasks before conflict filtering](../calculation/tables/crossfull.tex) and [the selection protocol](../calculation/cross.tex). The similar aggregate scores are descriptive. We did not test equivalence.
* The [update-size control](../calculation/auditnotes.tex) matters to the theory. When the local change in gradient or optimizer update is matched, zero of twelve comparisons in each domain establish the planned advantage. A single token can suffice at ordinary strength. We have no evidence that its location makes it uniquely efficient per unit update.

**What is actually in a public collection?** [GenSelect](../calculation/public.tex) provides real candidate lists, recorded selections and answer keys. Of 2,048 retained training lists, 753 had multiple passes. The recorded teacher selected the first pass 57.1% of the time, compared with 40.1% for uniform choice. Quality or style could explain that difference.

We changed the input by reversing the passes within their own slots, keeping every teacher reply, failing solution position and slot grade fixed. The intervention is ours. The 640 test questions retained the released display, each with exactly one pass chosen by the public teacher. This selected population and our own writer training recipe limit extrapolation.

| Writer | Base | Recorded | Reversed | Paired change, nominal 95% interval | Changes by fit |
|---|---:|---:|---:|---:|---|
| Qwen3-8B | 50.16 | 51.35 | 54.58 | +3.23 [+0.78, +5.68] | +3.91, +2.34, +3.44 |
| OLMo 3 7B | 53.13 | 45.63 | 46.46 | +0.83 [−2.50, +4.17] | +2.50, +1.09, −1.09 |

The original-order measure was recorded in the [plan](../../prereg/v4_pass_order.md). Its prominence here is retrospective. The joint test on the two extreme positions failed for OLMo. The restricted numerical grades span zero for both models. On these lists more than 96% of outputs reproduce a supplied solution. The public experiment supplies practical context, while the arithmetic intervention establishes computation beyond copying.

* Redrawing just the first disputed label at the observed exposure changed the order gap by only 0.5 and 0.6 points. This is weak evidence for that particular repair on this source.
* On [256 disjoint lists](../../prereg/v4_pass_length.md), the effect of training order on the correct-first versus correct-last gap was **26.17 and 30.47 points larger** with the full list than with one retained distractor on the same problem. The mean of those two extreme accuracies fell by 4.36 and 3.65 points. Competition, distance and length change together.
* The [complete program workloads](../branch/tables/practical.tex) use three paired fits. Sharing credit for one label raises the lower of two order accuracies by 1.3–3.1 points. Four of six comparisons pass the combined test on robustness and mean accuracy. No panel establishes superiority over resampling a complete passing reply. The collector's rule was imposed.

## Evaluation evidence

The [original paper](../every-ranking/matching.pdf) certifies all 13! rankings on the GPQA pair test with score access. In contrast, the released runner-up beats the winner with probability about 1.4 in a million under uniform legal reassignment on that full panel. Those two statements describe different experiments.

**New analysis of an actual selection decision.** Two labs use the same prompts, models and scores. Draw an independent legal pairing file for each lab. Each picks a model on four folds, then uses it to select from the same 32 responses on the fifth. Compare outcomes on identical test rows with common random tie breaking. Keep repeated prompts together. This is a retrospective simulation from public scores. All these tasks were previously seen in aggregate.

| PPE task | Labs choose different models | One passes and the other fails, all test rows | Accuracy with a random file | Accuracy after averaging all legal assignments before selection |
|---|---:|---:|---:|---:|
| IFEval | 25.59% | 6.91% | 64.45% | 64.77% |
| GPQA | 2.81% | 0.95% | 47.93% | 48.03% |
| MATH | 0 observed | 0 observed | 59.38% | 59.38% |
| MBPP+ | 0 observed | 0 observed | 81.46% | 81.46% |
| MMLU-Pro | 0 observed | 0 observed | 75.98% | 75.98% |

Twenty repetitions of five-fold evaluation use 1,024 common files per task. They share examples. These rates measure exposure to the choice of opponents, not independent population samples. A change in grade is two-sided. Averaging over legal assignments removes a source of randomness and yields a small change in mean success. See [all five selection rules](ranking/heldout.tex), [the exact disagreement calculation](ranking/selection-details.tex) and [anonymous fold summaries](crossfit.json).

**Budget selection is a separate result.** In the [best-of-K study](../../prereg/v4_curves.md), sharing random orders across rows versus drawing them independently never changed the top model. The primary hypothesis failed. In a retrospective comparison we looked at choosing and reporting a peak on one draw versus reusing the maximizing budget on a fresh random order of the same responses. Under the published shared ordering, 11 of 390 pair orders change, ten clear the simultaneous Monte Carlo threshold and no winner changes. On MBPP+, all four models whose best fixed budget is one reverse their complete ranking. All four trail the leader. This is about expected scores, with no assertion that an archived leaderboard actually reversed. [Task counts](ranking/tasks.tex) · [Model scores](ranking/quartet.tex) · [Analysis](ranking/replication.tex).

**A separate reproducibility check.** On GPQA, [rescoring with a different implementation](../../results/v4/matching/swap/repeat/repeat.json) preserved all 720 full orders when every adjacent gap was protected and only 13 when the lead alone was protected. [Changing the instruction](../../results/v4/matching/swap/repeat/instruction.json) preserved just four full orders under the first design. This tests the portability of constructed comparisons.

## What would change the ambition of each paper?

1. [ ] **Training on an actual collection.** Freeze a second release or source before opening its outcomes. Keep naturally occurring ties, singleton successes, teacher mistakes and lists with no pass in the evaluation population. Compare logged order, independent random display after verification, the fixed-target reversal as a diagnostic, one-label sharing and whole-target resampling. Report an unadapted model, a strong independent selector, execution where available and compute-matched baselines. Score the recorded order and fresh deployment orders separately.
2. [ ] **A prediction that can fail.** Use the collector's acceptance rates and how displays predict verified targets to forecast the direction and size of error changes by source and list size. Lock predictions before fitting new writers. Compare with length, solo ability, raw position frequency and direct evaluation on an equal-budget pilot. Test a new family and a larger reader alongside Qwen and OLMo. Require out-of-sample improvement in error prediction and a better deployment decision.
3. [ ] **Unconstrained output.** Use independent grading of ordinary explanations or program repairs where a correct result must be produced. Track the wrong computation after an operand or fragment edit. Estimate the effect on all eligible requests, on conflicts, and with no proposals. Evaluate the second learner after standard acceptance filtering without requiring jointly matched replies. The matched version remains the mechanism control.
4. [ ] **Evaluation outside this archive.** Freeze the decision rule, prompt groups, candidate budget and pair sampler on another scored release. Look for a case where the ranking is close enough to matter without using scores to pick opponents. Compare grade changes and mean utility under independent generators and test prompts. Measure the cost of averaging opponents or choosing a second comparison for joint judges.
5. [ ] **Publication decision.** Prefer training if the intervention predicts concrete errors beyond a prescribed output format and the collection study identifies where that matters in natural use. Put evaluation first if its decision result transfers to an independent collection and changes how a lab should spend a fixed evaluation budget. Report even stable winners. Judge the next complete manuscripts in fresh independent first reads.

## Reproduce

The originals are frozen. The working editions override individual sections and reuse unmodified inputs from [branch](../branch/) for the corrected three-fit program analyses, [calculation](../calculation/) for arithmetic tables and [every-ranking](../every-ranking/) for the evaluation paper. Build from this checkout. The scripts expect NumPy, Python, Poppler and the same TeX environment as the originals. Set `V3_INPUT_ROOT` for another TinyTeX root or `ACL_DIR` for another path to the ACL style files.

~~~bash
cd paper/extensions
bash make.sh verify
bash make.sh all
~~~

The default check reconstructs the GenSelect analysis and the budget comparisons from 15 tracked inputs, verifies the fold calculations, and compares the rendered table rows. The PDF build checks log warnings, unresolved references and main-text length. Run `bash make.sh verify` separately in `paper/branch`, `paper/calculation`, `paper/one-token` and `paper/every-ranking` for inherited exhibits.

With the local PPE data and archived draws available in `.bench/oral/ppe`, run `python3 crossfit.py --raw` and `python3 practice.py --raw` here. The former needs the [public PPE cache](../../demo/matching/ppe.py) and pandas. The latter additionally checks the saved Monte Carlo runs in `curves/study`. Neither fetches data or trains models. The `--write` flag is for regenerating the checked records. Only aggregate outcomes enter this directory.
