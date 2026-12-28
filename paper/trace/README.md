# Which Answer Lost? Auditing Preference Labels in Released Language Models

[Read the working draft](trace.pdf) · [Review label changes](../../demo/preference/REVIEW.md) · [Audit the public files](../../demo/preference/README.md) · [See the campaign decisions](../../PAPER_V4_PLAN.md)

Two public preference files sometimes contain exactly the same question and answers and choose opposite winners. A contrast of two released 13B policies gets the direction right on **2,856 of 2,859** such pairs. It also locates disagreements without seeing any preference labels. We ask how far that evidence reaches. Can a policy pick out a rejected answer among equally rated alternatives? Can a change in a dataset version reverse a model ranking? Does a policy that fits inverted labels also choose poorly on new questions?

## Rebuild

From the repository root, use `bash paper/trace/make.sh check` with Python, NumPy, Matplotlib, pdflatex, BibTeX, pdfinfo and pdftotext. Set `ACL_DIR` to the ACL LaTeX style directory if it is not available in the project or the adjacent original checkout. The local build uses the original installation of TinyTeX. The directory `build/` is disposable.

- `python3 paper/trace/audit.py` reads only the aggregate results with the Python standard library. It checks source counts, matching decisions, direction, the relation between model and file, agreement panels, precision and four-answer summaries.
- `bash paper/trace/make.sh verify` also checks the exhibits and [manifest](evidence.json). The PDF figure hashes depend on the local graphics stack. To intentionally rebuild the exhibits and replace the manifest, use `bash paper/trace/make.sh all`, inspect the diff, then rerun the check.
- `bash paper/trace/make.sh pdf` only typesets the current exhibits. The checked build requires a clean log, cross-references and conclusion, limitations and ethics by page eight.

## Evidence map

| Question | Evidence and limits |
| --- | --- |
| Can two models identify a discrepancy in labels? | [Protocol](../../prereg/v4_sibling.md), [five-model results](../../results/v4/fine/fp16/sibling_all.json), [joint decisions](../../results/v4/fine/fp16/joint_labels.json), [margins and review budgets](../../results/v4/fine/fp16/geometry.json). Precision among the top 10% depends on the disagreement rate in this particular pool. |
| What if a file never compared those two options? | [Broader audit](../../results/v4/fine/fp16/review_budget.json), [tool](../../demo/preference/REVIEW.md). Adding 11,484 unpaired alternatives brings the precision of flagging every sign disagreement down from 98.75% to 43.79%. Prioritizing high margins finds 1,262 reversals in 1,348 reviews. The population mix is diagnostic. |
| Does the release of the test data matter? | [Reconstruction](../../src/v4/split_reversal.py) combines the [October](../../results/v4/history/negative_main_3.json) and [revised](../../results/v4/history/policy.json) analyses into [symmetric panels](../../results/v4/history/split_reversal.json). Agreement with the benchmark flips by 22.34 points. The tests share 201 eligible questions and differ in grades and alternative answers. The [pair exclusion check](../../results/v4/history/split_current.json) still gives +8.26 points after removing exact and reversed comparisons. Of the 1,191 remaining revised comparisons, 929 reuse a winning answer from October training. The comparison is retrospective. |
| Did the publicly released comparison file choose minima? | [Reconstruction](../../results/v4/history/orientation.json), [reproduction instructions](../../demo/preference/README.md). Preserve the original scoring definition, ties and exclusions. The export alone cannot establish what was loaded during training. |
| Which model matches which file? | [First seven](../../results/v4/history/head_readout.json), [next ten](../../results/v4/history/second.json), [independent calculation](../../results/v4/history/second_independent.json). The original assignment misses three in the second panel. Signed matching uses calibration. The [anonymous version](../../results/v4/history/unmatched.json) is retrospective. |
| Does the model track which of two identical text pools supplied the winners? | [Conflicting labels](../../results/v4/history/conflict.json) and [source-matched controls](../../results/v4/history/zephyr_trace.json). These expose limits of treating a policy as an exact record of a file. |
| Which answers gained likelihood relative to the specified SFT reference? | [Full-model comparison](../../results/v4/public_orientation/public_main.json), [reconstruction](../../results/v4/fine/bf16/independent_orientation.json), [higher precision](../../results/v4/fine/fp16/orientation_help.json). The earlier BF16 sibling bank failed a numerical check and remains excluded. Its [replacement](../../prereg/v4_precision.md) passes the FP16 reference checks. |
| Does adding options help? | [Four-answer analysis](../../results/v4/lists/tulu_bf16_1.json). Enumerate all subsets and keep the prompt fixed. A short-answer heuristic gives very similar ratings. This is a reranking test on supplied answers. It does not measure the quality of unconstrained generations. |

## What changes outside this series?

The [ten mixed-scale updates](../../results/v4/history/wide/matrix.json) weaken the general retrieval claim. Magnitude locates 5 of 10 mixtures, including none of the three Llama mixtures. The first divergent tokens alone give 8 of 10 in a predeclared secondary analysis. The [independent calculation](../../results/v4/history/wide/independent.json) agrees on all primary rankings. A [separate estimator](../../results/v4/history/wide/unigram.json) that infers direction from the starting output layer gives two wrong signs. The [matched token study](../../prereg/v4_first_vs_random.md) compares the first differences with other tokens on both series.

More directly relevant to the title, assigning second place as the negative has [opposing associations](../../results/v4/runner/fp16.json) with selecting the best answer and choosing a fallback. Evaluate a [randomized version](../../prereg/v4_fallback.md) with other backbones and independent questions. The [joint bootstrap](../../results/v4/history/split_joined.json) estimates the change in policy ranking across UltraFeedback versions and repeats it after removing unordered duplicates.

## What would change the paper?

First, train from the same starting policy under opposite strict labels on [short](../../prereg/v4_orientation_trial.md) and [complete](../../prereg/v4_complete_context.md) contexts. Second, test whether the [effect of more options](../../prereg/v4_lists.md) travels to [a different benchmark](../../prereg/v4_rb2.md) and whether answer length accounts for the change. Keep a narrow model audit if these tests fail.

The companion [hidden-order paper](../implicit/README.md) uses matched **ties**. It makes a separate causal claim about training. The [allocation](../v4/) and [credit](../credit/) manuscripts address solver substitution and selection respectively.
