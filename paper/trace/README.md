# Auditing Preference Labels from One Layer of a Language Model

[Read the working draft](trace.pdf) · [Run the small public audit](../../demo/preference/README.md) · [See the campaign decisions](../../PAPER_V4_PLAN.md)

The motivating case is a public conversion of HelpSteer. On the unambiguous strict pairs we can reconstruct, the response in `chosen` is always the lower of the two by the published score. The interesting question is which direction was learned. This paper distinguishes what the source file says, what can be recovered from an output matrix, what full likelihoods show on exact pairs, and what one can expect when ranking new answers.

## Rebuild

From the repository root, use `bash paper/trace/make.sh check` with Python, NumPy, Matplotlib, pdflatex, BibTeX, pdfinfo and pdftotext. Set `ACL_DIR` to the ACL LaTeX style directory if it is not available in the project or the adjacent original checkout. The local build uses the original installation of TinyTeX. The directory `build/` is disposable.

- `python3 paper/trace/audit.py` reads only the aggregate results with the Python standard library. It checks source counts, matching decisions, direction, the relation between model and file, agreement panels, precision and four-answer summaries.
- `bash paper/trace/make.sh verify` also checks the exhibits and [manifest](evidence.json). The PDF figure hashes depend on the local graphics stack. To intentionally rebuild the exhibits and replace the manifest, use `bash paper/trace/make.sh all`, inspect the diff, then rerun the check.
- `bash paper/trace/make.sh pdf` only typesets the current exhibits. The checked build requires a clean log, cross-references and conclusion, limitations and ethics by page eight.

## Evidence map

| Question | Evidence and limits |
| --- | --- |
| Did the publicly released comparison file choose minima? | [Reconstruction](../../results/v4/history/orientation.json), [reproduction instructions](../../demo/preference/README.md). Preserve the original scoring definition, ties and exclusions. The export alone cannot establish what was loaded during training. |
| Which model matches which file? | [First seven](../../results/v4/history/head_readout.json), [next ten](../../results/v4/history/second.json), [independent calculation](../../results/v4/history/second_independent.json). The original assignment misses three in the second panel. Signed matching uses calibration. The [anonymous version](../../results/v4/history/unmatched.json) is retrospective. |
| Does the model track which of two identical text pools supplied the winners? | [Conflicting labels](../../results/v4/history/conflict.json) and [source-matched controls](../../results/v4/history/zephyr_trace.json). These expose limits of treating a policy as an exact record of a file. |
| Which answers gained likelihood relative to the specified SFT reference? | [Full-model comparison](../../results/v4/public_orientation/public_main.json), [reconstruction](../../results/v4/fine/bf16/independent_orientation.json), [higher precision](../../results/v4/fine/fp16/orientation_help.json). An additional sibling bank failed a numerical check. Hold its results until a [replacement check](../../prereg/v4_precision.md) passes. |
| Does adding options help? | [Four-answer analysis](../../results/v4/lists/tulu_bf16_1.json). Enumerate all subsets and keep the prompt fixed. A short-answer heuristic gives very similar ratings. This is a reranking test on supplied answers. It does not measure the quality of unconstrained generations. |

## What would change the paper?

First, run the [cross-family retrieval test](../../prereg/v4_wide.md), keeping the [extra comparisons](../../prereg/v4_wide_checks.md) and [unsigned-frequency estimator](../../prereg/v4_unigram.md) separate. Require evidence outside one shared vocabulary for generality. Second, train from the same starting policy under opposite strict labels on [short](../../prereg/v4_orientation_trial.md) and [complete](../../prereg/v4_complete_context.md) contexts. Third, test whether the [effect of more options](../../prereg/v4_lists.md) travels to [a different benchmark](../../prereg/v4_rb2.md) and whether answer length accounts for the change. Keep a narrow model audit if these tests fail.

The companion [hidden-order paper](../implicit/README.md) uses matched **ties**. It makes a separate causal claim about training. The [allocation](../v4/) and [credit](../credit/) manuscripts address solver substitution and selection respectively.
