# One Token of Training Credit Can Decide When a Model Copies the Wrong Program

[Read the draft](branch.pdf) · [Research plan](../../PAPER_V4_PLAN.md) · [Campaign](../../CAMPAIGN_V4.md) · [Input and exhibit digests](evidence.json)

This is the leading **mechanism** draft on branch `acl-v4`. It supersedes neither the original submission draft nor the separate [evaluation paper](../matching/README.md). [Credit](../credit/README.md) has different trained writers, enrollment and metrics. Combining their event counts would be incorrect.

## What is ready

- Three paired seeds on both primary writer families, trained separately on SQL and Python. The first-difference, next-token, suffix, whole-answer and opposing assignments use identical teacher-forced sequences. We verify complementary weight assignments before fitting.
- Three paired seeds at both endpoints of the prefix experiment. We assess tag choice, free programs, supplied tags and residual differences. Both tags can be legally paired with either program.
- Count events at both fit and distinct-problem levels. The three execution benchmarks give 957 conflicts. A joint event requires two successes without suggestions as well as the two opposing response patterns. On 392 of the conflicts both proposals pass visible screening. Under first-difference credit 205 of those 392 have at least one event where both mistakes reproduce the failing proposal.
- The nine larger-scale comparisons use one seed. The one-presentation results cover all three paired seeds. Sharing just the first disputed label meets the practical test in four of six panels. No panel establishes an advantage over whole-target redraw. Mistral 24B fails to produce useful unaided APPS solutions in the adapted pilot. The simple selection checks and the target redraw comparison are essential.
- All five strengths of association have a first-seed comparison. With [equal credit for whole programs](../../prereg/v4_heading.md), changing a heading flips all four grades in the predicted direction in 2,106 of 5,742 problem, family and seed observations across three fits. Zero switch in the opposite pattern. The three-seed replication of [exchanging a decision during decoding](../../prereg/v4_decode_exchange.md) swaps grades in 6,905 of 7,002 unequal pairs, compared with 357 one token later. It includes [numerical controls](../../prereg/v4_decode_replay.md). These are separate fits on the same questions. The intervention at inference can redirect a mistake and usually does little for average accuracy. In the [comparison to symmetric training](../../prereg/v4_redirection.md), the conditional exchange rates on 2,221 common events differ by 0.27 percentage points. The incidence of these distinct exact copies is much higher under opposed training.
- [Transfer](../../prereg/v4_evalplus.md) to HumanEval+ and MBPP+ uses a new proposer pair and three freshly fitted pairs per family and intervention. [Execution sensitivity](../../results/v4/evalplus/writers/fresh_stability_3s.json) checks a problem where programs with identical text yielded different grades across jobs. All 542 tasks remain in the primary evaluation.
- Further studies have separate protocols for [minority program credit](../../prereg/v4_minority.md), [decision probabilities](../../prereg/v4_decompose_heading.md), [logit comparisons in two orders](../../prereg/v4_two_orders.md) and [math derivations](../../prereg/v4_derivations.md). Results on those tests are outside this draft.

These are constructed interventions and reused research cohorts. No test of prevalence follows from the effect sizes. This project uses public research tasks and has no production performance claim.

## Check the main claims in a clean environment

The [anonymous supplement](supplement.zip) contains hand-written Python and SQL examples, the actual encoding and loss functions, and joint histograms of independent problem or database blocks. Extract it and run `python3 audit_writer.py` with NumPy. [Instructions and limits](../../demo/branch/README.md) include how to reconstruct input tokens with pinned local tokenizers. The program checks the four paired assignments, re-counts repeated and distinct mistakes, and resamples uncertainty for the 24 contrasts that fix one of the two training assignments. The resampling stream differs from the one used in the paper. This check assumes the underlying execution grades.

A [second anonymous package](lists.zip) reconstructs the public GenSelect experiment from the original training release. The [data and GPU instructions](../../demo/branch/PUBLIC_LISTS.md) include separate commands for the sample and label checks, adapter training, saved-generation rescoring and paired inference. The reconstruction tests membership and the training design without distributing prompts. The [original registration](../../prereg/v4_wild.md) and the [continuation comparison](../../prereg/v4_wild_factorial.md) specify separate decision rules. The second comparison was proposed after seeing the first pair of fits from each writer. This experiment addresses the possible consequences of a logged choice in a particular training recipe. It does not identify the decision rule used to make that choice.



## Check the paper from the clone

Run from this directory. The supplied aggregate JSON files and a Python environment with NumPy and Matplotlib suffice for evidence checks. The plots use DejaVu Sans. The PDF additionally uses the official ACL style, its bibliography style, a LaTeX installation including pdflatex and BibTeX, and Poppler. Set `ACL_DIR` to a directory containing the ACL style files if it is not already available in the adjoining research workspace. `references.bib` is shared with [Allocation](../v4/).

```bash
python3 audit.py
bash make.sh verify
bash make.sh check
bash make.sh review
```

The last command checks the line-numbered review build in `build/review/branch.pdf` while keeping the tracked preprint intact.

`audit.py` cross-checks the frozen protocols against the fit and execution records, training counts and source digests, reconstructs contrasts from absolute scores, and checks that problem and fit counts agree. `exhibits.py --check` regenerates plots and tables in memory, requiring the stored bytes to agree. `make.sh check` also compiles and checks for TeX warnings, missing references, page placement and overfull or underfull boxes. Byte-identical PDF figures require compatible Matplotlib, fonts and rendering dependencies. `bash make.sh all` intentionally regenerates the stored exhibits. Do not regenerate a manifest as a substitute for investigating a failed check.

These checks validate numerical and provenance relationships among the released reports. They cannot re-execute hidden local artifacts or attest to the semantic correctness of a program. The hand-written prose is reviewed separately.

## Full experiment map

The following modules are under [src/v4](../../src/v4). Use the project runtime, `PYTHONPATH=src` and the [ICE wrapper](../../jobs/v4_ice.sh) from the repository root. The complete rerun also requires access to the model checkpoints and local proposal banks documented by each protocol. No credential, model files, question-level records or generated code are distributed here. Use independent GPU and CPU allocations for a fit and its verification.

| Question | Protocol and training | Checks and outcomes |
|---|---|---|
| Which token? | [Protocol](../../prereg/v4_token_credit.md), `token_credit`, `token_design`, `name_run` | `report_token`, [aggregates](../../results/v4/token) |
| Which signal wins? | [Protocol](../../prereg/v4_opposition.md), `opposition` | `report_opposition`, [aggregates](../../results/v4/opposition) |
| Repeated events and grading | [Common controls](../../prereg/v4_name_credit.md) | `branch_events`, `branch_quality`, `mistral_check` |
| Which prefix? | [Protocol](../../prereg/v4_prefix_link.md), `prefix_grid`, `prefix_link` | `report_link`, `prefix_metrics`, [reports](../../results/v4/prefix_link) |
| What if each program gets half? | [Protocol](../../prereg/v4_heading.md), `heading_counts`, `heading_run` | `report_heading`, [reports](../../results/v4/heading) |
| Can an existing copy be redirected? | [Protocol](../../prereg/v4_decode_exchange.md), [amendment](../../prereg/v4_decode_replay.md), `decode_exchange`, `decode_plan`, `decode_data` | `report_decode`, `exchange_quality`, [reports](../../results/v4/decode_exchange) |
| Does this transfer? | [Plan](../../prereg/v4_evalplus.md), [preflight](../../prereg/v4_evalplus_reference.md), `plus_generate`, `plus_writer`, `plus_eval` | `report_plus`, `plus_sensitivity`, [records](../../results/v4/evalplus) |
| Is one label useful? | [Protocol](../../prereg/v4_single_pass.md), `single_data`, `single_pass` | `report_single`, `single_stats`, [reports](../../results/v4/single_pass) |

`First`, `Next`, `Later`, `All` and `Opposed` correspond to `fork`, `next`, `tail`, `all` and `opp` in the results. The suffix F or L refers to the first assignment except in the later-only or adjacent-token comparisons where it refers to the indicated treatment. The symmetric fit is `sym`. The grade field is `success` for SQL and `pass` for Python. Logged and shared policies are `raw` and `soft`. Draw is `lottery`.

[Job commands](../../jobs/v4_catalog.py) group the independent comparisons. [The Slurm ledger](../../results/v4/jobs.csv) records job states, including failures, and the result-specific receipts identify which attempts supplied the evidence. A job completing does not automatically count as a valid score. In a local campaign the figures use only the fit sets explicitly selected in `audit.py`. The roles of pilot and three-seed outcomes must be changed together in the manuscript and in that file.
