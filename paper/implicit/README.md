# Preference Tuning Can Transmit an Order the Model Never Sees

[Anonymous draft](implicit.pdf) · [Run the order audit](../../demo/order/README.md) · [Source](implicit.tex) · [Evidence manifest](evidence.json) · [Experiment ledger](../../CAMPAIGN_V4.md)

This is the public preference-data direction on the `acl-v4` branch. It has a distinct question from [the controlled paired writers](../credit/credit.pdf) and [the solver allocation paper](../v4/allocation.pdf). The [fourth paper](../trace/trace.pdf) tests what one can learn from a released policy and its starting weights.

### Evidence status

The [original protocol](../../prereg/e15_zephyr_h4_dpo.yaml) and [original outcomes](../../results/oral/e15_zephyr_h4_dpo/summary.json) are essential. The planned criterion required a difference on both summed and per-token likelihood margins. It failed. The H4 analysis is **exploratory**. We fixed [external predictions](../../prereg/v4_hidden_external.md), [source recovery](../../prereg/v4_external_rank.md) and a [new generation test](../../prereg/v4_anonymous_generation.md) before measuring the corresponding external outcomes. All use the same archived Zephyr fits. Modern reader tests are separate.

| Question | Analysis code | Evidence |
|---|---|---|
| Did a public pipeline turn equality into priority? | [Training matches](../../src/v4/uf_training.py), [test matches](../../src/v4/uf_join.py) | [Training counts](../../results/v4/hidden/training_sources.json), [test denominators](../../results/v4/hidden/source_alignment.json) |
| Did the public version change? | [Snapshot and sampler replay](../../src/v4/uf_revision.py), [equal-score alternatives](../../src/v4/uf_negative.py) | [Split matches](../../results/v4/history/overlap.json), [rejected answers](../../results/v4/history/negative_panel.json), [relative scores](../../results/v4/history/policy.json), [composition checks](../../results/v4/history/balance.json) |
| What happens to the DPO reward? | [Original fits](../../src/exp1316_e15_zephyr_h4_dpo.py), [single-response comparisons](../../src/v4/hidden_preference.py) | [Three-seed results](../../results/v4/hidden_preference.json) |
| What does average accuracy hide? | [Stratification](../../src/v4/hidden_source.py), [thresholds](../../src/v4/reference_curve.py) | [By slot](../../results/v4/hidden/source_effect.json), [all thresholds](../../results/v4/hidden/thresholds.json) |
| Can the order be inferred? | [Regression](../../src/v4/uf_recover_rank.py) | [Scores, controls and uncertainty](../../results/v4/hidden/source_rank.json) |
| Can training counts predict its size? | [Model](../../src/tiebench/credit_graph.py), [evaluation](../../src/v4/report_graph.py) | [All training graphs](../../results/v4/hidden/graphs.json), [frozen forecasts](../../results/v4/hidden/graph_forecast.json), [H4](../../results/v4/hidden/graph_test/zs_archive_3.json) |
| Can the text predict it? | [Direction](../../src/v4/uf_lexical.py), [metrics](../../src/v4/report_lexical.py) | [All predictors](../../results/v4/hidden/lexical_h4.json) |
| Does this affect free writing? | [Text](../../src/v4/hidden_generation.py), [sensitivity](../../src/v4/generation_sensitivity.py) | [IFEval](../../results/v4/hidden/generation.json), [excerpts](../../results/v4/hidden/generation_sensitivity.json), [terminal markers](../../results/v4/hidden/end_marker.json) |
| How do the answers from two other banks move? | [Training credit transfer](../../src/v4/report_uf.py), [rank recovery](../../src/v4/report_external_rank.py) | [Locked banks](../../results/v4/hidden/external_lock.json), [four arms](../../results/v4/hidden/external_3s_controls.json), [source order](../../results/v4/order/zs/rank_3s_ctrl.json) |
| Do training-only predictions travel? | [Word statistics](../../src/v4/report_lexical.py), [comparison counts](../../src/v4/report_graph.py) | [Text and length](../../results/v4/hidden/lexical_external.json), [graph forecasts](../../results/v4/hidden/graph_test/zs_natural_3.json) |
| Does the difference in writing persist? | [Decoding and grading](../../src/v4/report_free.py) | [Enrollments](../../results/v4/hidden/generation_lock.json), [three paired fits](../../results/v4/free/zs/natural_3s.json) |

The extraction script and raw data revisions, the checkpoints, training settings, comparisons and negative controls are discussed in the paper. The fitted policies are new LoRA runs from a supervised checkpoint. A public Zephyr model is an observational comparator. Section F shows why its scores could mislead. The October training file contains 1,761 of the 2,000 exact revised test prompts. The training manifest of this public model remains unknown. The regression has access to two policies and opaque group IDs per comparison. Claims about a single model's provenance, quality loss, or explicit source recognition are unwarranted.

### Reproduce the draft from public aggregates

Run from the repository root with Python, NumPy, Matplotlib, pdflatex, BibTeX, Poppler and the ACL style. `ACL_DIR` can point at a local ACL template directory. If the shared TeX installation is elsewhere, set `V3_INPUT_ROOT` to its parent project. The program reads only published summaries and internal protocol hashes. Raw text, adapters, inference, Slurm and the network are unnecessary.

```bash
bash paper/implicit/make.sh verify
bash paper/implicit/make.sh check
```

The first command checks the aggregate arithmetic and regenerates the table bodies and vector graphics in memory to compare their bytes. The build used Matplotlib 3.7.1, NumPy 1.24.3 and DejaVu Sans. PDF figure bytes can differ under other versions. The second command also rebuilds the PDF, checks cross-references, page placement and TeX warnings. To intentionally refresh the generated exhibits after editing their source, run `bash paper/implicit/make.sh` before checking.

### What changed in this revision

On the frozen rosters, the high-credit source wins 3.97 percentage points more frequently on Arena and 4.21 on AlpacaEval under the released labels than under the reversed labels. The same comparison reduces Arena vote agreement 1.36 points. The reconstruction recovers 30/36 and 43/55 source relations respectively. The held-out text test identifies the writer over 61% of the time in both cases. Length is competitive. Read the paper for denominators, intervals, failures and distinctions between primary endpoints and diagnostics.

### Next decisions

1. Replicate from Qwen3-8B and OLMo 3 7B, then intervene on credit outside the original order. The [controlled experiment](../../prereg/v4_hidden_order.md) excludes every direct pair among eight generators from DPO. The [forecast](../../prereg/v4_order_forecast.md) reserves three further assignments.
2. Test whether the switch to a neutral treatment preserves votes. A level between two extremes does not by itself establish that the resulting reward is useful.
3. Keep the [public checkpoint audit](../../demo/preference/) separate unless it supplies evidence directly testing the paper's learning claim.

### What a fixed score adjustment leaves behind

The [single-policy test](../../prereg/v4_counterfactual_score.md) uses training counts and the identities of both sources to predict a separately fitted half-label comparator. On Arena and AlpacaEval, applying the proposed adjustment increases both absolute score error and disagreement. See [H4](../../results/v4/neutral/archive_3.json) and [external](../../results/v4/neutral/external_random_3.json) reports.

The [interval experiment](../../prereg/v4_offset_limit.md) optimizes over all offsets per unordered generator pair with access to all counterfactual outcomes. Among 4,062 Arena comparisons stable within each training treatment, 176 have opposite decisions under the two treatments. Even with test information and every boundary counted as success, the minimum number of disagreements after equal and opposite offsets is 151. On AlpacaEval the corresponding count is 1,154 of 1,289. These are exact optima for the finite recorded margins and the specific class of corrections. They allow individual disagreements to move. See [H4](../../results/v4/neutral/offset_archive_3.json) and [external](../../results/v4/neutral/offset_external_random_3.json) counts. Variation between identical treatments also leaves a large residual.

The build checks the interval counts against the disjoint families and reconciles the total from each separate seed. Reproduction of the private intervals additionally requires the complete response scores. The proof, sensitivities and same-treatment comparisons are in the final appendix.

### What changes even after conditioning on the two generators

The [new diagnostic](../../prereg/v4_residual_order.md) measures the part of the logit change that repeats across paired fits. On the [H4 strict panel](../../results/v4/neutral/variation_archive.json), cross-products between different seeds average 0.303, of which 0.196 remains after allowing one arbitrary mean for each of the 124 generator pairs. This supports a within-pair component. The result alone cannot identify the features behind it. Reproduce with `PYTHONPATH=src python3 -m v4.response_variation archive` from the private score caches. See Appendix H.3 for the assumptions, matched-length and randomization checks. The [order audit](../../demo/order/README.md) independently reproduces the main accuracy split and correction bounds from compact aggregate counts.
