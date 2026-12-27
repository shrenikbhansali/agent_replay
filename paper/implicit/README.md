# Preference Tuning Can Transmit an Order the Model Never Sees

[Anonymous draft](implicit.pdf) · [Source](implicit.tex) · [Evidence manifest](evidence.json) · [Experiment ledger](../../CAMPAIGN_V4.md)

This is the public preference-data direction on the `acl-v4` branch. It has a distinct question from [the controlled paired writers](../credit/credit.pdf) and [the solver allocation paper](../v4/allocation.pdf). The three manuscripts share a research program. Keep them separate for now.

### Evidence status

The [original protocol](../../prereg/e15_zephyr_h4_dpo.yaml) and [original outcomes](../../results/oral/e15_zephyr_h4_dpo/summary.json) are essential. The planned criterion required a difference on both summed and per-token likelihood margins. It failed. The manuscript's main results come from subsequent analyses of the same paired training runs. They are **exploratory**. We need new data and models before selecting this version for submission.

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

The extraction script and raw data revisions, the checkpoints, training settings, comparisons and negative controls are discussed in the paper. The fitted policies are new LoRA runs from a supervised checkpoint. A public Zephyr model is an observational comparator. Section F shows why its scores could mislead. The October training file contains 1,761 of the 2,000 exact revised test prompts. The training manifest of this public model remains unknown. The regression has access to two policies and opaque group IDs per comparison. Claims about a single model's provenance, quality loss, or explicit source recognition are unwarranted.

### Reproduce the draft from public aggregates

Run from the repository root with Python, NumPy, Matplotlib, pdflatex, BibTeX, Poppler and the ACL style. `ACL_DIR` can point at a local ACL template directory. If the shared TeX installation is elsewhere, set `V3_INPUT_ROOT` to its parent project. The program reads only published summaries and internal protocol hashes. Raw text, adapters, inference, Slurm and the network are unnecessary.

```bash
bash paper/implicit/make.sh verify
bash paper/implicit/make.sh check
```

The first command checks the aggregate arithmetic and regenerates the table bodies and vector graphics in memory to compare their bytes. The build used Matplotlib 3.7.1, NumPy 1.24.3 and DejaVu Sans. PDF figure bytes can differ under other versions. The second command also rebuilds the PDF, checks cross-references, page placement and TeX warnings. To intentionally refresh the generated exhibits after editing their source, run `bash paper/implicit/make.sh` before checking.

### Next decisions

1. Test transfer on independent prompts with no source labels shown to the model. [Arena and AlpacaEval protocol](../../prereg/v4_hidden_external.md) and [frozen rankings](../../prereg/v4_external_rank.md). Keep the enrollment, overlap exclusions and paired controls fixed.
2. Replicate from Qwen3-8B and OLMo 3 7B, then intervene on credit outside the original order. The [controlled experiment](../../prereg/v4_hidden_order.md) excludes every direct pair among eight generators from DPO. The [forecast](../../prereg/v4_order_forecast.md) reserves three further assignments.
3. Confirm or limit the [writing result](../../prereg/v4_anonymous_generation.md) with longer completions, actual stop indicators and two other prompt sets. The [ending experiment](../../prereg/v4_terminal.md) separates priority on asymmetrically clipped pairs.
4. If a new test fails, show where the claim stops. The paper currently has no completed prospective replication of its main finding.
