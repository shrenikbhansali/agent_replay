# Who Benefits from a Better Solver?

**How Tie-Breaking Shapes Learned Selection** · Anonymous ACL-style working draft · December 2026

[Read the paper](upgrade.pdf) · [LaTeX entry point](upgrade.tex) · [Paper plan](../../PAPER_V3_PLAN.md) · [Earlier manuscript](../v2/selection.pdf) · [Results ledger](../../RESULTS_LEDGER.md)

The draft uses the research results available at [488d138](https://github.com/shrenikbhansali/agent_replay/tree/488d138). The eight-page main text includes limitations and ethical considerations. The references and appendices bring the PDF to 18 pages. This is a preprint build with anonymous authors. Venue submission settings, author information, and a blinded artifact release remain separate.

## Reading guide

| Question | Paper | Evidence |
|---|---|---|
| What varies between the training runs? | §§1–3, Tables 1–2 | [Spider](../../notes/1219_pre.md), [GSM8K](../../notes/1220_pre.md), [original contrast rows](../v2/tables/priority.tex) |
| What happens when one solver is replaced? | §4, Figures 1–2, Table 3, Appendices A–C | [BIRD](../../results/oral/e81_bird_sameslot/summary_ms24.json), [LiveCodeBench](../../results/oral/e82_lcb_upgrade/summary_in_domain_sealed_target.json) |
| How well did the forecasts travel? | §4, Appendix D | [Python registration](../../prereg/e82_lcb_upgrade_lockbox.yaml), [TabMWP registration](../../prereg/wave9_lockbox_predictions.yaml), [Python transfer](../../results/oral/e82_lcb_upgrade/summary_ood_bird_sealed_target.json), [math transfer](../../results/oral/e91_tabmwp_v2/summary_ood_bird_ms24_gemma412_sealed_test.json) |
| Does shuffling help? | §5, Table 4, Figure 3, Appendices E–F | [Four-way SQL](../../src/exp1320_e81_bird_sameslot.py), [Python](../../src/exp1317_e82_lcb_upgrade.py), [TabMWP](../../results/oral/e91_tabmwp_v2/summary_v2_phi14_gr8_sealed_test.json) |
| Are there examples in public data? | §§3 and 7, Appendix G | [GenSelect audit](../../results/oral/e12b_genselect_audit/summary.json), [permutation](../../results/oral/e16_genselect_perm/summary.json), [H4 preference replay](../../results/oral/e15_zephyr_h4_dpo/summary.json) |
| What are the limits? | §6, Appendix H | [Counterbalanced labels and sequential training](../../results/oral/e1321_p4_bounds/summary.json), [scale](../../results/oral/e5_scale_mechanism/summary.json), [transformed operations](../../results/oral/e21_t2/summary_math_dev.json) |

## What was added during writing

The Python primary contrast and its registered forecasts use the original lock. BIRD was used during development. The paper adds descriptive accounting by newly solved and newly lost questions, a decomposition by exact reproduction in Python, a paired comparison of collection policies' signed slot gaps, a schedule illustration and retrospective forecast baselines. We used certified score flags and existing reports. No reader was retrained and no held-out problem bank was reopened.

[The local audit](audit.py) checks report-approved score hashes, item pairing, the four primary estimates and their cluster-by-seed intervals. It writes only [aggregate values](derived.json). The generation strings and test cases are outside the paper folder. The [exhibit generator](exhibits.py) builds three vector figures and 19 sets of table rows. [The manifest](evidence.json) pins its inputs and outputs, including both aggregate summaries and their verification records. It does not authenticate every sentence or independently rerun the original graders.

## Rebuild

Run these commands from this directory. The PDF-only build needs TeX Live with pdfLaTeX, BibTeX, the [ACL style files](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409), and Poppler. The script defaults to the existing local TinyTeX and ACL checkout. Set the environment variable `ACL_DIR` to the absolute directory containing acl.sty and acl_natbib.bst to override that location. A system installation also works.

| Command | Purpose |
|---|---|
| `bash make.sh pdf` | Compile from committed figures and table rows. |
| `bash make.sh verify` | Check the manifest and recalculate the table rows from repository reports. |
| `bash make.sh check` | Verify the exhibits, compile, check references and layout, and confirm that the main text fits. |
| `bash make.sh all` | Regenerate tables, figures, manifest and PDF after intentional changes. |
| `bash make.sh audit` | Additionally recompute the manuscript's derived results from the original local score files under runs/oral. Requires access to the ICE run archive. |

The checked build used Python 3.10, NumPy 1.24.3, Matplotlib 3.7.1 and PyYAML 6.0. Rebuilding figures on other versions may change PDF bytes. The versioned reports suffice for the check build. The optional audit reads numerical score flags and metadata only. It requires neither GPU jobs nor generation.
