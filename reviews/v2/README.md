# V2 reviews · What Do Agents Learn When Both Answers Are Correct?

[Review history](../README.md) · [Reviewed manuscript](../../paper/v2/selection.pdf) · [V2 evidence guide](../../paper/v2/README.md) · [Resulting v3 paper](../../paper/v3/upgrade.pdf)

## Two research proposals

[Plan A · Learning from multiple correct answers](SELECTION_RESEARCH_PLAN.md) asked for a causal test that survives practical collection, a prospective forecast, a deployment decision and strong alternatives. [Plan C · Tie-breaking as a hidden training signal](SPOTLIGHT_RESEARCH_PLAN_C.md) pushed for broader evidence across public pipelines, reader sizes, training methods and cues beyond position.

The [combined experimental program](../../ORAL_EXPERIMENTAL_PROGRAM.md) translated both reviews into studies. The [interim v3 direction](../../PAPER_V3_DIRECTION.md) made the upgrade headline conditional on replication. The [final experiment addendum](../../ANTIGRAVITY_V3_EXPERIMENTS.md) specified the remaining tests. The [results ledger](../../RESULTS_LEDGER.md) and [writing plan](../../PAPER_V3_PLAN.md) record what happened next.

## How the evidence changed the paper

| Review question | Evidence | Decision in v3 |
|---|---|---|
| Does the effect change the return on a solver upgrade? | [BIRD](../../results/oral/e81_bird_sameslot/summary_ms24.json) and the [registered](../../prereg/e82_lcb_upgrade_lockbox.yaml) [LiveCodeBench replication](../../results/oral/e82_lcb_upgrade/summary_in_domain_sealed_target.json) | Lead with the 4.80–5.60 percentage point interaction across two readers and two workloads. Section 4 distinguishes this from mean accuracy. |
| Can the effect be predicted? | [Development estimates](../../results/oral/e82_lcb_upgrade/summary_in_domain_dev.json) and [forecast comparisons](../../PAPER_V3_PLAN.md) | The formula beat zero and full copying. Carrying forward the development estimate did better in a retrospective comparison. Appendix D reports individual predictions. |
| Does shuffling solve the problem? | [Four-solver SQL](../../results/oral/e81_bird_sameslot/summary_ms24.json) and [TabMWP](../../results/oral/e91_tabmwp_v2/summary_v2_phi14_gr8_sealed_test.json) | Section 5 puts order sensitivity beside absolute accuracy. The capped math condition exposed a loss of 16.17 points for Qwen, and the Python execution fallback beat every in-domain trained reader on the two-order mean. |
| Can public data or other cues teach a rule? | [GenSelect](../../results/oral/e16_genselect_perm/summary.json), [H4 preference training](../../results/oral/e15_zephyr_h4_dpo/summary.json), [source labels and sequential updates](../../results/oral/e1321_p4_bounds/summary.json) | Sections 3 and 6 and Appendices G–H distinguish visible alternatives, hidden preferences and changes across training blocks. The H4 study missed its joint success criterion. |

The [v3 reading guide](../../paper/v3/README.md) identifies the additional analyses completed while writing. Feedback on that draft belongs in the [v3 review folder](../v3/README.md).
