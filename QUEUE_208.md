# Current continual learning experiments

16 December 2026. [Findings](RESEARCH.md) · [draft](paper/continual.pdf) · prior snapshots [198](QUEUE_198.md), [174](QUEUE_174.md) and [151](QUEUE_151.md). These are connected development studies with repeated evaluations. The plans for later studies were recorded in response to earlier outcomes. Compute on the user's approved ICE allocation, up to eight independent H100 or H200 jobs in progress. Current provisional guard is [304 cumulative GPU hours through 01:15 UTC on December 17](notes/196_budget.md), including all earlier work, failures and reservations. Finite submissions use [a saved plan](jobs/pending_manifest.json), [submission check](jobs/cl_batch.py), Slurm dependencies, and [charged elapsed time](results/allocations.csv).

## Anchor experiments

|Experiment|Claim under test or status|
|---|---|
|[165–166](notes/165_initial_results.md), [all continuations](notes/165_full_results.md), [169](notes/169_alias_scale_pre.md)|Identical updates can obscure private rules. The finite bound depends on the access interface.|
|[170](notes/170_interface_results.md), [171](notes/171_rebuild_results.md), [175](notes/175_1B.md), [176](notes/176_7B.md)|Widening to 1,944 actions per query, policy compilation and later feedback at 1B and 7B. [SmolLM2 control](notes/176_smol.md).|
|[177](notes/177_results.md), [178](notes/178_results.md), [179](notes/179_results.md)|Length of exposure, cross-task transfer, and a shared model.|
|[182](notes/182_results.md), [184](notes/184_results.md), [186](notes/186_results.md)|Rule-independent practice can restore execution. Mixed results for adding consistency, including a decline at 7B.|
|[188](notes/188_reject_pre.md), [190](notes/190_balance_pre.md)|Matched practice enforcing rejection or changing the grouping within the likelihood. [Initial posterior diagnostics](notes/190_diagnostic.md). [1B results](notes/190_1B.md). 7B comparison in progress.|
|[173](notes/173_results.md), [181](notes/181_results.md), [185](notes/185_results.md)|A separate experiment generating complete names on a travel inventory. Practicing on clients from new cities helps original clients at 7B.|
|[187](notes/187_results.md), [189](notes/189_sets_pre.md), [199](notes/199_label_pre.md)|Alternate-role control and likelihood with public population counts. The single-field control is in progress.|
|[160](notes/160_roles_results.md), [167](notes/167_results.md), [168](notes/168_pairtime_results.md), [180](notes/180_results.md)|Longitudinal effects on future adaptation under actual repeated training. Separate from retrospective reconstruction.|
|[161](notes/161_agent_overlap.md), [174](notes/174_overlap.md), [194](notes/194_comparison.md)|Prior work including agent systems, memory and information access. Pin full texts in refs with the retrieval logs. Code snapshots under external/cl-code are for inspection.|
|[191](notes/191_results.md), [192](notes/192_results.md), [193](notes/193_results.md)|Exact comparison against an oracle bias correction and stricter constraints on the same observations. Report the reversal on one decision.|
|[195](notes/195_screen_results.md), [197](notes/197_calls_pre.md), [198](notes/198_harness_pre.md)|Whole JSON calls with local simulations of four APOLLO tools and defaults for 20 fictional profiles. [First seed](notes/197_pipeline.md). The evolving memory uses one bit of feedback per proposed action.|

## Current tests and resources

* [Generated calls](notes/197_calls_pre.md) are a controlled continuation experiment using the public schemas and simulated settings from APOLLO. [Initial proof](notes/197_audit.md) and [one-seed demo](demo/first.html). All 168 attention-only jobs were submitted. A separate [replication with the intended seven projections](notes/207_projection_pre.md) is in progress. Old linked records are absent during learning of all subsequent stages.
* [Joint profiles](notes/208_joint_pre.md) strengthens the per-service [anonymous comparison](notes/200_prior.md) to allow correlated settings and sharing across arrivals. [Prior optimum](notes/208_prior.md) is 1.680 rejections per 64 calls under serial visits. [Multi-person policy](src/roster_policy.py) and [independent evaluator](src/cl_visit_eval.py). This arm grants the agent the exact multiset of intact profiles. [Greedy comparison](notes/209_greedy_pre.md) checks what a simpler policy can do with actual model answers to the same prompts and alternative overrides.
* [Matched keys](notes/210_source_pre.md) is the retention and recovery control for learnability. Two equally predictive fields have the same input and answer multisets at every step. We require both to be learned before interpreting any preservation gap.
* [Travel updates](notes/187_results.md), [estimating persistent preferences](notes/189_results.md) and the [follow-up](notes/202_targets_pre.md) on supervised feasibility constraints. [Grouping evidence at 1B](notes/190_1B.md) and [cost of extra answers](notes/193_results.md).
* [External retrieval transfer](notes/206_ground_pre.md) uses 470 LongMemEval questions and all 600 source-selection requests in the public DolphinBench histories, with [frozen baselines](notes/205_dense_results.md), [training audit](notes/206_audit.md) and [first seed only](notes/206_pipeline.md). Component-level measurements concern source selection.
* [Resources](notes/196_budget.md). The manifest lists the planned configurations as well as those already submitted. Running jobs are explicit finite Slurm allocations. Use the read-only command `python3 jobs/ready_stage.py` for counts outstanding. It checks parents before listing dependent training runs. A submitted job may still be awaiting its GPU allocation.

## Background experiments

[164](notes/164_after_pre.md) tests post-hoc repair. Earlier studies 143, [145](notes/145_horizon_pre.md), 147, 148 and 149 retain their frozen schedule, scale and end-of-window checks. Complete in parallel as GPU capacity permits. Keep these measurements separate from the acquisition tests on the main tasks. Log failures and retries even in exploratory experiments. [Prior results](RESEARCH_151.md).
