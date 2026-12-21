# Current continual learning experiments

16 December 2026. [What the evidence shows](RESEARCH.md) · [prior queue through 151](QUEUE_151.md). An experimental extension is authorized within the user's ICE project. The cumulative planning guard, including all prior research, failures and setup, is [196 GPU hours](notes/173_budget.md). GPU work ends by 11:30 UTC on 16 December. Keep at most 8 H100 or H200 jobs in progress. Every study is development research. Budget decisions set here are project choices and can be revisited prospectively.

## What determines the paper

| Priority | Experiment | Interpretation and next gate |
|---|---|---|
| Primary | [165–166](notes/165_initial_results.md) with [all continuations](notes/165_full_results.md) | At 1B three reads can beat any policy limited to the specified greedy action family. Report the acquisition and the dependence on subsequent experiences. |
| Primary | [169](notes/169_alias_scale_pre.md) | Two additional sizes, both warm and Unrelated, all 48 fits submitted. Preserve any weaker effects. |
| Primary | [170](notes/170_interface_pre.md) | Re-evaluate the scope of fixed-order claims under all 24 orders of 81 mappings and stronger prompts. Logit retrieval underway. |
| Primary | [171](notes/171_rebuild_pre.md) | A private rule learned from new examples should transfer to unseen requests. Compare to 81 hard probes, simpler readouts and learning from future feedback. [Synthetic pipeline checked](notes/171_audit.md). |
| Application | [172–173](notes/173_preferences_pre.md) | Recovery in a public travel inventory under eligibility constraints. [Disjoint city check](notes/173_audit.md) and full generation pipeline verified on synthetic observations. Six warm fits submitted. Follow with five continuations, then rate acquisition, transfer and reversals. |
| Longitudinal | [160](notes/160_roles_results.md), [167](notes/167_results.md) | 1B and 7B converge on much stronger later correction after correctly paired current reports under identical ordered targets and token histograms. The direction of a weaker treatment changes sign. |
| Longitudinal | [168](notes/168_pairtime_pre.md) | Same examples and same ordered labels, intervention time changes. Report final and anytime performance. Pilot passed, full fits in progress. |
| Critical controls | [164](notes/164_after_pre.md), [162](notes/162_hits_results.md), [163](notes/163_compile_results.md) | Simple re-estimation, memory retention and post-hoc parameter updates can fail. Finish the comparison and retain the negative checks. |
| Earlier extensions | [143](notes), [145](notes/145_horizon_pre.md), 147, 148, 149 | Remaining scale, schedule and end-of-window checks on earlier tasks. Keep separate from blinded acquisition tests. |
| Literature | [161](notes/161_agent_overlap.md), [174](notes/174_overlap.md) | Review the strongest conditional-information, access, representation and agent results before claiming separation or prior-art coverage. |

Current queue state can be checked with `python3 jobs/cl_batch.py` in this directory. The command with no arguments only reports currently queued and running work. `python3 src/cl_usage.py` refreshes the allocation records via Slurm. Files under logs/cl_*_commands.txt record exact invocations. Experiment assets are private. Take care with the attached source PDFs and downloaded repositories when preparing a shareable package.
