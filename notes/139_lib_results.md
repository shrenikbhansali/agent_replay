# Registry failure. Programmatic resolution wins decisively

2026-12-15 19:57 UTC. Study 139 complete. Three seeds on 218 disjoint signature sequences from public JetBrains/LibEvoBench, adapted for register learning. Each has 110 older APIs and 108 later APIs. In the first stage OLMo 2 1B recalled 78.5% of default signatures, but achieved only **1.8%** on both values of the same patch. This is an acquisition failure. Assessing whether the ability was subsequently lost is uninformative in this setup. It would be wrong to aggregate this result as support for the routing or historical QA loss.

| B treatment | A F | B D | B edited | B F | B R | B J | B local F | External B J |
|---|---|---|---|---|---|---|---|---|
| Blank |3.3|98.1|14.2|0.9|34.0|0.3|1.5|98.1|
| Unrelated |1.5|97.2|11.1|1.2|59.3|0.6|2.5|97.2|
| Simulated |3.6|94.4|19.4|3.4|53.1|0.3|4.9|94.4|
| Same synthetic prompts, keep answer |1.8|97.5|5.9|0.6|84.3|0.0|0.9|97.5|
| Repeat ordinary |2.1|96.9|11.7|1.2|63.9|0.0|2.2|96.9|
| Mixed with actual changes |3.3|96.6|36.1|6.8|55.2|1.9|8.0|96.6|

Seen wording. Each cell averages per-split percentages. D, A F, and executable forecasts pass, but ordinary F difference goes +0.3 [−0.9,+1.9] instead of −15, B edited alone −3.1 vs Blank, missing the −10 point threshold. On the common success set for D (103/108 APIs per split on average) the F gap is +0.35 and edited alone −3.20. Simulation does not meet the 10-point J gain prediction against either placebo. The patch often leaves the output unchanged. Even in Mixed it changed between listed and edited in just 11.1% of cases. D is strong but handling the nonempty prompts is difficult. On held-out wording the B D/F/J percentages are 91.4/0.3/0.3 for Blank, 92.3/0.6/0.0 Unrelated, 87.3/5.2/1.9 Simulated, 92.9/5.9/0.6 Mixed.

By edit direction, F for addition/deletion is 1.9/0.0 (Blank), 1.2/1.2 (Unrelated), 4.9/1.9 (Simulated), 8.0/5.6 (Mixed). Excluding every accidental collision identified before training in 139_lib_audit, the same rows score 1.4, 1.4, 4.5, 8.6 F and 0.5, 0.9, 0.5, 2.2 J. Simulated F on deletions with no collision is 3.5. Thus even the apparent minor improvement is nearly absent on the primary full set of obligations.

The executable condition queries the same model for its blank answer, parses the visible patch and reversibly inserts or removes the affected name when the key matches in live mode. Because the key and typed update are explicit, it reaches J equal to D for every reader. The resolver is independently unit-tested on all registered and changed names. The result speaks directly to the decision of what to keep as a program and what to learn. We should use the executable when edits have exactly this structure. This domain alone cannot motivate a new learning method for open-ended corrections.

7774840 and 7774869 support construction, 7775023 preflight, 21 GPU jobs (11 H100, 10 H200), 1,943 GPU seconds, 7775305 full verification of adapters, raw predictions, split and training digests, 18,312 API-style and interface tests, 45,780 generated strings of which 12 reached the limit. No run discarded. See results/cl/lib_olmo1, logs/cl_139*_commands.txt and src/cl_lib*.py. The related 142 study makes the key implicit and varies the actual stored answer over time.
