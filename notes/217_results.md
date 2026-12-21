# When to revise a link, and when the preference itself changed

16 December. [Plan](217_revisions_pre.md) · [finite penalty clarification](217_static_limit.md) · [two lower bounds](217_prior.md) · [stricter values](../results/cl/visits/revisions/service_mean.csv) · [standalone policy](../src/revisable_policy.py). CPU 7790015 and 7790041 for the dynamic programs. CPU 7790113 checked the maximum-weight implementation, reference policy over 35,840 calls, score conservation and reduction when edits are disallowed. CPU 7790153 and 7790154 evaluated 5,898,240 simulated visits each counting six policies, the same repeated schedules and all settings. Compilation failed in 7790106 from an ambiguous function name and the initial report jobs 7790134/5 failed on a CSV field identifier. Corrected before either report. All tests use the attention-only arm, Shuffle, six partitions with two histories each. No linked record is available to the policy.

|7B available old copies|Chance of change per field|Independent centered|Freeze old assignment|Revise locally|Revise jointly|Flawless visits|Optimistic anonymous lower bound with full list|
|---:|---:|---:|---:|---:|---:|---:|---:|
|20|0|2.810|0.743|0.210|0.102|92.3%|1.680 exact|
|15|0|2.810|1.711|1.103|0.991|63.3%|1.680 exact|
|20|5%|3.230|1.308|0.898|0.768|64.0%|1.459|
|15|5%|3.230|2.204|1.806|1.652|44.3%|1.459|
|20|20%|4.472|3.015|2.969|2.868|18.6%|3.047|
|15|20%|4.472|3.676|3.703|3.592|13.3%|3.047|
|20|50%|6.962|6.503|6.713|6.854|0.6%|6.313|
|15|50%|6.962|6.699|6.849|6.934|0.5%|6.313|

At the primary condition with five missing records and five percent drift, the two 7B savings are 1.578 and 0.552, both positive on every split. The advantage over independent centered scores retains 58.3% of its original size. Joint re-assignment saves 0.154 over the stronger local revision, also on all six splits. Compared with this policy it turns 5.8% of *all visits* from flawed to flawless but spoils 1.7%. The result fails the further prediction of beating the optimistic anonymous lower bound, even when tightened from 1.097 to 1.459. Neither bound purports to be achievable. They are for an agent with additional knowledge unavailable under the experimental conditions. The static 1.680 is achievable with all copies when changes are impossible.

At 1B the primary rates are 3.717 independent, 3.086 fixed, 2.220 local and 2.004 joint. Joint revision beats all three in each split, misses both anonymous lower bounds and uses 0.973 with the complete list. On both models almost no visits are flawless at 50 percent drift and fixed assignment beats joint revision. Future comparison should use these results to learn when to ignore a past association. Freezing an assignment here permits changing fields in that one old profile, whereas 208 lets a fixed ranking advance among whole profiles within the same visit.

[7B mean](../results/cl/visits/revisions/olmo7/mean.csv) · [7B paired values](../results/cl/visits/revisions/olmo7/split.csv) · [1B means](../results/cl/visits/revisions/olmo1/mean.csv) · [1B pairs](../results/cl/visits/revisions/olmo1/split.csv).
