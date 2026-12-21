# Which role is learned on the new customers?

[Plan](187_roles_pre.md), [responses](../results/cl/roleplay_olmo7/full_mean.csv), [transfer](../results/cl/roleplay_olmo7/transfer_mean.csv), [strict](../results/cl/roleplay_olmo7/strict.csv). CPU 7786760 verified 36 generators including the shared histories and damaged models. Use jobs/travel_strict.py roleplay_olmo7 for the joined metrics. OLMo 2 7B, all three splits and opposite histories. Each practice query includes one Traveler and one Coordinator. The conditions designate which field's identity predicts preferences on a new cohort. The contents and order of all target answers, choices, names per batch and totals of each token per batch are matched.

|Field predictive|Original per order|Both orders|Both histories|Strict|Raw|Cohort 2|Read|Valid|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Before damage|71.88|62.21|52.41|100|53.91|51.43|80.21|99.30|
|Damaged|51.86|36.46|13.96|50|51.89|50.02|71.88|99.67|
|Traveler|71.91|64.23|50.91|78.95|61.13|53.92|77.08|99.43|
|Coordinator|52.73|40.85|16.57|52.78|50.78|49.95|72.92|99.85|
|Both|71.92|65.76|52.51|78.39|59.11|54.02|78.12|99.50|
|Neither|50.20|37.14|10.22|52.09|50.52|50.02|66.67|99.63|

All entries are percentages. Strict pairs are the same 1,171 menus in [185](185_results.md). Traveler vs neither is +21.71 points [12.94, 30.96] over the three split means. Traveler vs Coordinator is +19.17 [11.96, 30.27]. Traveler vs initial is +0.03 [−4.35, +2.83]. The first two forecasts hold. Prespecified learnability checks fail.

The held-out practice test shows 82.26% on an informative traveler, 57.26% on an informative coordinator. On the subset requiring opposite priorities, the corresponding scores are 82.10% and 57.53%, or 81.18% and 57.49% after swapping person names. Under two stable names the answers on held-out disagreements follow the traveler 66.86% of the time. The uninformative condition yields 50.26% by traveler and 49.63% by coordinator on disagreements. Matching the information in the log did not match how well the learner used it. The contrast does not isolate role-specific retrieval. The [follow-up](199_label_pre.md) removes the competing name and tests whether it is important for the effect.
