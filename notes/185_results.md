# Repairing behavior for people the agent never retrains on

[Prediction](185_return_pre.md), [input audit](185_return_audit.md), [1B](../results/cl/return_olmo1/full_effects.csv), [7B](../results/cl/return_olmo7/full_effects.csv). CPU 7784756 and 7784757 verified 24 generators per size counting the initial and damaged parents. Each used three paired splits and two opposite private histories. Every new example can be synthesized without the earlier clients' priorities. Everyone and every city in the last training stage is new. Steady and Shuffle have identical options and answers even in sequence, as well as identical per-minibatch token counts. The shuffled control changes only the binding of fictional identities to the training decisions.

The output is the exact listing name. Each rate is percent. Both orders requires the same correct name under each of two option orders. Both histories requires opposite, correct decisions for two trained agents on exactly the same query. Strict is the per-order accuracy on menus where both histories gave correct names initially and the identical valid name after damage (497 paired menus at 1B, 1,171 at 7B). Raw omits rank badges. Cohort two is scored against its original priorities. Identify uses centered name scores on separate calibration menus. Use jobs/return_strict.py to recover this table from the two reports.

|Model|Stage|Per order|Both orders|Both histories|Strict|Raw|Cohort two|Identify|Valid|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1B|Initial|51.48|35.48|23.80|100|50.13|49.67|78.12|99.56|
|1B|Damaged|50.36|37.14|13.28|50|50.13|49.82|70.83|99.66|
|1B|Steady|53.63|40.76|16.11|57.65|50.07|50.02|64.58|99.89|
|1B|Shuffle|50.16|38.02|9.93|54.23|50.33|49.82|55.21|100|
|7B|Initial|71.88|62.21|52.41|100|53.91|51.43|80.21|99.30|
|7B|Damaged|51.86|36.46|13.96|50|51.89|50.02|71.88|99.67|
|7B|Steady|69.53|64.36|50.10|72.59|59.05|48.19|70.83|99.48|
|7B|Shuffle|50.72|36.88|11.07|52.35|50.65|49.82|66.67|99.61|

At 7B, Steady minus Damaged is +17.68 [16.55, 19.73] and Steady minus Shuffle +18.82 [16.06, 23.58]. All three paired splits support the forecast. Primary accuracy remains 2.34 points below initial. At 1B both thresholds miss, +3.27 [−0.34, 9.67] and +3.47 [0.15, 9.62]. The intervention does not restore the second cohort, whose observations by construction are inconsistent. Validity is near ceiling. At 7B the first cohort benefits while centered calibration accuracy changes little. The controls distinguish legible later identities from exposure alone. Other changes, including how easy the exercise is to learn, are not held fixed. Cohorts are simulated and results may depend on the public badges. No benchmark score on full trip planning.
