# A repeated operation helps on repeated operations

[Protocol](1022_pre.md) · [two models](../results/program/1022/two.json), CPU 7882091. OLMo 3 7B and Granite 8B. All draft designs are hypothetical modifications to teaching examples from the same verified approvals. The natural evaluation has 444 overwrite episodes, 364 where the previous operation is repeated and 80 where it is changed. Compare matched Original-subset training (Observed) with Required-context practice (Needed) and a control putting the mismatch on the long version (Redundant).

| Policy | Correct given operation | Correct free | Free operation | Free same | Free different | Stable free | General free |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observed | 38.63 | 17.23 | 46.62 | 16.07 | 22.50 | 28.88 | 33.70 |
| Needed | 39.98 | 36.82 | 84.01 | 44.37 | 2.50 | 7.00 | 17.80 |
| Redundant | 38.51 | 36.37 | 84.80 | 43.82 | 2.50 | 8.25 | 18.50 |

Primary Needed − Redundant is +1.46 [0.11, 2.82], −0.23 and +3.15 by model. Their free difference is +0.45. Given method, Needed − Observed is +1.35 [−1.46, 4.17]. **The large free result does not isolate a correction benefit.** Relative to Observed, Needed gains 19.59 free on the overwrite set. It gains 28.30 on the 364 repeated operations but loses 20.00 on the 80 changed operations, drops 21.88 on Stable and 15.90 on General. The draft input always starts from the same operation. The model's choice shifts in that direction. Given the correct operation, Needed gains 4.67 when operations repeat and loses 13.75 when they differ. No evidence of a general cure for stale values.
