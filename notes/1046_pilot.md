# Forecasts for individual accepted answers and pairs

[Pre-analysis plan](1046_pre.md) · [Scoring](../src/surprise1046.py) · [Audit](../src/report1046.py) · [Four fits](../results/program/1046/paired.json). CPU 7883660. Ranks in [1047](1047_pre.md) were fixed before inspecting these scores. The offline check uses grades of otherwise unselected trials from [1000](1000_pre.md). Those grades are forbidden to all ranking policies.

| Model and history | Pairs | Exchanged rows actually failed | AUC of loss increase at predicting row failure | Correlation with pair failure count | Failing rows selected by Hard / Random / Easy |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B, 1 | 56 | 70 of 112 | .987 | .411 | 39 / 38 / 31 |
| OLMo 3 7B, 2 | 55 | 61 of 110 | .996 | .355 | 35 / 30 / 24 |
| Granite 8B, 1 | 37 | 46 of 74 | .999 | −.128 | 23 / 21 / 22 |
| Granite 8B, 2 | 16 | 22 of 32 | .991 | −.367 | 10 / 11 / 12 |

The score uses a previously accepted literal sequence, including the stop. Every re-pairing recreates exactly an independently attempted alternate prompt. Each fit keeps one fixed prompt assignment per request, uses only successful original logs, and has zero unresolved token spans. The frozen teacher-forced top tokens disagree with free exact grading on one original and five exchanged rows over the four histories. A greedy answer need not use the same serialization.

Failure is nearly separable at the individual example level. At the actual unit of intervention the loss **sum** is a much weaker predictor. In Granite every pair has at least one failure on exchange. A catastrophic loss on just one record can outweigh two less extreme failures. The change in wrong-top count correlates more positively with paired failure frequency (.46 to .78), as does literal operation presence (.40 to .52). Actual downstream consequences require fitting [1047](1047_pre.md). The original response probabilities are retrospective teacher-forced scores on an approved target, not an estimator of success for an unanswered request.
