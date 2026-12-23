# Can a practice record warn that a third profile will fail?

[Pre-analysis rule](1087_pre.md) · [measurements](../src/sense1087.py) · [ranking lock](../src/lock1087.py) · [audit](../src/report1087.py) · [all primary scores](../results/program/1087/primary.json), 7888603.

**Result.** Mean simultaneous success on the third profile is **92.75% after selection**, versus 79.46% choosing uniformly over the six schedules, and 89.625% selecting with unmodified questions. Conditional differences are +13.29 [11.67, 14.94] and +3.125 [1.75, 4.50] points. The rule meets the two proposed decision thresholds. The first contrast is positive in each of four strata. In the second, the two rules pick the same model twice. The remaining choices improve by 9 and 3.5 points.

A choice is one of the six [new whole-batch permutations](1079_pilot.md) for a fixed agent and acquisition. All six see exactly the same responses and optimizer batches in different orders. From 16 practice cases with two correct answers each, remove just the client identifier of one role and retain its axis order. For each model, rank the previously approved answer under the current client's convention against the exact other approved answer. Choose the schedule maximizing the mean log probability of the correct one conditional on just these two alternatives, over 128 perturbed prompts. The Full control keeps all text. The final evaluation always uses the intact declarations and unrestricted greedy decoding.

| Agent | Acquisition | Chosen schedule | C at chosen | Full choice | C at Full | Uniform | Best C after looking |
|---|---:|---|---:|---|---:|---:|---:|
| Phi-4 | 1 | Mix3 | 96.5 | Mix5 | 87.5 | 90.50 | 100 |
| Phi-4 | 2 | Mix4 | 100 | Mix4 | 100 | 89.83 | 100 |
| OLMo 2 13B | 1 | Mix1 | 82.5 | Mix1 | 82.5 | 67.17 | 97.5 |
| OLMo 2 13B | 2 | Mix5 | 92 | Mix4 | 88.5 | 70.33 | 92 |

[All four rankings](../results/program/1087/locked.json) were stored before inspecting any of these 24 execution outcomes. Lock job 7888511, SHA-256 `2e0a3b8a4e8e16fd45cbd1225fa765e4ac21938d1e35d3d33ccef4b802f299eb`. Two runs were already in flight when the rule was specified. No exploratory run with the other case labels was used to adjust the decision rule. The analyst knew the declarations, earlier failures, the models and the geography. Treat this as a development forecast.

## How large is the evidence base?

There are **four selections**, on two models. Of 1,296 ways of choosing one schedule uniformly per stratum, 74 (5.71%) do as well or better in average C accuracy. This finite reference calculation describes the difficulty of the choice. The much narrower intervals above resample only geographic pairs, with the four choices fixed. They cannot describe uncertainty over future choices of optimizer schedule or API. The higher relevance of the latter is why we give the exact table.

Selected familiar accuracy is 97.75, +0.02 [−0.48, 0.48] over uniform. All sixteen gain 13.40 [11.75, 15.06]. Relative to a selector with the best familiar **test** score, breaking ties by index, the C gain is 13.875. Against the hindsight-best C in each stratum the gap is −4.625, including a 15 point miss on OLMo 2's first start. The primary ranking orders 43 of 58 non-tied schedule pairs correctly. The unmodified questions order 33 correctly. These pairs overlap heavily.

Other diagnostics have comparable performance. Removing both identifiers gives 91.50, deliberately contradictory descriptions 93.375, and removing the **order** sentences while retaining identifiers 59.00. These diagnostics rank 44, 46 and 13 pairs correctly. No decision here justifies choosing a different primary measure with hindsight. All five diagnostics combined cost 253,696 teacher-forced tokens per Phi-4 candidate and 258,816 per OLMo 2 candidate, including repeated input. Computing the chosen diagnostic alone is cheaper. Training six models remains expensive. The [checkpoint experiment](1091_pre.md) tests whether the same information works within one run.

## Retrospective comparison

The [earlier 30 models](../results/program/1087/past.json), 7888412, are the original order plus two alterations in four Phi-4 and OLMo 2 strata, and all nine orders on both Mistral starts. The strategy selects 93.67 versus 77.04 for uniform and 73.17 for Full. These cases motivated the study and include the low scores for which the first agents were chosen. They must remain separate from the new permutations.
