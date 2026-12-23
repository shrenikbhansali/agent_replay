# 1165 · Following a suggestion, reproducing it, and succeeding

[Exploratory question](1165_pre.md) · [120 public starts](../results/program/1165/7903581/checked.json) · [Agreements](../results/program/1165/agreement_wave1.json) · [Controller analysis](../results/program/1165/recovery_wave1.json) · [Full ALFWorld results](../directions/assisted-practice/results/README.md).

At the first command of an episode, every policy has the same public game state and no divergent history. We reset the 120 ALFWorld training-source games, computed three recommendations and matched each state's hash to all checked runs. Recommendations use only the visible start and a frozen empirical prior, an authored prior or a fixed hash rule. Score exact location agreement and agreement after collapsing instances of the same type. Each result below concerns these fitted policies on development tasks. No recommendation is a ground-truth answer.

## What different practice leaves behind

For OLMo, each entry gives the number of exact matches to the empirical recommendation, matches to the same location type, and final wins, all out of 120. Each group of three columns changes only deployment support for identical weights.

| Practice | Seed | Unaided exact | Type | Wins | Assisted exact | Type | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Never | 115401 | 37 | 67 | 107 | 96 | 96 | 98 |
| Always | 115401 | 16 | 23 | 68 | 120 | 120 | 114 |
| Never | 115402 | 29 | 65 | 110 | 90 | 93 | 109 |
| Always | 115402 | 11 | 15 | 52 | 119 | 119 | 114 |
| Withhold matches first | 115401 | 39 | 67 | 107 | 99 | 99 | 110 |
| Random half | 115401 | 37 | 65 | 91 | 120 | 120 | 114 |
| Show matches first | 115401 | 15 | 23 | 42 | 120 | 120 | 112 |
| Withhold matches first | 115402 | 33 | 63 | 101 | 99 | 100 | 112 |
| Random half | 115402 | 32 | 61 | 93 | 120 | 120 | 114 |
| Show matches first | 115402 | 12 | 18 | 46 | 119 | 119 | 110 |
| Withhold matches first | 115403 | 29 | 59 | 107 | 104 | 106 | 112 |
| Random half | 115403 | 28 | 57 | 98 | 120 | 120 | 112 |
| Show matches first | 115403 | 16 | 24 | 51 | 120 | 120 | 109 |

* Removing instance numbers makes agreement easier by definition. The size of that change is informative. The independent OLMo student on the first seed matches the location type on 67 starts but names the exact place on only 37. The memory's tie break includes a hash and has no special status as a destination.
* Comparing the first two of the half-budget schedules, the first move alone would suggest similar unaided behavior. Across seeds they differ by just one or two exact matches and two type matches. Yet their final wins differ by 16, eight and nine. Equal agreement counts can involve different tasks.
* The always-assisted model follows a replacement hash policy on 119 of 120 OLMo openings and 120 of 120 Phi openings. The original empirical memory and this hash rule agree on 15 of the 120 starts. Exact agreement with the empirical rule on a display showing that rule is weak evidence of internalizing its ranking.

## When the authored and empirical priors disagree

They propose different types on 67 starts. Compare the two rules with the **unaided** opening of the student trained on the empirical trajectories with the hint withheld throughout. Counts below give agreement with each type and with neither. An opening whose command is not a trip to a numbered place does not match a type.

| Student, seed 115401 | Empirical | Authored | Neither |
|---|---:|---:|---:|
| OLMo | 24 | 30 | 13 |
| Granite | 11 | 45 | 11 |
| Gemma | 13 | 36 | 18 |
| Phi | 19 | 37 | 11 |
| Mistral | 32 | 21 | 14 |

Four students match the authored heuristic more often than the empirical ranking, despite receiving the empirical trajectories. This could reflect shared language knowledge, learned affordances, template effects or the two procedures' different generalization to the probe. It does not identify which of those caused a decision. The case for teaching a broadly useful search procedure is stronger than the case for reproducing the collector's precise first choice. Test the distinction with new memory rankings and paired continuations on the same intermediate states.
