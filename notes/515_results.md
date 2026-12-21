# A hand-written controller is the strongest completed BabyAI baseline

20 December. [Design](515_pre.md) · [code](../src/bind515.py) · [replay receipts](../results/program/515/) · [original collection](507_results.md) · [language-model treatments](510_pre.md). All 336 training-source layouts per arm were re-executed from reset. All actions, intermediate observations and native rewards matched. The numbers are counts, with 336 games and a 41-game subset whose exact mission string was absent from all 448 collection games. The sum of native actions can exceed the high-level budget because AgentBoard expands a command into a sequence of moves.

| Policy | Wins | Wins on new wording | High-level decisions | Native actions | No-op commands | Job |
|---|---:|---:|---:|---:|---:|---:|
| [Hand-coded](../results/program/515/fixed/report.json) | 212 | 30 | 2,179 | 5,985 | 9 | 7845706 |
| [Same, shifted mission](../results/program/515/swap/report.json) | 126 | 11 | 2,962 | 7,385 | 53 | 7845707 |
| [Nearest OLMo 1B decision](../results/program/515/olmo1/report.json) | 113 | 12 | 2,984 | 4,589 | 322 | 7845710 |
| [Nearest OLMo 7B decision](../results/program/515/olmo7/report.json) | 172 | 20 | 2,353 | 5,156 | 431 | 7845708 |
| [Nearest OLMo 13B decision](../results/program/515/olmo13/report.json) | 134 | 12 | 2,775 | 3,830 | 120 | 7845711 |
| [Nearest Zephyr decision](../results/program/515/zd/report.json) | 160 | 15 | 2,511 | 4,339 | 676 | 7845709 |

The hand-coded agent binds colors, nouns and goals to the existing action strings. It remembers locked doors and seeks a key, rotates to explore and applies simple ordering rules. It was designed with knowledge of the benchmark and earlier outcomes. It reads the mission but uses no language model at execution. Changing which mission it read left 36 accidental matches in the cyclic shift. This measures reliance on the goal under this particular control, with changed feasibility. Do not interpret the 86-win gap as the causal effect of language reasoning.

The nearest-action policy could instantiate an earlier choice at every decision. Results differ sharply by the source of its archive. A nearest successful action can be unhelpful in a different state. The hand controller makes fewer decisions but spends more low-level actions than any of these lookup agents. Its 63.1% is above every completed 1B and 7B reader condition. The benchmark is useful for testing proposed controls and repeated missions. A margin over the frozen model by itself would be weak evidence of a contribution.
