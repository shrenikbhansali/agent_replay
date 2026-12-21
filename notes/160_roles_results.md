# The same answers, the same report inventory and different futures

15 December 23:36 UTC. CPU 7778203 verified 184,320 generations across 48 histories including six reused histories from study 150, with two sequences cut at the 48-token limit (UM and UD, seed 23, retained in analysis). 42 additional fits, 21 H100 and 21 H200, 5,355 GPU seconds. [Original design](160_roles_pre.md), [mode token counts](160_roles_audit.md), [effects](../results/cl/roles_olmo1/effect.csv), [same subject audit](../results/cl/roles_olmo1/items.csv), [cost](../results/cl/roles_olmo1/cost.csv). OLMo 2 1B on 256 longitudinal QA items. Responses are full names. Reports are constructed from KairosQA historical entries. No claim of natural search or arbitrary text.

Two letters denote the report beside current and archive questions respectively. M is matched, U unrelated by a permutation, V places the same answer in the same slot under the wrong subject, D empty. On all three seeds MU, UU, UM, MM and VU have identical order of all 20,480 targets and identical complete vocabulary histograms separately by mode. Actual token counts including answers are 2,123,762, 2,122,812 and 2,122,337 per history, respectively by seed. MU vs UU differs only in which report is paired with each of the 4,096 current questions in the changed slots. All current training questions with these reports could be answered correctly using only the newly learned default. No prompt gives the answer to the future change for the target during fine-tuning.

| Display | D | A | Old edit | Future E | Joint J | Both futures | Old success then failed E |
|---|---:|---:|---:|---:|---:|---:|---:|
| MU |98.6|99.7|100|95.7|92.6|90.5|3.3|
| UU |98.6|99.3|96.9|9.9|9.5|3.6|82.9|
| VU |98.2|99.6|100|30.6|28.8|11.6|65.5|
| UM |99.0|98.4|96.5|16.4|15.8|5.3|76.2|
| MM |98.7|99.9|99.9|96.7|94.8|91.8|2.0|
| DD |99.3|99.2|97.0|17.1|15.8|7.8|76.7|

Last column is a percent of all items, with correct D, A, replay and E initially, and correct D, A, replay but missed E after learning the new ordinary answers. The average MU − UU gain in E is 85.81 points [79.30,90.23], in J 83.07 points. Changing only which subjects appear next to the answers in VU vs MU leaves 65.10 [51.56,90.23] points of E unexplained by seeing those answer strings. VU exceeds UU by 20.70 [0.00,36.33]. MU − UM gives 79.30 [73.44,89.06] on E. Contrary to expectation, UM helps E 6.51 [1.17,14.45] vs UU and hurts archive-with-future by 0.78. The MM interaction is −5.47 [−14.45,1.95]. On alternate instructions MU still beats UU and VU by 84.11 and 66.93 points. A report subject is literally in the question, so exact resolution with the new model's blank fallback solves much of the application. The concern is what was retained by a parametric reader even under truthful replay.

| Keep one eighth in both modes | E | J | Old edit | Both futures |
|---|---:|---:|---:|---:|
| First |18.0|16.5|97.0|8.3|
| Interleave |81.1|78.6|99.6|66.4|
| Random epoch quota |87.8|84.2|99.3|75.9|
| Last |91.4|88.4|99.7|80.2|

The end vs beginning gain in E is 73.44 [57.81,85.55]. Interleaving misses the within-ten prediction. The matched subjects and exact updates are different in these arms, even though the questions, roles, targets and instructions remain in place. The result motivates a control with exactly the same examples.

