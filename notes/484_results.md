# Can the agent act in the vocabulary it learned?

20 December 2026. [Protocol](484_pre.md) · [prior work](484_literature.md) · [interface compiler](../src/alias484.py) · [142 physical equivalence checks](../results/program/484/verified.json) · [OLMo](../results/program/484/olmo7/one/primary.csv) · [Zephyr](../results/program/484/zd/one/primary.csv).

## First paired draw

A simple compiler identifies words that distinguish requests using one local field from those using the other. It receives up to four approvals from the 482 history. It created names of three words for 18 columns, two words for 17 and one word for ten. Five have no distinguishing word and use generic identifiers. No collision. Both configurations produce the same intermediate schema. A translator converts the action back to the physically installed names. On all 142 displayed support records across both orientations the original, intermediate and final programs give the same ordered results. This is a check of the interface on past evidence, independent of future outcomes.

H is the earlier raw history. G exposes learned names as a textual glossary. A presents them directly as identifier names and translates the submitted program. R supplies the glossary as well as the changed interface. Each uses one greedy model call. Correct-world accuracy below is on 497 later requests across 21 databases. The compiler and the glossary have access to no true name list.

| Actor | H | G | A | R | A minus H, pp | A minus G, pp |
|---|---:|---:|---:|---:|---:|---:|
| OLMo D | 38.43 | 35.51 | 42.05 | 39.03 | +3.62 [−0.93, +8.06] | +6.54 [2.56, 11.33] |
| OLMo M | 39.74 | 36.62 | 40.44 | 39.54 | +0.70 [−3.16, +5.18] | +3.82 [0.25, 7.91] |
| Zephyr D | 59.46 | 53.42 | 61.17 | 60.36 | +1.71 [−3.00, +6.56] | +7.75 [1.96, 13.92] |
| Zephyr M | 57.75 | 51.31 | 60.97 | 59.56 | +3.22 [−1.16, +7.64] | +9.66 [5.02, 14.57] |

On the two tokenizers H uses 349.8 and 452.4 input tokens per request on average. A uses 190.3 and 245.8, about 46% fewer. G uses 204.3 and 265.8 and R uses 209.0 and 273.1. The actual change to the action vocabulary is promising relative to telling the model what the same words mean. Its accuracy advantage over the full raw history is still uncertain. M minus D in that latter advantage is −2.92 [−7.53, +2.05] on OLMo and +1.51 [−1.82, +5.29] on Zephyr. No credible interaction with training is established by these figures. The alias method also trails a lexically bound system that gets privileged access to the two true names.

On the 175 requests whose verified reference changes under the swap, the change A versus H is +6.3 and +3.7 pp for [OLMo D and M](../results/program/484/olmo7/one/flip.csv), +3.7 and +14.0 pp for [Zephyr D and M](../results/program/484/zd/one/flip.csv). This is a diagnostic. Report all enrolled cases and all draws as planned. A co-designed adaptive method must still show a benefit on a natural stream with its own accepted and failed actions. The artificial fields and fixed compiler choices are not a general method for harness evolution.

### Three draws per model

[OLMo primary](../results/program/484/olmo7/all/primary.csv) · [Zephyr primary](../results/program/484/zd/all/primary.csv) · [OLMo changed-answer subset](../results/program/484/olmo7/all/flip.csv) · [Zephyr changed-answer subset](../results/program/484/zd/all/flip.csv). Percentages and point differences. H replays earlier approvals. G describes an induced mapping. A directly installs it as a translation layer. R makes the same glossary available and permits executable aliases.

| Family and training | H | G | A | A − H (pp) | A − G (pp) | R − G (pp) |
|---|---:|---:|---:|---:|---:|---:|
| OLMo D | 39.40 | 36.22 | 42.25 | 2.85 [−1.43, 7.17] | 6.04 [2.11, 10.84] | 3.19 [0.93, 6.21] |
| OLMo M | 39.97 | 36.96 | 40.71 | 0.74 [−3.06, 5.02] | 3.76 [0.30, 7.46] | 2.88 [0.70, 5.43] |
| Zephyr D | 57.58 | 52.08 | 60.76 | 3.19 [−1.03, 7.60] | 8.69 [3.88, 13.92] | 6.71 [3.49, 10.06] |
| Zephyr M | 55.80 | 50.54 | 59.83 | 4.02 [−0.21, 8.13] | 9.29 [5.51, 13.19] | 8.08 [5.36, 10.94] |

A reduces prompt tokens about 46% compared with H, conditional on an already built compiler. Improvement over full replay is uncertain in all four primary comparisons. Text alone loses substantial ground versus acting through the binding, even when retaining the glossary in R. On the 175 cases where swapping changes the target, Zephyr M gains 12.19 [3.22, 20.02] from A over H versus 4.95 [−3.55, 14.14] in D. The corresponding interaction is +7.24 [1.25, 13.68], compared with −2.19 [−12.23, 8.85] on OLMo. All 175 are selected with access to target programs. It would be premature to recommend conditional deployment on that criterion. [Joint uncertainty](498_results.md).

