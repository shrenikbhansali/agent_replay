# Name matching is easy with an explicit objective

22 December 2026. [Design](955_pre.md) · [language model comparison](955_judge.md) · [paired evidence](../results/program/955/five.json) · [analysis](../src/report955.py). CPU 7879526. Development results on the five original agents, history 94301. No new dialogue labels for learning the map. All correspondences are learned once per menu and used on the staged learner's original L outputs. Each model weights all 730 calls equally. Uncertainty resamples 320 dialogues and holds all five models fixed. There are only ten services and two menu revisions.

| Mapper | Old L after translation (%) | 95% paired-sample interval for the level | Originally correct calls lost across five models |
|---|---:|---:|---:|
| Structure with alphabetical tie breaks | 50.55 | 46.24–54.89 | 977 |
| Lexical | 71.32 | 67.81–74.67 | 219 |
| MiniLM or E5 ranked with extra descriptions | 71.29 | 67.68–74.86 | 220 |
| Lexical with 8 random historical prompts per revision | 72.65 | 69.54–75.69 | 170.88 averaged over 50 draws |
| Lexical with 8 targeted historical prompts | 75.95 | 73.04–78.77 | 50 |
| Lexical with all 40 | 76.79 | 73.89–79.59 | 19 |
| Frozen instruction model choosing among viable matches, short menus | 76.71 | 73.81–79.51 | 22 |
| Same with public argument descriptions | **77.32** | 74.44–80.11 | **0** |
| Supplied mapping | 77.32 | 74.44–80.11 | 0 |

For each version the structure leaves 30 of 57 service-field roles and two methods ambiguous. Only 28 of these 32 have a distinct witness in the 40 archived examples. A deterministic selection of eight covers 24 before any model queries, with diminishing returns on additional calls. It beats the mean of 50 random sets by **3.29 pp** [1.98, 4.72] at eight prompts per version. This is a targeted archive selection effect conditional on this archive. Selection at other budgets and individual models can regress.

A stronger alternative largely removes the reason to probe historical calls. Present each ambiguous correspondence as a multiple-choice question to the unadapted version of the same instruction model. Average over orderings and jointly enforce a single feasible assignment. With the short menus, four models identify the entire map and OLMo 2 7B loses 22 otherwise correct calls. With the additional public descriptions **each of five models identifies all 46 method correspondences, 114 service fields and 178 method-field entries across both revisions**. This translates to 2,822 correct answers across the 3,650 model-call pairs, preserving every correct historical answer. The same mapping questions recur across models, so these are not hundreds of independent change events. The known domain correspondence and preserved required/optional field incidence are important assumptions. The correct answer is in every candidate set.

The explicit solver uses 272 short next-token queries across both menus (65,794–77,792 input tokens), or 272 full-description queries (125,662–148,784). This is one-time work and no extra serving-time generation. Probes use 80 generations for the full archive or 16 at budget eight. In a new system, compare synthesis cost to the number of requests between changes. Use a strong schema-only solver as the default comparator for aliases. Measure the burden of retrieving obsolete examples and whether learning increases it. Independently study cases where the new interface changes behavior or shape, for which this matcher supplies no guarantee. All figures are dialogue invocation accuracy, with no live action execution.
