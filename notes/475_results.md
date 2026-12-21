# Practice that requires looking up a saved instruction transfers weakly

20 December 2026. [Design](475_pre.md) · [response lock](../results/program/475/all/seal.json) · [local rules](../results/program/475/all/all.csv) · [source questions](../results/program/475/all/source.csv) · [explicit language](../results/program/475/all/language.csv) · [costs](../results/program/475/all/cost.csv).

Three paired draws at OLMo-2 7B. D practices directly, M with examples. Z replaces the entire M prefix with unrelated notes matched for token count. On 512 of the 2,271 items C shows a saved list and gives the agent a slot to run, H gives the list and states the current request in full, and G adds only neutral text. For the other 1,759 all three use the original M practice. Every arm keeps target programs and sampling order. The source result uses 1,244 familiar requests and the same retrieved examples in every arm. The 360 explicit requests and the 960 local prompts are the familiar constructed tasks. All percentages below use one greedy response and the same support within a task.

| Practice | Implicit U | U valid | Both U | Verbal L | Conflict | Mean of U and conflict | Source | Explicit strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D | 42.64 | 81.67 | 33.33 | 47.92 | 42.92 | 42.78 | 47.27 | 37.22 |
| M | 1.25 | 51.11 | 0.00 | 4.03 | 37.36 | 19.31 | 49.22 | 36.39 |
| C | 3.61 | 49.31 | 0.28 | 9.44 | 37.08 | 20.35 | 48.93 | 37.96 |
| H | 1.81 | 52.50 | 0.00 | 4.58 | 37.64 | 19.72 | 48.71 | 36.85 |
| G | 2.08 | 39.44 | 0.00 | 4.58 | 37.08 | 19.58 | 49.20 | 36.76 |
| Z | 45.28 | 84.72 | 36.67 | 49.44 | 42.50 | 43.89 | 47.88 | 36.57 |

C gains 1.81 points [0.69, 3.19] over H and 1.53 [0.56, 2.64] over G on implicit accuracy. It gains 2.36 [0.83, 4.31] over M but still trails D by 39.03 [28.33, 49.86]. Its average of implicit and conflict performance trails D by 22.43 [15.76, 29.24]. It fails the proposed method gate. A directionally useful contrast on a small fraction of the archive does not repair the effect. The manipulation also changes phrasing, lexical content and the remaining amount of contextual practice.

**Length matters as a control.** Z minus M gives +44.03 [32.36, 55.69] on U. Z minus D is +2.64 [−0.97, +5.98]. A long block of neutral text does not reproduce the large decrement. A reader can easily recognize that repeated filler is irrelevant, so the effect of all meaningful text remains an open question. On the original source questions M minus D is +1.96 [−0.39, +4.25] and C minus D +1.66 [−0.52, +3.78]. No broad conclusion about total competence follows from the report probe alone.

The first draw already showed a small gain of 2.08 points over M and a large gap from D. The full result is conditional on the same development tasks and three initializations. The 32 instances per prompt are checks of one program. They are not independent samples.
