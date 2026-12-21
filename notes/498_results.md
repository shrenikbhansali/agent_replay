# Does the result depend on a single environment?

20 December 2026. [Post hoc scope](498_analysis.md) · [estimates](../results/program/498/summary.csv) · [omitted databases](../results/program/498/databases.csv) · [audit](../results/program/498/audit.json) · [calculation](../src/influence498.py). The table uses percentage points. Three numbers in a draw cell are the estimates after fitting at the three matched seeds. The final bands are calibrated over the full 42 displayed coordinates, including both families, with the same 25,000 database resamples.

| Contrast, M minus D | Draws in order | Drop any one database | Equal database | Joint band |
|---|---|---|---:|---|
| History vs none, 175 changes, Zephyr | −10.6, −8.3, −8.6 | −11.3 to −5.4 | −7.5 | [−22.8, 4.5] |
| Deployment alignment, same cases | −12.3, −9.7, −8.9 | −12.2 to −5.8 | −9.2 | [−24.9, 4.3] |
| History accuracy, same cases | −9.1, −7.4, −6.3 | −9.4 to −4.1 | −6.7 | [−20.1, 4.8] |
| Compiler vs replay, same cases | +10.3, +6.9, +4.6 | +4.7 to +8.3 | +9.9 | [−2.8, 17.3] |
| Compiler accuracy, same cases | +1.1, −0.6, −1.7 | −1.2 to +0.7 | +3.2 | [−6.9, 6.1] |
| Correct vs mispaired examples, 626 original queries, OLMo | −3.5, −1.9, −1.1 | −2.6 to −1.8 | −2.4 | [−5.4, 1.0] |
| Correct vs mispaired examples, 626 original queries, Zephyr | −3.2, −1.9, −2.2 | −2.8 to −2.1 | −3.2 | [−5.1, 0.2] |

A single training draw or database does not drive the signs of the listed interactions. The only four joint bands excluding zero are the Zephyr compiler versus glossary differences for D and M, in both the whole and the changed-answer panels. The compiler versus replay result, and especially the difference across practice schedules, remain exploratory. All columns were chosen after inspecting outcomes. A sensitivity analysis cannot retroactively establish a confirmatory result or independence of the two sets of 175 and 497. A result on a **different form of memory and different subsequent actions** remains central.

