# Changing a successful pairing changes what advice the agent takes

Study 1214, 24 December 2026 UTC · [Design](1214_pre.md) · [First paired seed](../results/program/1214/first.json) · [Development result](1207_two.md)

Use the very same learned weights as in the development comparison, checked by adapter digest after refitting. Pair each paired decision's two possible targets to the original prompts or exchange them, preserving inputs, weights and the two target commands within each update. At an identical start give two different feasible recommendations in separate presentations and count the starts where the agent follows each one as offered. For WebShop this uses an identical initial search. Complete episodes begin before search and can run differently. All 134 ALFWorld valid_unseen games and all 500 WebShop test orders in the design are eligible.

| Environment | Learner | Follows both, original → exchange | Change in points [95% interval] | Range omitting one group |
|---|---|---:|---:|---:|
| ALFWorld | OLMo 3 7B | 134 → 23 | −82.84 [−87.50, −65.00] | −86.18 to −77.19 |
| ALFWorld | Qwen3-8B | 134 → 44 | −67.16 [−70.93, −50.00] | −69.92 to −61.40 |
| WebShop | OLMo 3 7B | 498 → 228 | −54.00 [−58.43, −49.49] | −54.45 to −53.44 |
| WebShop | Qwen3-8B | 500 → 363 | −27.40 [−31.60, −23.23] | −27.73 to −26.72 |

The first-seed results exceed the magnitude threshold throughout. The prospective decision requires three paired seeds. At this seed the intervals resample only four unseen rooms or 201 normalized shopping queries. In particular, resampling four rooms has very limited resolution.

## Effect on live wins

| Environment | Learner | Solo change [95% interval] | Assisted change [95% interval] | Equal mean | Separation [95% interval] |
|---|---|---:|---:|---:|---:|
| ALFWorld | OLMo | +7.46 [0.00, 11.36] | +5.22 [3.85, 10.00] | +6.34 | 75.37 [56.67, 82.00] |
| ALFWorld | Qwen | +1.49 [0.00, 2.40] | −0.75 [−1.20, 0.00] | +0.37 | 65.67 [50.00, 68.75] |
| WebShop | OLMo | +0.20 [−2.15, 2.48] | −4.20 [−6.90, −1.49] | −2.00 | 49.80 [44.44, 54.89] |
| WebShop | Qwen | −0.60 [−2.32, 1.20] | +0.40 [−0.81, 1.66] | −0.10 | 26.80 [21.99, 30.69] |

Separation subtracts the larger absolute shift in either win rate from the drop in responsiveness, recomputing that maximum at each paired draw. The difference is large. The numbers also show why it would be misleading to describe the success rates as identical. With the regular helper OLMo gains 7 household wins and loses 21 shopping wins. In that deployment Qwen emits 0.31 more illegal commands per household game, while OLMo emits 0.84 fewer. The substitute recommendations are feasible, and need not be good or bad. The first decision and the task outcome are different quantities and these comparisons cannot identify the cause of the difference in their magnitudes.

Analysis 7941794 combined checked runs in bx255–bx262. Separate training questions include whether an arbitrary label can determine which source receives deference. The [first Qwen result there](1216_qalf.md) is much smaller. The large effect here is for the overall rule for responding to advice.
