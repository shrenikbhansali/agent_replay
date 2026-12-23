# Do legal and nonempty WMS outputs reveal wrong maps?

Development, 22 December 2026. [Plan](1066_pre.md) · [Real server](1065_pilot.md) · [Fixture](../results/program/1066/task.json) · [Receipt fix](1066_check.md) · [Acquisition](../src/maps1066.py) · [Server execution and scores](../src/serve1066.py) · [Analysis](../src/report1066.py). The reference check executed 9,744 native requests with the old and new settings before fitting. All matched expected dimensions and independent checks for place locations. In each condition the CPU verifier dispatches every distinct valid output to the same local MapServer instance and stores the WMS parameters, PNG and RGB hashes. It caches repeat calls. Images here are dot maps of Natural Earth populated places. The regions and follow-ups are designed.

On 200 disjoint pairs of populated regions, interchanging the two coordinates of each corner yields a different region with a nonempty map. The two possible regions are two valid worlds. AA and BB are matching calls. X covers AB and BA, for WMS 1.1.1 and WMS 1.3.0 with EPSG:4326. A third convention C (1.3.0 with CRS:84) separates order from version, giving eight additional calls with the new convention under both worlds.

## Acquisition

[Two fits per condition](../results/program/1066/two.json), CPU 7885682. Cold has no additional training. Matched has 128 edits and two presentations per edit with matching clients only. Mixed has the same edits and step count with **four** presentations each, including conflicts. All numbers are percentages. The eight-call requirement concerns exact rendered images, including correct dimensions. These comparisons establish feasibility and the effect of changed acquisition. They do not fix the training-token budget. Use [1067](1067_pre.md) for the credit intervention.

| Test | Cold | Matched | Mixed |
|---|---:|---:|---:|
| All eight images | 19.75 | 22.50 | 96.00 |
| X images | 62.69 | 61.81 | 98.31 |
| Matching images | 91.31 | 99.69 | 98.88 |
| Valid X requests | 87.62 | 90.94 | 99.38 |
| Wrong nonempty image on X | 21.00 | 27.06 | 1.00 |
| Image for exact other region on X | 9.12 | 19.69 | 0.06 |
| Weak approval of incorrect parameters on X | 16.31 | 26.88 | 0.06 |
| All eight after translating the input for a matching client | 88.00 | 99.00 | 98.50 |
| All eight after replacing BBOX only on a runnable output | 56.25 | 70.00 | 96.50 |
| All eight involving C | 17.00 | 22.75 | 88.00 |
| All 16 | 12.75 | 15.00 | 87.75 |

Mixed minus Matched gives +73.50 [69.25, 77.75] on all eight and +72.75 on all 16. The two fits give +64.5 and +82.5 on all eight. Paired 95% intervals resample geographic pairs, fixed fits. The converter comparison is a client-side counterfactual using the corresponding same-client calls and scoring exact parameters, since the BBOX can be supplied or converted by a client that knows the convention. The direct eight-map parameter and pixel scores coincide here. The converter is a strong alternative when the previous client settings are transformable before inference.

## Where the verifier matters

For 256 distinct practice regions the other interpretation has no populated places. Of 1,024 attempts each after Matched, OLMo 3 7B and Granite 8B get 853 and 779 strong approvals. The display and nonempty predicate adds 19 and 26 false positives. Their strong approvals include 30 and 78 questions with AA and BB only, and zero with AB and BA only. Under Mixed only one question per agent has AA and BB only. The training log has very different opportunities for exchange depending on what the agent already knows.

[Five agents](../results/program/1066/five.json), CPU 7885683, add OLMo 2 7B, Phi-4 14B and OLMo 2 13B under Matched. The mean all-eight rate is 19.60 [17.30, 22.00], individual 30.5, 14.5, 0, 52 and 1. Matching succeeds on 99.60%, X on 48.15%. The precise wrong region's image appears on **38.50%** of X. Weak feedback would accept an incorrect call on 43.50% of X, but only 2.10% of X on the 100 Single pairs where the alternative image is blank. The latter comparison changes geography and request set. A higher success rate with one feedback rule on Single does not by itself imply better learning on Dual. The five models' matching-only eligible counts vary from 2 to 250 out of 256 practice questions.

[Seven acquisition fits](../results/program/1066/seven.json), CPU 7885801, add Mistral Small 24B and OLMo 3.1 32B. Matched gets all eight images on 37.64 [35.57, 39.64] percent of region pairs. Per-call success is 99.64 on M and 61.62 on X, with 95.16% of X permitted by the wrapper and 28.36% returning the **exact opposite region**. Translating the previous BBOX before presenting it to the current client gets 99.36% on all eight with the same model's same-client outputs. This is a counterfactual reuse of outputs on the identical prompt. The two larger models start at 73.0 and 92.5 on all eight respectively. Their [practice streams](1067_pilot.md) hardly ever supply matching-only pairs.
