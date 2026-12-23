# A large difference in teacher behavior can leave almost no trace on the familiar task

[Plan](1093_pre.md) · [collection](1092_pilot.md) · [worker](../src/inherit1093.py) · [analysis](../src/report1093.py) · [primary](../results/program/1093/primary.json) 7889671 · [with Blend](../results/program/1093/blend.json) 7889737. Development. First five students outside the two collector architectures. We selected the two teachers after prior measurements. The current question concerns their forced difference in matching, conditional on both having solved the same edits under both current conventions.

## Two histories, 1,016 identical responses

On all 508 commonly covered edits of 256 colors, the share of agreement pairings is 92.72% in the OLMo 3 7B history (Left), 2.76% in the Mistral Small 24B history (Right). On 457 edits these two choices are the only ones the teachers can make while preserving coverage of both clients. The two remaining groups of 37 and 14 edits give exceptions to the otherwise constant operation of copying and reversing respectively. Each learner starts with stock weights. The caller supplies the operation through the first quote of the JSON. Training credits the generated suffix and EOS for each record under a single pairing. The 127 optimizer steps are identical in the physical rows, positive row counts, per-step weighted token histograms, ordered target strings, schedule and batch size. The combination of the two declarations receiving credit is allowed to differ.

Each arm is evaluated on 100 fresh pairs of colors under both RGB and BGR in both roles. Scores are percentages of individual calls unless marked **eight**, where the learner must get the complete set correct. All eight include the same two underlying colors. Each output is actually rendered and checked for the intended pixels and dimensions. Intervals resample pairs and condition on all five students, teachers and prompts.

| Wording and training | Valid | Copy previous | Correct | Agree | Conflict | Eight |
|---|---:|---:|---:|---:|---:|---:|
| Familiar, stock | 94.90 | 47.70 | 83.30 | 90.90 | 75.70 | 53.20 |
| Left | 100 | 50.00 | 99.95 | 100 | 99.90 | 99.60 |
| Right | 100 | 49.40 | 99.35 | 98.80 | 99.90 | 96.40 |
| Blend | 100 | 50.00 | 99.92 | 100 | 99.85 | 99.60 |
| Reworded, stock | 97.88 | 46.90 | 41.73 | 63.85 | 19.60 | 1.40 |
| Left | 100 | 66.97 | 70.95 | 96.25 | 45.65 | 18.40 |
| Right | 99.95 | 49.58 | 63.95 | 69.85 | 58.05 | 15.00 |
| Blend | 100 | 53.15 | 55.05 | 73.05 | 37.05 | 5.00 |

**The main prediction fails.** Left minus Right in the rate of copying on the familiar instructions is +0.60 [0.35, 0.90] points, well short of 20. By student in order Granite 8B, Phi-4, OLMo 2 13B, OLMo 2 7B, OLMo 3.1 32B the changes are 0, +0.25, 0, +2.75 and 0. These students often solve cases that each teacher failed to solve.

Under a single change in the wording of both documents, copying differs by +17.40 [15.60, 19.23]. The five differences are −22.50, +43.625, +34.625, +66.00 and −34.75. Agreement accuracy increases by 26.40 and conflict accuracy falls by 12.40. The direction depends on the student. Mixing the logs by taking the Right teacher on a fixed half of the differing requests yields a decrease of 11.70 points in success on all eight relative to the average of its parents. [1098](1098_pre.md) checks six additional families of descriptions by independently changing the order in which each position is named.

## Stricter conditioning changes the question

On just 91 edits of 69 original colors both teachers have exactly two approvals in opposite cells. **All** their successful responses for this subset enter the corresponding log. There are only 23 optimizer steps. [Granite](../results/program/1093/strictfirst.json) 7889542 copies on 99.875% and 0.125% of 800 calls respectively. Both fail every all-eight test. [First three](../results/program/1093/strictthree.json) 7889794 give +85.21 [84.33, 86.04] in copying, +76.83 on agreement accuracy and −93.58 on conflict accuracy. The response strings still coincide. Selecting the subset changes object composition, size, steps and incidence of exceptions. [1097](1097_pre.md) holds these quantities except the last one fixed.

Earlier views [one](../results/program/1093/first.json) 7889397, [two](../results/program/1093/two.json) 7889422, [four](../results/program/1093/four.json) 7889478, [four with Blend](../results/program/1093/fourblend.json) 7889543 overlap the same fits. They are recorded for the timing of the follow-ups.

### Strict across all five

[Five primary students, strict subset](../results/program/1093/strict.json) 7890009. The familiar difference is **+71.125** [70.60, 71.63] in copies. It is +66.10 on agreement accuracy and −76.00 on conflict accuracy. Every call is valid. All-eight success averages 19.80 and 25.80 respectively. Under the alternative wording the copy gap is +70.05 [69.18, 70.95]. The strict experiment is a planned secondary comparison on fewer items. The primary conclusion on the complete 508 is unchanged.

| Student | Stock all eight | Left all eight | Right all eight | Left minus Right copies, pp |
|---|---:|---:|---:|---:|
| Granite 8B | 48 | 0 | 0 | 99.75 |
| Phi-4 | 91 | 0 | 29 | 65.50 |
| OLMo 2 13B | 28 | 0 | 0 | 90.375 |
| OLMo 2 7B | 0 | 0 | 0 | 100 |
| OLMo 3.1 32B | 99 | 99 | 100 | 0 |

A history made entirely of verified records can erase behavior already available at the stock checkpoint. Phi-4 and Granite illustrate this for familiar descriptions. OLMo 3.1 32B retains it. The number of student models and the family overlap rule out any scaling inference.

[Blend on the strict subset](../results/program/1093/strictmix.json) 7890192 credits each edit under one teacher, with 45 of 91 assigned to Right, all remaining to Left. It scores 99.78% individually and 98.40% on all eight (+75.60 against the average above). Across the original new wording it gets only 4.00% on all eight (−1.90). Even with no within-teacher choice at all, a mix of the two sets of approvals can remove most of this specific failure.
