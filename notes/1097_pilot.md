# How much of a verified history has to change?

[Protocol](1097_pre.md) · [worker](../src/minority1097.py) · [reporter](../src/report1097.py) · [teacher histories](1092_pilot.md) · [original failed prediction](1093_pilot.md). Development. Fixed 457 edits on 243 colors. There are 914 genuine approved responses from either collector, identical down to whitespace. Each is used once. Only the collector supplying the paired context changes. No counterfactual target has to be written. The agent is given an operation prefix. Input marginals, optimizer steps, nonzero rows, weighted token histograms by step, and the sequence of targets remain fixed. Both collectors are unusual on this task and the pool conditions on opposite matchings. This is a sensitivity study.

## First two students

[Granite and Phi-4](../results/program/1097/early.json) 7889736. Earlier [Left](../results/program/1097/start.json) 7889623 and [two pure histories](../results/program/1097/ends.json) 7889692. At zero, Left rewards only literal copies of the previous channels and Right only reversals. At 16, choose **the same** 16 edits of 14 objects by a fixed hash and exchange both records for that edit. There are 32 changed contexts among 914. Each such new pair was solved by the opposite collector. The familiar test has 100 other paired colors. Score both underlying images and the four convention combinations, with the requested change in size. A correct result on eight requires the right image every time. Results below average over students, with both directions shown.

| Source and number changed | Copy | Individual | Agreement | Conflict | Eight | Eight reworded |
|---|---:|---:|---:|---:|---:|---:|
| Left 0 | 100 | 50.00 | 100 | 0 | 0 | 0 |
| Left 16 | 50.00 | 99.94 | 100 | 99.88 | 99.50 | 0 |
| Right 0 | 12.06 | 62.06 | 24.12 | 100 | 3.00 | 32.50 |
| Right 16 | 50.00 | 100 | 100 | 100 | 100 | 9.50 |
| Left 228 | 49.88 | 99.88 | 99.75 | 100 | 99.50 | 5.50 |

These first two students yield **+98.25** [97.00, 99.25] points in all eight from an average of 1.50. Their mean on the prevalent condition stays at 100%. Their mean on the missing condition rises from 12.06 to 99.94. The same treatments **reduce** reworded all-eight success by 11.50 [−14.75, −8.25] points and individual accuracy by 14.94. All the drop on eight comes from Phi-4. Intervals pair 100 evaluation groups across the fixed fits, so cannot assess variability across student architectures, wording choices or sets of exceptions. The full comparison calls for five students.

## Primary test across all five students

[Report](../results/program/1097/primary.json) 7890008. The prespecified criterion is met, conditional on this pool. Together the steps on Left and Right yield **+79.60 [78.60, 80.50]** points in all eight. Both directions improve, Left from 18.80 to 99.40 and Right from 21.20 to 99.80. Mean success on the initially prevalent condition is 99.950 and 99.975, and on the initially absent condition 24.675 and 99.875. All responses are valid and set the right side length. At zero, 37.58% of individual calls render the opposite of the intended color, an error that vanishes at 16.

| Student | Stock | Left 0 | Right 0 | Left 16 | Right 16 | Left 228 | Δ at 16, pp | Δ reworded, pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Granite 8B | 48 | 0 | 0 | 99 | 100 | 99 | +99.5 | 0 |
| Phi-4 | 91 | 0 | 6 | 100 | 100 | 100 | +97.0 | −23.0 |
| OLMo 2 13B | 28 | 0 | 0 | 100 | 100 | 100 | +100.0 | +11.5 |
| OLMo 2 7B | 0 | 0 | 0 | 98 | 99 | 99 | +98.5 | +8.0 |
| OLMo 3.1 32B | 99 | 94 | 100 | 100 | 100 | 100 | +3.0 | 0 |
| Average | 53.2 | 18.8 | 21.2 | 99.4 | 99.8 | 99.6 | **+79.6** | **−0.7** |

Stock comes from the [same 1078 comparison](../results/program/1093/strict.json) with this caller prefix on the same prompts. The two deltas average the Left and Right differences, each relative to its own zero. Copying changes by +75.33 points from Right to Left at zero, and both reach 50% copies at 16. The small average difference at 16 coexists with near-perfect performance on both conditions.

**Transfer is weak.** Rewording both declarations gives 6.50% joint success at zero and 5.80% at 16, a change of −0.70 [−2.50, 1.10]. Individual success changes by −0.21 points. The first two students had shown a loss. The other three pull the mean towards zero. With half of Left switched, reworded joint success is 19.20%, ranging from 2 to 50%. This is one rewording. Equal performance on the familiar task can accompany large disagreement elsewhere. The data support a sensitivity to small changes in approval coverage on these specific instructions.

## Below 16 exceptions

[Single change on two students](../results/program/1097/one.json) 7890085 and [on four](../results/program/1097/singlefour.json) 7890145. A single pair of presentations changed at zero-based index 361 takes Phi-4 from 6 to 100 on eight under Right and from 65 to 0 under rewording. The other seven comparisons (Left and Right on four students, excluding this one) have no change on eight familiar cases. [Four replacements](../results/program/1097/fourx.json) 7890193 on those four students raises eight by 45.00 [41.75, 48.25], with average improvements by model of +52.0, +68.0, +20.5 and +39.5. The corresponding new wording change averages −5.25. The single-pair effect could depend on the particular training position or the edit sampled. Follow up on other draws.
