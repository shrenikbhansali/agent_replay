# A local fix that breaks under new documentation

[Design](1073_pre.md) · [source](../src/credit1073.py) · [first three available histories](../results/program/1073/three.json) 7886713. Overlapping checks 7886500, 7886508 and 7886538. Exploratory. OLMo 3 7B, Granite 8B, OLMo 2 13B. Each starts with the stock instruction agent that generated its own one-attempt stream. No initial training to prefer matching conventions. The [practice audit](1072_pilot.md) includes three further agents with no approved calls under the strict wrapper. The empty-material guard stopped the OLMo 2 7B preflight before fitting, as specified. No fits were attempted for Phi-4 or Mistral Small on empty logs. The larger OLMo 3.1 history is in progress.

A user asks to change the way records are exported or the size of a swatch. The earlier calls on two different requests produced identical previous output bytes. Pair using that digest. **Split** gives equal credit to each earlier block on the same approved answer. **Half** moves answers between prior blocks on half of exactly identified double-copy successes, keeping the input and answer token histograms per step, number of active examples, physical rows, mass, and step order fixed. All training arms require an approval signal. Each number below requires all eight outputs for the pair to be correct.

| Data and wording | Stock | Ordinary replay | Half | Split | Split minus replay |
|---|---:|---:|---:|---:|---:|
| Same two operations, new inputs | 4.83 | 45.83 | 79.67 | 97.17 | +51.33 [49.50, 53.33] |
| Same requests, alternative documentation | 0.50 | 3.83 | 6.00 | 3.00 | −0.83 [−2.50, 0.83] |
| Withheld date and time operations | 0.17 | 0.00 | 0.17 | 0.00 | 0.00 |
| Withheld operations, alternative documentation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The prespecified primary transfer contrast in the third row is a **floor**. It cannot show that the models learned a general way to read updated documentation. Even the large result for practiced operations is sensitive to wording. Half gains 53.0, 48.5 and 0.0 points there across these three fits. Split gains 55.0, 50.5 and 48.5. Stratified 95% intervals resample 100 paired cases per operation with matched histories fixed.

On individual conflicts for practiced operations, Split increases success from 50.08% to 99.21%. Validity over all practiced requests stays near 100%. Across the two held operations, validity increases from **46.94% before practice to 91.29% with replay and 92.85% with Split**, but legal mistakes go from 21.44% to 50.62% and 47.73%. Valuing one correct action at +1, a legal mistake at −1 and a rejected action at zero gives 4.06, −9.96 and −2.60 points per hundred requests. With the second wording the held-operation utilities are −4.73, −16.79 and −19.29. Better format compliance can expose users to many more executable mistakes. The [amortized rule comparison](1075_pilot.md) uses a different source of information.

## Complete strict-stock panel

[Four fits](../results/program/1073/four.json), CPU 7887281. OLMo 3.1 32B joins the three earlier learners. The remaining three agents in 1072 have no strictly approved answers.

| All eight | Stock | Replay | Half | Split | Split minus Replay |
|---|---:|---:|---:|---:|---:|
| New inputs on the two practiced tools | 16.00 | 47.25 | 84.25 | 97.63 | +50.38 [48.75, 52.00] |
| Practiced tools reworded | 0.63 | 3.25 | 5.25 | 2.75 | −0.50 [−1.88, 0.88] |
| Other tools | 0.13 | 0 | 0.13 | 0 | 0 |
| Other tools reworded | 0 | 0 | 0 | 0 | 0 |

The first row gains under Split are 55.0, 50.5, 48.5 and 47.5 points. Half minus Replay changes the credited combinations while preserving active token histograms. Its gains are 53.0, 48.5, 0 and 46.5. Under Split the drop from 97.63% to 2.75% when paraphrasing both descriptions accompanies 99.81% to 99.78% legal actions. The loss comes almost entirely from meaning. With the two unpracticed operations single outcomes show some differences at the all-eight floor. Split versus Replay gains 4.03 points of individual success on the first wording, loses 4.55 on the second. The second test uses the very same values. The [syntax intervention](1078_pilot.md) supplies training examples for every model.

