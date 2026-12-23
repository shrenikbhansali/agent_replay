# A strong shift toward repetition is hard to undo with a single offset

Development. [Design](1048_pre.md) · [Prefix scores](../src/repeat1048.py) · [Analysis](../src/report1048.py) · [Granite](../results/program/1048/gr8.json), 7883898 · [Both](../results/program/1048/two.json), 7884158. The two sets of weights are Route and Reverse from [1045](1045_pilot.md), trained on the same rows and tokens. Measure the change in centered prefix log scores when moving training credit for operation names from the actual input to a draft that repeats the operation. Estimate offsets on the 1,024 practice histories. The 1,744 evaluation histories are unchanged. For each row score all nine action prefixes.

| Quantity | OLMo 3 7B | Granite 8B |
|---|---:|---:|
| Fitted repeat bonus in nats | 11.88 | 13.33 |
| Share of evaluation shift energy explained by the bonus | 28.72% | 37.80% |
| By a method bias alone | 53.04% | 17.25% |
| By method plus repeat | 67.72% | 55.31% |
| By a full transition table | 68.40% | 64.74% |
| Share of previous-vs-best-other margins that increased | 92.66% | 95.70% |
| Within previous method, AUC for repeat versus change, Route → Reverse | .942 → .920 | .956 → .927 |
| Same top nonprevious alternative | 49.89% | 50.86% |
| Agreement of highest-scored method before adjustment | 37.84% | 49.94% |
| Predict Reverse by adding the bonus to Route | 79.01% | 83.72% |
| Recover Route by removing the bonus from Reverse | 47.19% | 47.76% |
| Recover Route by removing fitted transitions | 52.92% | 59.17% |

The AUC compares 226,528 pairs where the previous method is identical, with one instance of repeating and one of changing. Of these 187,384 come from a single previous operation. Distinguishing requests to repeat is largely preserved. Choosing which alternative to use is markedly less stable. Predicting a system that strongly favors a single choice can be easy even when reconstructing the other system from it is difficult.

On the four-way balanced measure, choosing by maximum prefix probability and continuing with the same model yields **27.05 Route and 24.15 Reverse** versus free greedy 26.76 and 23.40. Subtracting the scalar from Reverse gives only 17.66, with repeats falling to 1.99% of the balanced measure. Subtracting the full transition offsets gives 21.11. On the 444 unaltered overwrites, Reverse 36.37 drops to 3.94 with the scalar, substantially below Route 18.02. Using Route's operation choice and Reverse's continuation instead gives 26.86 balanced, while the reverse combination gives 24.02. This is a diagnostic involving an additional policy, an archive and nine candidate scores per input. It does not justify an inference-time correction. The earlier [915](915_results.md) prior result in the original setup cannot simply be extended to this source-choice problem.

