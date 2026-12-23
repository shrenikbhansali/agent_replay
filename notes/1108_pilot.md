# Predicting an exchange with practice questions alone

[Specification](1108_pre.md) · [implementation](../src/forecast1108.py) · [lock 7892541](../results/program/1108/all.json) · [evaluation](../src/report1107.py) · [single-exchange results](1107_pilot.md). Development. Conditional score X is the improvement over an unaltered continuation in the mean log conditional probability of a correct call versus copying. Both choices are available from the approved answers on the corresponding matching clients. Use sixteen prompts, eight other edits with both changes of direction. X measures the improvement at the changed step. **X3** measures it after three more common steps or at the end if earlier. It was designated in advance. Computing these forecasts requires branching each learner and additional forward and backward passes. All seven uninterrupted forecast paths recovered the original final trainable bytes of the control.

## Twenty-four alternative interventions on seven learners

[Report 7898266](../results/program/1107/sample.json). We compare rankings over all pairs of the 24 choices (276 comparisons per learner) on the fraction of regions with all eight outputs correct, giving half for ties. Both identity and position vary among these choices. The ranking score is the proportion of concordant pairs. The selection score is all-eight success on the chosen exchange. All numbers below are percentages. Average equally over learners.

| Predictor | Concordance | Selection |
|---|---:|---:|
| Earlier position | 52.95 | 49.50 |
| Learning rate or discounted future rates | 52.95 | 49.50 |
| Extra loss | 54.81 | 48.93 |
| Extra loss times learning rate | 58.26 | 44.43 |
| X | 72.02 | 64.50 |
| X3 | 72.85 | 62.93 |
| Correct log probability per token, after three | 74.15 | 62.86 |
| Unnormalized margin after three | 74.92 | 57.07 |
| Uniform choice | 50.00 | 47.26 |
| Evaluation oracle | 92.00 | 71.00 |

X3 reaches 79.71, 75.18, 50.00, 75.18, 74.46, 79.17 and 76.27% concordance on OLMo 3 7B, Granite, OLMo 2 7B and 13B, Phi-4, Mistral Small and OLMo 3.1 32B respectively. On OLMo 2 7B all 24 choices result in zero all-eight accuracy. Including that student, X3 yields **15.67 points** more accuracy than uniform choice. The immediate and other prespecified alternatives can rank or select better. In particular, the immediate change selects a better intervention than X3 on OLMo 2 13B (49 versus 37). For reduction in copying, the corresponding X3 concordance is 86.39% and the selected reduction 49.55 points on average, near the maximum 49.93.

The pairs share learners, questions, probes and histories. They are neither independent tests nor estimates of performance under new schedules. The main ranking criterion is the within-step comparison of the full Granite census. Establishing which request matters at fixed position requires that test. The [same-step decision](1135_pre.md) is a further comparison with absolute effects and direct decisions.

## Granite primary comparison at fixed placement

[Full census 7899225](../results/program/1107/granite.json) · [trials](1107_pilot.md) · [same-step choices](1135_pilot.md). There are 311 pairs among the 228 other interventions that share an update. All 311 compare two choices of *which* request will demonstrate both directions of conversion under exactly the same learning-rate schedule. Nine pairs tie on all-eight success, leaving a ceiling of 98.55% concordance. For ties on either side count half.

The primary X3 forecast gets 222 pairs right, 80 wrong and nine tied, **72.83% concordance** (73.51% excluding outcome ties). The extra loss score gets 197 right, 105 wrong and nine tied, 64.79% concordance. The 8.04-point difference and absolute level both pass the stated criteria. Every timing-only predictor ties at 50%. This is the specific prospective result. Among secondary scores the first differing token after three steps gives 75.72%. The immediate X score gives 71.54% and the later raw margin gives 74.12%. For copying reduction, X3 yields 69.13% compared to 56.91% for loss. Here the immediate raw margin is better at 79.42%.

Across all 25,878 pairs including different positions, the primary score reaches 82.79% with 223 ties and loss gets 64.24%. A single selection by X3 gives 67.00% all-eight accuracy against 42.45% under uniform choice and 81.50% at the best eligible example. The product of loss change with the learning rate actually picks this best intervention, although its concordance across all pairs is only 70.6%. No single forecast dominates these tests. The within-step concordance compares two possible outcomes, while the same-step policy averages the score of the chosen option across 62 distinct steps. The many comparisons overlap. There is no sampling inference treating the pairs as independent.
