# Repeating the real answer changes on the larger model

15 December at 23:28 UTC. CPU 7777807, 18 histories, 69,120 greedy sequences, no truncations. 9 H100, 9 H200, 7,278 GPU seconds. [Protocol](153_large_pre.md), [data and limitations](150_consolidate_pre.md), [split estimates](../results/cl/consolidate_olmo7/rates.csv), [effects](../results/cl/consolidate_olmo7/effect.csv). Same 256 questions as study 150, [KairosQA](https://proceedings.mlr.press/v306/fabre26a.html), OLMo 2 7B. D is score on the current ordinary answer, A the old archive and Replay the old successful correction. E asks about a novel 2025 report on the same questions. J requires the ordinary and four decision conditions. Both requires correct edits for both allocations of reported names, independent of those other tests. Percentage points.

| 7B | D | A | Replay | E | F | R | J | Both | E on unseen wording |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before |99.7|99.7|99.9|99.5|99.3|99.5|99.0|96.9|99.6|
| Literal |99.3|99.7|100|99.0|99.0|99.0|97.7|94.1|99.5|
| Remove matching reports |99.5|99.5|100|80.6|80.6|98.8|79.8|61.2|86.2|
| Order |99.6|99.7|100|99.7|99.7|99.6|99.1|96.2|99.7|
| Reassign |99.3|99.3|100|100|100|98.7|98.6|99.9|100|
| Reassign with fixed answers |98.3|99.0|98.8|2.3|2.3|97.1|2.3|0|2.9|

The new larger-model forecasts pass. After removal of the matching passages the estimated loss on E is 18.36 [11.33,25.00] relative to literal. On exactly the items where both D, A and Replay requirements are met in both treatments, the loss is 18.04 [11.16,24.30]. On held-out instruction phrasing it is 13.28 [8.98,19.14]. The smaller 1B model incurred a much larger 79.6 point loss. This task gives no evidence against retaining the earlier inputs. Reassignment improves future answers by only 1.0 and 0.9 points in E and J, while a wrong-label arm that contradicts the displayed updates loses nearly all of E at both sizes. Input removal changes the number of context tokens. The resolver that matches a name in the question gets 100% E. The main result is about the model's behavior after training and an avoidable loss under one design for replay.

