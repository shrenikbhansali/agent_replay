# A changing agent on the same unseen requests

20 December 2026 • [Forecast](568_pre.md) · [Protocol](560_pre.md) · [Off-path analysis](../src/compare572.py) · [First encounters](570_results.md) · [Demonstration spend controls](567_results.md)

An independent learner receives demonstrations at initialization. From then on, only wins it obtains itself are eligible for practice, executable rules and active memory. At each of six releases freeze the whole learner and re-evaluate the same 120 household requests, 168 BabyAI games and 240 shopping requests. No results of these deployments enter learning. The mean gives equal weight to each environment and release. Pair by request and collapse repetitions before drawing cluster weights. These training-source panels are held aside from fitting within the protocol, and have been used across development studies. A strong transfer claim needs a fresh population.

## OLMo 2 1B

[Independent means](../results/program/572/olmo1/bank1/I/own/UG/summary.csv) · [Effects](../results/program/572/olmo1/bank1/I/own/UG/effects.csv) · [Changing the source](../results/program/572/olmo1/bank1/I/source/UG/effects.csv). Analysis 7849001 and 7849002. One draw in interleaved order.

| Source of later experience | Selection | Mean success | Final success | Mean calls | Mean commands |
|---|---|---:|---:|---:|---:|
| Frozen start | None | 48.43% | 48.43% | 8.80 | 13.31 |
| Own wins | Uniform U | 46.66% | 45.14% | 7.94 | 14.26 |
| Own wins | Selective G | 45.46% | 45.24% | 7.55 | 14.50 |
| Authored demonstration wins | Uniform U | 52.55% | 56.71% | 6.26 | 12.07 |
| Authored demonstration wins | Selective G | 52.19% | 56.35% | 7.06 | 12.35 |
| Authored controller itself | None | 66.33% | 66.33% | 0 | 7.58 |

G minus U in the independent condition averaged −1.20 points [−3.17, 0.97]. Against the frozen agent U averaged −1.77 [−5.27, 1.71] and G −2.97 [−5.97, 0.06]. Actual calls decreased while command counts increased. Under the same named selection rules but a **different history source**, the own-win systems lag the demonstration systems by 5.89 [2.92, 9.09] and 6.72 [3.74, 9.96] points for U and G respectively. Intervals are conditional on training. That comparison changes who acts, which cases succeed, how many examples can be practiced and what is stored. It cannot isolate a single bad training command. The [deletion experiment](601_results.md) shows one way an error can survive into an approved trajectory. Testing a corrected learner is a separate intervention.

## OLMo 2 7B

[Independent means](../results/program/572/olmo7/bank1/I/own/UG/summary.csv) · [Effects](../results/program/572/olmo7/bank1/I/own/UG/effects.csv) · [Changing the source](../results/program/572/olmo7/bank1/I/source/UG/effects.csv). Jobs 7849130 and 7849131. These use the same request panel and source distinction.

| Source of later experience | Selection | Mean success | Final success | Mean calls | Mean commands |
|---|---|---:|---:|---:|---:|
| Frozen start | None | 57.88% | 57.88% | 5.77 | 9.82 |
| Own wins | Uniform U | 56.03% | 53.33% | 6.43 | 10.45 |
| Own wins | Selective G | 57.78% | 57.68% | 5.82 | 9.71 |
| Authored demonstration wins | Uniform U | 60.88% | 63.49% | 5.07 | 9.21 |
| Authored demonstration wins | Selective G | 61.67% | 63.33% | 5.00 | 9.04 |
| Authored controller itself | None | 66.33% | 66.33% | 0 | 7.58 |

G minus U under independent histories averaged +1.75 [−0.13, 3.78] and finished +4.35 [1.43, 7.81]. The endpoint alone is misleading. G minus the frozen agent averages −0.09 [−2.22, 2.07] and finishes −0.20 [−3.25, 2.79]. U finishes −4.54 [−8.91, −0.42] behind freezing. Relative to their supervised counterparts the independent paths average −4.85 [−7.79, −2.06] for U and −3.89 [−5.88, −1.85] for G. Almost all the average G versus U advantage occurs in ALFWorld (76.39% versus 71.39%). The BabyAI values are 62.80% versus 62.40% and the WebShop values are 34.17% versus 34.31%.

The consistent result across scales is that the identity of the actor generating the learning history matters, even on the same panel. It matters more here than changing the selector. The direction of the selector effect depends on model size. The [additional practice comparison](567_results.md) makes the case for a stronger baseline using demonstrations. The next positive result has to beat the frozen agent when it learns from its own first tries.
