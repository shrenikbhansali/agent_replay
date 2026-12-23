# Effect of a previous wording choice on a new stream of approvals

[Training contrast](1138_pilot.md) · [protocol](1141_pre.md) · [worker](../src/send1141.py) · [reconstruction](../src/plan1142.py) · [locked future histories, 7898012](../results/program/1141/locked.json). Development. All ten intermediate models reproduced the earlier training sequence, initial and final trainable bytes on their designated devices. The 40,960 new calls were greedily decoded on 256 separate map edits. An approval needs the exact typed call and its correct image. No incorrect output is eligible for credit in the next generation.

E and O are the two ways of selecting eight of 16 presentations for each of the earlier 64 demonstration questions. Every demonstration was an actual success of the 32B collector. Here we hold the new attempt stream fixed. E-type attempts mention the same axis first in the two declarations. O-type attempts mention different axes first. The choice of attempt for each new region uses a hash specified before generating any of these responses. This gives 122 E and 134 O prompts, identical across intermediate learners.

| Intermediate learner | E approvals | O approvals | Both pass | Differ | Neither | E advantage on E | O advantage on O | Mean advantage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 213 | 252 | 211 | 43 | 2 | 0.00 | 29.10 | 14.55 |
| Granite 8B | 244 | 250 | 241 | 12 | 3 | 1.64 | 5.97 | 3.80 |
| OLMo 2 7B | 187 | 193 | 138 | 104 | 14 | 33.61 | 35.07 | 34.34 |
| Phi-4 | 192 | 246 | 182 | 74 | 0 | 2.46 | 42.54 | 22.50 |
| OLMo 2 13B | 181 | 210 | 144 | 103 | 9 | 29.51 | 48.51 | 39.01 |

**On the new stream the same interaction is 22.84 points.** The E models solve 98.03% of E attempts and 62.54% of O attempts. The O models solve 84.59% of E and 94.78% of O. The advantages are 13.44 and 32.24 points respectively. The intermediate model changes which attempts succeed on 336 of 1,280 source and request pairs. In 916 both succeed and in 28 both fail. The E histories contain 1,017 successes across models, the O histories 1,151. One response in each Granite history is reserialized. No name of the source, treatment, or success rate enters the new model's prompt.

Trying all 4,096 inputs per source and history gives 97.26 and 64.05% success for E, 84.58 and 95.37% for O. The interaction is 22.00 points. There are 5,019 discordant successes among 20,480 comparisons. The effect is close on these two different samples of prompts. The status of the geographical questions as existing development data still applies.

## What the next learner receives

[1142](1142_pre.md) uses one attempt and every success, no replacement or retries. At least one teacher would have an empty four-edit batch, so the specified merge gives 32 updates with eight physical rows in each for everyone. [1143](1143_pre.md) keeps all successes after trying all pairings, or normalizes each commonly solved question to unit weight. Those histories use 64 updates. The latter has 1,020, 1,017, 981, 1,015 and 992 shared semantic questions per source in the order above. Within each protocol the physical data and schedule are identical across treatments at a fixed recipient. The single-attempt comparison tests the effect of approval on the whole future history. The normalized comparison restricts to matched coverage and answer weights. The intermediate results above establish that the treatment changes the next log. Whether a new learner inherits the behavior requires the separate training test.

