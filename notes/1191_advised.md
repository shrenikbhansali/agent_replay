# 1191 · How a successor reads successful shopping histories

[Registered development comparison](1191_pre.md) · [History bank and verification](1191_bank.md) · [Paired analysis](../results/program/1191/advised.json) · [Code](../src/report1191.py)

Fix the 138 orders both OLMo collectors placed successfully with an assistant. Here we use the orders from the buyer that also had the assistant during its own practice. In its 1,380 sampled actions there are 495 listing recommendations and it takes the recommended action every time. The **same orders, same training positions and same targets** reach both new students. The only intervention during imitation is whether the student sees the suggestion where one was available. A different 384 requests test each student twice, once alone and once with the assistant available.

| Student | Replay suggestion | Exact alone | Exact helped | Reward alone | Reward helped | Commands alone | Commands helped |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | Hidden | 147 | 165 | .6491 | .6639 | 10.51 | 10.35 |
| Qwen3-8B | Visible | 78 | 159 | .3731 | .6289 | 12.54 | 10.52 |
| OLMo 3 7B | Hidden | 105 | 138 | .5116 | .5879 | 10.91 | 10.95 |
| OLMo 3 7B | Visible | 85 | 148 | .4711 | .6199 | 11.56 | 10.68 |

The advantage of hiding the advice during replay, expressed as percentage points of exact purchases, is +17.97 [13.45, 22.70] unaided for Qwen and +1.56 [−0.51, 3.62] helped. Their difference is +16.41 [11.73, 21.20]. The parallel reward interaction is +.241 [.195, .288]. Much of the failure is at the checkout stage or earlier. Only 53.65% of the unaided visible-replay shopper's sessions reach checkout, versus 92.71% for its hidden-replay counterpart.

The equivalent OLMo comparisons are +5.21 [0.77, 9.79] alone and −2.60 [−5.25, −0.25] helped, yielding +7.81 [3.24, 12.60] with a +.072 [.027, .120] reward interaction. Retaining advice buys some aided success here. The first-seed trained agents all trail the longer fixed buyer (183 exact, .7213) on both metrics, as well as the shorter one (170, .7188).

These are **one fit per cell**, with percentile intervals over 151 query groups and the same collector held fixed. Verification includes the independent environment replay of every command. The results test whether the display matters conditional on one real assisted history bank. Assessing the collector's role additionally requires the matched orders from the other collector. Testing specific decisions requires the [exchange study](1196_pre.md). All sessions use training-source goals. Analysis job 7929809 combined bx065 through bx068.
