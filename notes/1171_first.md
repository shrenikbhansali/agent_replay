# 1171 · Complete purchases temper the household finding

[Design](1171_pre.md) · [Raw paired outcomes and group IDs](../results/program/1171/first.json) · [Qwen baseline and parser audit](../results/program/1183/qwen.json) · [Analysis](../src/report1171.py)

The 324 successful shopping demonstrations yielded 3,318 supervised decisions, including every literal search, listing choice, variant selection and checkout. Each ranker suggestion on the teacher path agreed with the next product click, by construction (1,296 of 1,296). Independent practice (I) omitted that suggestion and assisted practice (A) included it. Both learners still observed the listing text and remembered prior inspections. Each pair started from identical initial weights, received identical targets and was fitted once at seed 117101. Each learner then issued all shopping commands on the same 384 probe instructions under each deployment. Two independent simulator passes checked every purchase. All goals are training-source development examples.

| Model and practice | No ranker, exact orders / reward | With ranker, exact orders / reward |
|---|---:|---:|
| OLMo 3 7B I | 121 / .6341 | 145 / .6930 |
| OLMo 3 7B A | 105 / .5959 | 147 / .6937 |
| Qwen3-8B I | 152 / .6917 | 159 / .7111 |
| Qwen3-8B A | 140 / .6557 | 155 / .7010 |

| Independent minus assisted practice | Unaided, 95% interval | Helped, 95% interval | Interaction, 95% interval |
|---|---:|---:|---:|
| OLMo success (pp) | 4.17 [0.77, 7.83] | −0.52 [−2.63, 1.72] | 4.69 [1.09, 8.47] |
| OLMo reward | .0382 [.0154, .0622] | −.0007 [−.0151, .0140] | .0389 [.0138, .0644] |
| Qwen success (pp) | 3.13 [−0.92, 7.22] | 1.04 [−0.29, 2.47] | 2.08 [−1.99, 6.15] |
| Qwen reward | .0359 [.0077, .0650] | .0100 [.0027, .0191] | .0259 [−.0044, .0562] |

The interaction subtracts the helped contrast from the unaided one. Intervals use 10,000 paired bootstrap draws of 154 normalized query groups conditional on these fits. The effect is smaller than in household navigation. Only OLMo shows a clear withdrawal interaction on both outcomes here. Under Qwen, the advantage on mean reward also appears with help. Across these fits each assisted student did better with the ranker than without it. These comparisons alone cannot tell whether a collector changes the value of replay.

## Benchmarks for competent shopping

The fixed quick buyer LL made 152 exact orders, .6944 reward and used 1,569 commands. The teacher XL made 160, .7059 and used 3,866. Qwen I with help has the highest student mean reward and comes one purchase short of XL. These small differences do not establish superiority. Simpler unaided shopping can be competitive. A student should also be judged against the cost of bypassing it.

Untrained OLMo under strict parsing made 44 / 48 exact orders. Untrained Qwen repeated part of the prompt before a command, which made its first responses invalid. The run emitted all 11,520 commands and then failed an unused zero-counter check. Its [reconstructed strict result](../results/program/1183/strict_qwen_replay.json) is zero. The [prespecified sensitivity](1183_pre.md) accepts an extra leading word before a legal bracketed command uniformly. The corrected Qwen baseline makes 83 / 94 exact purchases (.5853 / .5980). Checking the saved generations under this rule left both trained Qwen trajectories unchanged. The strict result is a format failure and says little about product knowledge.

Jobs 7928009 and 7928010 verified the data. Reproduce with the 1171 report named first on bx004 bx005 bx006 bx007 bx039 and the 1183 report named qwen on bx006 bx007 bx048. [Study 1191](1191_pre.md) uses actual purchases from these four learners.
