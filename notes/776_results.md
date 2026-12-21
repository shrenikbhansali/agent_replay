# What changed in the BabyAI menu before model evaluation?

20 December 2026 · [Study design](776_pre.md) · [Generation and split audit](../src/games776.py) · [Ranking and practice](../src/menu777.py) · [7B initialization checks](../results/program/777/olmo7.json) · [1B checks](../results/program/777/olmo1.json)

## What is fresh?

The development panel has 896 new level-and-seed pairs. The teaching set has a different 448 pairs. Each assessment reset was independently reconstructed before playing. Every official seed was excluded by the existing guard. The simulator, environment version, high-level commands and action-list costs follow the [published-structure adaptation](577_results.md).

| Level group | Episodes | Distinct mission texts | Text in successful teaching | Mission and first view in successful teaching | Distinct mission and first view |
|---|---:|---:|---:|---:|---:|
| Earlier | 224 | 50 | 215 | 38 | 192 |
| Harder, incoming | 224 | 78 | 133 | 7 | 222 |
| Untrained | 448 | 110 | 328 | 20 | 407 |

Generalizing to a different world seed and generalizing to a new instruction are separate. There are only nine earlier episodes with an unseen mission. The larger instruction-transfer subgroups are the 91 incoming and 120 untrained episodes. Even the latter can share goal fragments, object types and useful actions with teaching. A matching visible start does not establish identity of the hidden map.

## What the program learns

The 448 replays match the original demonstration actions, rewards and game endings. They cost 8,726 external decisions, including 4,363 checks of available commands, and 11,717 primitive moves. The earlier stream has 195 wins with 629 legal commands. The harder stream has 145 wins with 1,129. We sampled 512 unique command positions from each. Earlier positions are shown twice during initial practice and twice again during replay. All learning uses training seeds and accepted demonstrations.

The ordering program is compiled from 96 earlier trajectories and then recompiled from the updated 96-trajectory reservoir. The number of clauses grows from five to eight, while the number of stored command records grows from 292 to 540. The decision list fires first. When it abstains, a case-based vote can promote a command if it has support in at least three of five retrieved episodes and at least 80% of the available vote mass. Otherwise the order stays neutral. Each order is cross-fitted for supervised practice by excluding the fold of its own trajectory.

| Positions used in training | Correct first under neutral order | Correct first under current ranking | First action changed | Learned rules available | Vote available |
|---|---:|---:|---:|---:|---:|
| Earlier 512 at introduction | 107 | 280 | 222 | 121 | 227 |
| Same 512 after harder skills arrive | 107 | 255 | 162 | 36 | 187 |
| Incoming 512 | 114 | 308 | 239 | 130 | 267 |

**The new ranking put the demonstrated action first less often on earlier decisions.** Among the same 512 earlier records, refreshing rather than preserving the previous ranking moves the first action 123 times. The earlier action appears first 25 fewer times in aggregate. The policy's task is to decide when to follow or override a command. Always taking the first command provides a direct baseline.

For both tokenizers the introductory update contains 221,404 input and 5,594 output tokens in 64 steps. The second update has 440,540 input and 11,532 output tokens in 128 steps. Across all four second-stage variants, the prompt token multisets match per example, and total padded positions match at 544,774. The first-stage padded count is 276,664. Changes in the order of presentation do not provide more tokens. Training and testing exposures are accounted for separately.

[Enrollment receipt](../results/program/776/certified.json) · [Duplicate check](../logs/ed-enroll776-7855270.log) · [7B audit](../logs/ed-zones7777-7855301.log) · [1B audit](../logs/ed-zones7771-7855303.log).

The first control process 7855335 completed a batch but stopped before writing the first trajectory because the serialization module was missing from the imports. Its output file was empty. We retained the [initial source](archive/play779_initial.py.txt) and reran with the import restored. The dependent check 7855336 was cancelled automatically. No model-generated outcome was used for this repair.
