# Replay changes what gets practiced, at substantial cost

20 December 2026 · [Selection rule](556_pre.md) · [Independent reconstruction](557_pre.md) · [Budget audit](../src/expense569.py) · [Raw totals](../results/program/569/olmo7/bank1/I/UGEN/summary.csv) · [Shared selections](../results/program/569/olmo7/bank1/I/UGEN/overlap.csv).

## Six supervised releases

OLMo 2 7B Instruct, interleaved schedule I, draw 1. The four jobs used H200s, the same initialized weights, the same teacher trajectories, and the same probabilities and predictions for all commands at the first release. CPU validators independently reconstructed the selection, the batch permutations, each step's update costs and executable lists. U additionally regenerated each successive release and checked memory features against physically removed episodes. This verifies accounting and replay order. It does not redo floating point optimization on CPU.

Each row uses 2,304 slots over six updates of the procedure, two passes per selected command and 288 optimizer steps. The first three include 576 previously released slots. All selections are distinct within a release. Replaying a previously selected command in another stage contributes another opportunity. Supported means the incoming procedure would already emit the target action. Match means every content token is predicted on the recorded prefix by the incoming adapter. Both are conditional on that learner's state.

| Practice rule | Unique commands across releases | Supported | Match | Input tokens | Target tokens | Update seconds | Scoring seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform U | 2,154 | 1,115 | 1,708 | 2,597,448 | 33,124 | 445 | 1,012 |
| Joint G | 2,143 | 762 | 1,380 | 2,630,566 | 32,414 | 446 | 994 |
| Model error E | 2,145 | 880 | 1,321 | 2,611,088 | 32,340 | 446 | 1,006 |
| Fresh only N | 2,304 | 1,123 | 1,673 | 2,597,094 | 33,536 | 445 | 1,009 |

Counting shared keys in the same release and pool, G and U share 1,852 of 2,304 selections (80.4%). G and E share 2,083 (90.4%). The extra information from the external policy changes 221 selections relative to E, including effects mediated by divergence of the models after release one. This is a small intervention on the stream even though it changes how many already-supported commands are chosen. Carry E as an explicit comparator.

Each arm scored 17,506,004 padded positions, with 3.10–3.14M padded update positions. Model scoring dominates update time. U and N can omit the diagnostic pre-training sweep, which would save approximately 500 seconds if both passes cost the same. Measured times above include both. [Controls V and J](567_pre.md) spend the savings on ordinary updates. Timing excludes the initial demonstration cost and the subsequent evaluation.

Nothing in these measurements establishes a reward advantage or a transfer claim. [Deployment test](558_pre.md) · [Online version](560_pre.md).
