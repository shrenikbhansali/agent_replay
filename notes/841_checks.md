# Display order with every example and token in its original slot

21 December 2026 · [Plan](841_pre.md) · [Schedules](../src/place841.py) · [Preflight 7858389](../logs/ed-place841-7858389.log) · [7B receipt](../results/program/841/olmo7.json) · [1B receipt](../results/program/841/olmo1.json)

In every update each request is trained twice. It has the same two demonstrations on exactly one presentation. In both presentations it sees *all* currently available names, once ascending, once descending. We switch the order that occurs with the examples. Every incoming slot stays fixed. The aggregate change exchanges several earlier skills' assignments. In the alphabetic comparison every training presentation keeps its own tokens, input length, target, position in the step and demonstration IDs. This changes list order alone.

| Per fit, 7B and 1B | Presence of list (833) | Order within list (841) |
|---|---:|---:|
| Optimizer updates | 264 | 264 |
| Presentations | 4,224 | 4,224 |
| Input tokens | 1,148,052 | 1,752,084 |
| Target tokens | 66,834 | 66,834 |
| Padded training positions | 1,505,623–1,509,706 | 1,923,986 |
| Distinct prompts across all four checkpoints, counting repeats across checkpoints | 11,664 | 11,664 |

The preflight checks the multiset separately for every serialized presentation and verifies per-step identity of the request IDs and positions of demonstrations across every fit. The code compares the optimizer-slot hashes with 833 and checks the same equality on the four views of all assessment inputs. Maximum generation input length here is 649 tokens. The controls establish which comparisons are valid. They do not estimate the sign of the effect.
