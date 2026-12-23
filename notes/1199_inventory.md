# 1199 · Two approved alternatives from one frozen policy

[Protocol](1199_pre.md) · [History checks](../src/forks1199.py) · [Inventory](../results/program/1199/inventory.json) · [Collection contrasts](../results/program/1198/acquire.json)

We paired slots from successful trajectories under both deployments of each policy. We required the same task, full prior history, observation, menu and training position and checked both legal actions. We kept a pair only if the helped collector took the suggestion and its unaided counterpart chose another command. Both had a successful continuation.

| Collector | ALFWorld slots | Distinct decisions | Of the slots, first actions | WebShop slots | Distinct decisions |
|---|---:|---:|---:|---:|---:|
| OLMo A | 53 | 48 | 53 | 56 | 56 |
| OLMo I | 47 | 45 | 28 | 85 | 85 |
| Qwen A | 44 | 40 | 44 | 31 | 31 |
| Qwen I | 38 | 35 | 26 | 77 | 77 |
| Phi A | 44 | 40 | 44 | — | — |
| Phi I | 44 | 40 | 37 | — | — |

Every distinct decision here comes from a different session. The first action on WebShop is a search, where the assistant makes no recommendation. All its edits are later decisions. On ALFWorld every qualifying decision for each A collector is the first action. Its first-only intervention therefore duplicates the complete intervention, and there is no later subset to evaluate for those agents.

The unfiltered incoming comparisons show that assistance raises the OLMo A collector's success by 37.50 points [27.96, 47.11] on 120 household tasks and 10.94 [7.20, 14.78] on 384 shopping tasks. With OLMo I these changes are −5.00 [−11.67, 0.89] and +6.25 [3.05, 9.59] points. Common success restricts the training subset to 66 games and 93 orders in the primary A comparison. No causal inference about which action is optimal follows from observing only the doubly successful tasks.

The tokenizer check for the primary OLMo A → Qwen pair confirmed the label exchange changes the total number of output tokens by one in opposite directions in ALFWorld and five in opposite directions in WebShop. For the matched mask control we can match agreement, action type and legality exactly. Initial versus later position differs at 44 of 53 selected solo slots and 29 of 53 helped slots on ALFWorld. WebShop matches first versus later exactly and misses the quantile position for 43 of 56 solo slots and zero of the helped slots. The masking controls must be interpreted accordingly. Jobs 7930922, 7930924, 7930982 and 7931002.
