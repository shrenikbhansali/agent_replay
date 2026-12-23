# 1198 · A controlled change in who collected the successes

[Pre-specified comparison](1198_pre.md) · [All inventories](../results/program/1198/inventory.json) · [Source](../src/collect1198.py)

Each row is a **single set of weights** acting twice on exactly the same requests. A denotes assistance throughout the agent's earlier practice, I denotes independent practice. There are 120 games in ALFWorld and 384 orders in WebShop. We checked the full command and observation records in [1185](1185_collectors.md) and [1191](1191_bank.md). The collection starts are distinct from the 212 games or 384 requests where students are evaluated.

| Environment | Collector | Wins alone | Wins helped | Shared wins | Same trajectory | Shared slots with identical policy state | Different command | Helped action follows the suggestion, solo action differs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ALFWorld | OLMo A | 68 | 113 | 66 | 3 | 78 | 53 | 53 |
| ALFWorld | OLMo I | 106 | 100 | 92 | 22 | 274 | 47 | 47 |
| ALFWorld | Qwen A | 77 | 118 | 76 | 3 | 69 | 44 | 44 |
| ALFWorld | Qwen I | 118 | 109 | 107 | 16 | 209 | 43 | 38 |
| ALFWorld | Phi A | 82 | 118 | 82 | 2 | 61 | 44 | 44 |
| ALFWorld | Phi I | 117 | 117 | 116 | 22 | 267 | 55 | 44 |
| WebShop | OLMo A | 105 | 147 | 93 | 0 | 271 | 56 | 56 |
| WebShop | OLMo I | 121 | 145 | 111 | 8 | 472 | 85 | 85 |
| WebShop | Qwen A | 140 | 155 | 115 | 1 | 264 | 31 | 31 |
| WebShop | Qwen I | 152 | 159 | 136 | 42 | 806 | 77 | 77 |

The last three columns count paired training presentations at the same lesson index, using the quantile schedules. They require identical public policy inputs before any suggestion. A common session can contribute multiple slots. The last two columns are nested inside the third from last. They show opportunities to intervene. A future intervention must also check the complete history and both command legalities at each selected index.

The primary OLMo A collector has a large immediate advantage with help in both environments. Conditional on achieving full success both ways, the ALFWorld solo log matches 30 of 528 possible recommendations when reconstructed and the helped log 209 of 525. The WebShop histories have 89 matches in 370 offers versus 331 in 331. The number of actual opportunities changes with the history. Availability, speed, agreement and success conditional on matched tasks should be distinguished.

Interpreting differences in future student performance requires both the total comparison on all wins and the common task comparison. On ALFWorld the independent OLMo and Qwen collectors actually lose games with assistance. Test those cases even if the apparent advantage of the assisted-practice agents proves compelling. Job 7930507 made this inventory before any of the corresponding students were fitted.
