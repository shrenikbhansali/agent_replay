# Released training opportunities in the six blocks

20 December 2026 · [Policy](555_pre.md) · [Input construction](../src/flow555.py) · [I](../results/program/555/olmo7/bank1/I/lock.json) · [B](../results/program/555/olmo7/bank1/B/lock.json) · [R](../results/program/555/olmo7/bank1/R/lock.json). The inputs are materialized for the sequential training simulation. They do not include observations or labels from any longitudinal probes.

Each schedule uses 2,400 training requests and 1,473 teacher successes. Across the 9,727 actions in those successes the same 36 inadmissible household commands were removed from the training targets. Earlier contexts are intact. Block counts below include the remaining 9,691 fresh actions. The old reservoir has 256 additional eligible commands per domain at **each** stage, including stage one. Source overlap counts commands as distinct even when text happens to agree.

| Schedule | ALFWorld | BabyAI | WebShop |
|---|---|---|---|
| I, interleaved | 1121 1150 957 963 1128 970 | 252 197 231 299 199 227 | 302 406 324 300 352 313 |
| B, blocked | 1323 1196 636 1259 1102 773 | 164 244 240 297 252 208 | 290 379 321 348 326 333 |
| R, reverse blocks | 773 1102 1259 636 1196 1323 | 208 252 297 240 244 164 | 333 326 348 321 379 290 |

All three orders have at least 192, 112 and 80 fresh decisions, respectively, in every block, sufficient even for N. Under the 25% uniform replay schedule, that means 288 distinct new commands and 96 distinct old commands each stage. The number of games represented by the 256 prior commands ranges from 102 to 198 for households, 129 to 195 for grid and 137 to 222 for shopping, depending on stage and order. Activating recency memory takes the last 96 successful games per domain. Memory and rehearsal can overlap. A stored game is masked for queries about any of its own reservoir commands.

The [supervised update](556_pre.md) is conditional on these data. The [independent-history](560_pre.md) learner has to earn a new supply of commands and cannot use these releases.
