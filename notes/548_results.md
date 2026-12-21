# What the external teachers can do

20 December 2026 · [Plan](548_pre.md) · [Population](547_results.md) · [Collection and independent rerun](../src/collect548.py). The interleaved stream comprises only permitted training and development games. These are descriptive statistics on the teaching population. The 528 longitudinal probe cases have supplied no outcomes.

| Environment and policy | Attempts | Full wins | Mean reward | Commands | Steps inside wins | Wins per chronological block | ICE job |
|---|---:|---:|---:|---:|---:|---|---|
| [ALFWorld T](../results/program/548/I/home/T/verified.json) | 576 | 572 | .9931 | 6,525 | 6,325 | 96 96 96 95 95 94 | 7847235 |
| [BabyAI T](../results/program/548/I/grid/T/verified.json) | 672 | 420 | .5877 | 4,236 | 1,405 | 78 71 70 73 63 65 | 7847234 |
| [WebShop T](../results/program/548/I/shop/T/verified.json) | 1,152 | 481 | .7055 | 4,617 | 1,997 | 73 96 79 72 87 74 | 7847236 |
| [WebShop X](../results/program/548/I/shop/X/verified.json) | 1,152 | 524 | .7218 | 11,499 | 5,326 | 80 102 90 82 93 77 | 7847237 |

The shopping preview strategy X solves 54 games that T misses and loses 11 that T solves. It also uses 2.49 times as many commands. Charge those extra calls. X is a separate comparator, excluded from the common T archive. BabyAI reward also rewards speed. The grid commands are at the interface level. Keep native movement counts as a separate quantity.

The T stream supplies 1,473 accepted games and 9,727 states inside them. A success filter is imperfect supervision. In 32 successful household episodes, 36 moves were outside the visible admissible list and received a null transition message. Earlier exact behavioral reproduction diagnostics preserve them. An agent trained on successful traces should disclose any step filtering and its replay denominator. The entire household sample contains just 348 distinct text goals. Strong household performance here is compatible with heavy use of a fixed search policy.

With four remaining failures on household tasks, this stream provides almost no headroom against that controller in raw reward. Compare the learner with this accessible baseline, examine interaction and deployment costs, and test changes to tasks or environments that have not been used to write the procedures. Keep expert-assisted and independent histories separate.
