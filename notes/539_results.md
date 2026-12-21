# When do two agents begin to disagree?

20 December 2026 · [Exploratory plan](539_pre.md) · [Analysis](../src/paths539.py) · [Per-game decomposition](../results/program/539/olmo7/bank1/PH_all/changes.csv) · [Groups](../results/program/539/olmo7/bank1/PH_all/summary.csv)

Compare two practice policies with the same assistance. Before the first divergence, every observed state agrees. The successes counted under gain and loss are eventual outcomes, so the decomposition does not identify the causal value of the first command in isolation.

| Assisted R vs assisted U | Games | Different paths | First different actions both legal | Gained | Lost | Solved by either |
|---|---:|---:|---:|---:|---:|---:|
| ALFWorld | 120 | 82 | 79 | 8 | 12 | 107 |
| BabyAI | 336 | 162 | 160 | 16 | 13 | 223 |
| WebShop | 384 | 70 | 67 | 16 | 6 | 135 |

- **ALFWorld.** With the procedure, 76 of 82 differences start with two navigation choices. All four net losses are in that group. Neither policy wins a unique game in the 12 episodes from rooms missing in the acquisition set. Without assistance the first different actions on 111 of the 115 changed paths are both legal, with two gains and 78 losses in that subset.
- **BabyAI.** The task text was missing from the acquisition bank for only 49 games. R with assistance gains five and loses one against U on this subset. It gains eleven and loses twelve on the other 287. New layouts and new wording test different capabilities.
- **WebShop.** All 22 changes in full success with assistance begin with two legal product choices. R gains 16 and loses five in 309 familiar query-group episodes, gaining none and losing one in the 75 other episodes. Without assistance, R produces an invalid first command on 383 of 384 requests, while U always issues a valid search. R never wins alone.

The raw union could be reached by trying one policy and, upon receiving a failure signal, restarting under the second. That requires another attempt on every failure and a usable verdict. It describes a different interaction budget. Also, when toggling execution on the *same* U model, a model-generated command changes before any divergent automated command in 11 household games, 14 grid games and one shopping game even with identical input IDs. Batched numerical differences are one possible reason. Re-evaluate small changes with controlled batching before attributing them entirely to the rule.
