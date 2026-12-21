# What our readers can collect before learning

20 December 2026. [Design](507_pre.md) · [actor](../src/grid507.py) · [independent replay](../src/verify507.py) · [reports](../results/program/507/). BabyAI through the AgentBoard action compiler on 28 development levels, 16 new seeds each. Limit 12 decisions, including failed moves. Never compare these numbers to an official score. Each actor chose from the same menu at a given state, without the level name. All commands were replayed from reset. The maximum menu length was 23. No action was dropped.

| Actor | Direct wins | Repeat filter wins | Rescues / losses | Repeated commands direct → filtered | Native steps direct → filtered | Success steps for practice | Distinct successful missions |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Hash choice](../results/program/507/hash/levels.csv) | 176 | — | — | 313 | 8,330 | — | 72 |
| [OLMo 1B](../results/program/507/olmo1/levels.csv) | 150 | 146 | 9 / 13 | 585 → 334 | 6,916 → 7,362 | 661 | 65 |
| [OLMo 7B](../results/program/507/olmo7/levels.csv) | 223 | 242 | 22 / 3 | 956 → 196 | 5,580 → 6,932 | 743 | 83 |
| [OLMo 13B](../results/program/507/olmo13/levels.csv) | 215 | 217 | 2 / 0 | 331 → 268 | 6,445 → 6,568 | 853 | 76 |
| [Zephyr 7B](../results/program/507/zd/levels.csv) | 179 | 201 | 23 / 1 | 1,402 → 641 | 4,841 → 6,283 | 655 | 79 |

Filtered actions exclude a repeated nonmovement command at an identical observation when alternatives exist. Every pair made identical first choices. Among all runs there was one native truncation in Zephyr direct. The filter increases native action usage for all four readers. It can save high-level calls even as it expands real work. A high-level step budget alone understates costs. The archive includes complete steps of successful games even when a command did nothing.

The hash baseline wins 39.3% and is perfect on one level. A forced menu and an existing navigation primitive solve part of this task. Improving a weak language model alone can have limited value. [Study 510](510_pre.md) tests each trained or frozen reader with and without memory and an induced rule on the same fresh layouts. A static binder and a decision-level lookup remain essential controls. In particular, only 120 distinct mission strings occur in 448 layouts. Treat a new room with a repeated instruction separately from a genuinely new instruction.

Collection / replay jobs in table order were 7845353 / 7845363, 7845367 / 7845421, 7845357 / 7845400, 7845368 / 7845423 and 7845366 / 7845422. Earlier [reservations](502_results.md) protect AgentCL and AgentBoard cases.
