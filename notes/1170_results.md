# 1170 · Every action in the successful WebShop lessons was recovered

CPU job 7924617 reproduced all 324 purchases through the native offline client. The [receipt](../results/program/1170/7924617/checked.json) matches the 1156 state hashes, including public menus, page text, rewards and checkout. All orders scored one. The full sessions comprise 324 searches, 1,296 listing clicks, 972 returns to results, 402 option clicks and 324 checkouts. Every action was available in its observed state. See the [study design](1170_pre.md) and [replay program](../src/orders1170.py).

The [whole-agent training protocol](1171_pre.md) retains all 3,318 decisions in 415 optimizer steps. CPU jobs 7924823 and 7924824 checked both prompt variants. All demonstrations fit without clipping, and every response fit in at most 61 of the 96 allowed tokens including the stop marker. The largest obstacle to interpretation is how reliable a suggestion is along these paths. The public recommender reproduces *every one* of the 1,296 listing clicks. A model could copy this part of the demonstration. Neither query generation nor variants nor checkout receives direct advice.

| Tokenizer | Prompt tokens without advice | Prompt tokens with advice | Target tokens in each arm |
|---|---:|---:|---:|
| OLMo 3 7B | 2,271,503 | 2,286,566 | 29,350 |
| Qwen3-8B | 2,452,653 | 2,469,948 | 31,796 |

These counts establish the input and target controls. They do not measure a learned agent's success. The underlying sessions come from two training partitions, and the held-back product comparison in 1171 is a development experiment.
