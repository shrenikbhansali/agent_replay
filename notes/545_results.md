# When an updated procedure sends an old decision back to the reader

20 December 2026 · [Plan](545_pre.md) · [Reconstruction](../src/returns545.py). CPU job 7847159 refit the out-of-fold procedure and memory on the first one, two, three and four blocks. At the final boundary, the predictions for every accumulated state reproduced both 534 and 543. An old decision can be observed at more than one boundary. The denominator below is all eligible state–boundary pairs, conditional on a successful earlier demonstration. “Previously correct” means the old external action matched the recorded action.

| Setting | Old decisions | Previously automated | Returned to reader | Previously correct among returns | Newly automated | Changed between rule and memory |
|---|---:|---:|---:|---:|---:|---:|
| [ALFWorld](../results/program/545/home/summary.csv), cumulative | 1,753 | 830 | 37 | 20 | 114 | 49 |
| [BabyAI](../results/program/545/grid/summary.csv), cumulative | 1,106 | 397 | 71 | 45 | 119 | 24 |
| [WebShop](../results/program/545/shop/summary.csv), cumulative | 1,138 | 975 | 7 | 5 | 11 | 1 |
| ALFWorld, last block only | 1,753 | 533 | 175 | 147 | 161 | 64 |
| BabyAI, last block only | 1,106 | 302 | 151 | 112 | 172 | 42 |
| WebShop, last block only | 1,138 | 957 | 19 | 18 | 23 | 48 |

Old decisions enter the model's responsibilities even when all demonstrations are retained. On BabyAI 71 of 397 previously assisted state–boundary pairs change this way. Replacing only the memory accounts for 58 returns and replacing only the procedure for 18. These counts need not add because either component can supply the same command. Limiting attention to the first quarter of episodes yields 34 returns across 567 grid observations with cumulative history, versus 71 under a sliding window. The corresponding figures are 15 and 79 of 903 in ALFWorld, and four and nine of 666 in WebShop.

**Implication for the next study.** With cumulative history, only 115/3,997 old decisions (2.9%) would become newly exposed. Of those, 70 had been reproduced correctly. Returns alone offer little broad evidence for a new allocation principle. Include ongoing demand, where the reader already acts, and new cases. Report restricted capacity as a separate operating condition. A full disappearance of external support is an extreme stress test. This audit cannot establish the cost of a change on live episodes, as correcting one action can change which later decisions ever arise.
