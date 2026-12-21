# Which decisions went into the adapter?

20 December 2026 · [Plan](535_pre.md) · [Training](../src/practice535.py) · [Run commands](../logs/cl_pr535a_commands.txt) · [7B sampling record](../results/program/535/olmo7_1.json)

All eight initial fits finished. Generate one action with a rank-eight adapter shared across all three environments. Eligible examples come from [earlier successful demonstrations](531_results.md). For each training goal, a [rule learner](534_results.md) trained without its goal fold can propose an action or abstain. Coverage means it made a proposal, even for a wrong proposal. Selection never consults the indicator of a correct proposal. A demonstration command in a selected record remains the target. At evaluation the learned procedure uses the full earlier bank.

| Domain | Eligible | Uniform U, covered / selected | Abstentions R, covered / selected | Prefer covered C, covered / selected | U and R intersection |
|---|---:|---:|---:|---:|---:|
| ALFWorld | 1,172 | 282 / 576 | 0 / 576 | 576 / 576 | 294 |
| BabyAI | 768 | 23 / 336 | 0 / 336 | 52 / 336 | 313 |
| WebShop | 663 | 102 / 144 | 0 / 144 | 144 / 144 | 42 |

R intensifies practice of product selection. The shopping portion of R has 131,985 input tokens per pass against 84,013 in U, a 57% increase. The imbalance runs in the other direction in ALFWorld with 404,830 against 438,636. An agent that chooses useful decisions may spend tokens differently, but these results cannot identify gains at equal token budgets.

| 7B training over two passes | Updates | Commands | Inputs | Targets | Padded tokens | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
| U | 132 | 2,112 | 1,196,714 | 15,084 | 1,428,657 | 206.2 |
| R | 132 | 2,112 | 1,222,854 | 14,164 | 1,464,407 | 215.2 |
| C | 132 | 2,112 | 1,211,708 | 15,824 | 1,447,291 | 207.4 |
| A uses every action | 326 | 5,206 | 2,853,858 | 39,206 | 3,436,395 | 495.3 |

The [OLMo 1B](../results/program/535/olmo1_1.json) and [Zephyr](../results/program/535/zd_1.json) records preserve the same sampled identifiers. Independent grading reconstructs the sampled dataset and update ledger, checks the source code digests, and checks saved adapter bytes before scoring. Training seconds omit environment setup and evaluation. These are individual jobs with hardware variability.

This screen measures practice given a fixed history. It has a single update boundary, no agent-driven choice of what to collect, and no evidence by itself of adaptation in a continual stream. [Three-domain outcomes](538_results.md) · [Small rehearsal mixtures](540_pre.md).
