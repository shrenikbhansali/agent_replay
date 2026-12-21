# Learning from a rejected workflow

[Plan](336_bit_pre.md) · [Graph law](335_structured_pre.md) · [Training](../src/structmodel.py) · [Replay](../src/structcheck.py) · [Analysis](../src/structstats.py) · [Result directory](../results/skills/graphs/)

One decision per request. An agent proposes a workflow with named tools and typed directed links. The verifier checks the entire reference graph. A success validates all the named parts. A failure tells us only that this complete workflow was wrong. Each block updates the two output token rows of OLMo, a fixed language of program clauses including a bonus for plans that form a path, and a kernel memory of signed priorities. The three components jointly change the next block's proposals.

These are development results on controlled TaskBench menus with the required number of tools supplied and four distractors. The test sets of tool combinations are disjoint from stream combinations. No tools are executed. Each learner has four blocks of 1,351 total training queries for multimedia or 1,970 for Hugging Face. Terminal scoring on 433 or 711 separate requests uses exactly one chosen graph per request. Numbers in parentheses are percentages. Intervals are paired task means from 10,000 tool-set bootstrap samples, conditional on the two training histories. They describe exploration with repeated use of development data.

| Model and domain | Approvals found with positives alone | With failures | Exact success, positives alone (%) | With failures (%) | Difference in percentage points [95%] |
|---|---:|---:|---:|---:|---:|
| [1B multimedia](../results/skills/graphs/fit336_1_m_all_summary.csv) | 615 | 630 | 57.04 | 59.12 | 2.08 [−0.94, 5.30] |
| [1B Hugging Face](../results/skills/graphs/fit336_1_h_all_summary.csv) | 453 | 552 | 31.36 | 40.65 | 9.28 [6.53, 12.07] |
| [7B multimedia](../results/skills/graphs/fit336_7_m_all_summary.csv) | 699 | 714 | 62.12 | 66.74 | 4.62 [1.61, 7.76] |
| [7B Hugging Face](../results/skills/graphs/fit336_7_h_all_summary.csv) | 601 | 667 | 38.40 | 45.57 | 7.17 [4.34, 10.07] |

## Do we need all three components?

| Model and domain | Readout only | Program only | Without readout update | Without keyed values | Full | Deep 334, seed 307 |
|---|---:|---:|---:|---:|---:|---:|
| 1B multimedia | 41.57 | 58.89 | 57.51 | 58.89 | 59.12 | 59.58 |
| 1B Hugging Face | 30.24 | 36.85 | 38.40 | 40.23 | 40.65 | 36.85 |
| 7B multimedia | 54.73 | 61.43 | 61.43 | 68.13 | 66.74 | 62.12 |
| 7B Hugging Face | 35.02 | 41.35 | 42.33 | 45.15 | 45.57 | 39.66 |

All ablations on the left receive the same frozen language and lexical priors and relearn their own histories from scratch. The deep control has a different solver, cost and learning rule. The program and weight updates matter. The added value of **reading keyed corrections** remains unresolved. Each full versus no-read interval includes zero. That control retains the entire training history for the loss. The question of how to select, compress or transmit the history remains open.

The full learner lowers on-stream Brier error and negative log likelihood relative to approval-only fitting in all four cases. Comparing these values across different acting agents also changes the difficulty of the proposals. For instance the weak 1B model-only learner on Hugging Face has lower Brier error (.1189) than the complete one (.1490) and collects far fewer successes.

The approval term is minus log p. For rejections we use minus log(1 − .9999 p). The loss is closely related to [CAPS-Log](https://arxiv.org/abs/2611.15572) and much older work on learning from binary feedback. Our scientific question is where and **when** the information matters in a changing agent. See [the crossed replay](337_results.md). No new loss claim.
