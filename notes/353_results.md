# A database agent with several possible right answers

[Prompts](348_candidates_pre.md) · [Execution](349_execute_pre.md) · [Readout](350_reader_pre.md) · [Repair](352_review_pre.md) · [Learning model](353_query_pre.md) · [Training](../src/querylearn.py) · [Replay](../src/queryreplay.py) · [Scoring](../src/querystats.py)

Each prompt has four drafts. The six-draft condition also reviews the first typed attempt after seeing an execution report and makes an independent proposal with a separate example. The agent can run each program on an offline SQLite database. The only task supervision is an outcome check on at most one answer per request, with no retry. An unexecutable set fails without a check. Candidate programs were generated offline and frozen before any grading. For selecting an action the distribution marginalizes over observed equivalence classes and includes the possibility that every proposal is wrong. Ordering sensitivity is inferred from public question cues. The grader applies the posted local comparison. Claims here concern **a controlled adaptation of Spider training data**. We have studied these databases before in other settings. We never use the official validation set in this comparison.

There are 5,747 unique training requests from 112 databases and 1,244 development requests from 28 separate databases. The stream columns count approvals over all eight blocks. P fits positive cases. B fits both outcomes. Rates are percentages, differences are percentage points with 95% intervals from 10,000 paired resamples of development databases conditional on the two training streams. Attainable is choosing a working proposal whenever one exists, using answers only for this diagnostic.

| Size / drafts | Stream P | Stream B | Vote | P | B | Attainable | B − P | B − vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B / 4](../results/skills/spider/learn348/policy353_1_4/groups.csv) | 1084 | 1130 | 19.45 | 20.34 | 21.46 | 22.35 | 1.13 [0.55, 1.87] | 2.01 [1.07, 3.19] |
| [7B / 4](../results/skills/spider/learn348/policy353_7_4/groups.csv) | 2920 | 3016 | 45.26 | 48.15 | 50.72 | 55.23 | 2.57 [1.49, 3.85] | 5.47 [3.82, 7.38] |
| [1B / 6](../results/skills/spider/learn348/policy353_1_6/groups.csv) | 1179 | 1245 | 19.86 | 22.03 | 22.99 | 24.92 | 0.96 [0.35, 1.67] | 3.14 [1.72, 4.87] |
| [7B / 6](../results/skills/spider/learn348/policy353_7_6/groups.csv) | 2974 | 3076 | 46.22 | 49.36 | 52.89 | 58.92 | 3.54 [1.82, 5.53] | 6.67 [4.60, 9.20] |

| Size / drafts | Contested | B there | Initial | W | R | M | WR | Independent | Brier | B − WR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B / 4](../results/skills/spider/learn348/policy353_1_4/groups.csv) | 213 | 44.60 | 20.02 | 21.46 | 20.98 | 20.02 | 21.38 | 21.54 | 21.46 | 0.08 [-0.16, 0.40] |
| [7B / 4](../results/skills/spider/learn348/policy353_7_4/groups.csv) | 626 | 52.08 | 46.30 | 49.60 | 50.24 | 47.19 | 51.13 | 50.80 | 50.72 | -0.40 [-0.98, 0.08] |
| [1B / 6](../results/skills/spider/learn348/policy353_1_6/groups.csv) | 346 | 41.33 | 20.82 | 23.07 | 22.51 | 21.14 | 23.07 | 22.83 | 22.75 | -0.08 [-0.52, 0.34] |
| [7B / 6](../results/skills/spider/learn348/policy353_7_6/groups.csv) | 859 | 54.02 | 47.27 | 52.17 | 51.13 | 47.51 | 52.97 | 52.41 | 52.73 | -0.08 [-0.62, 0.45] |

| Extra drafts | B vs four | Ceiling gain | Review adds | Independent adds | Review vs first try |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1B / 6](../results/skills/spider/learn348/policy353_1_6/groups.csv) | 1.53 [0.54, 2.53] | 2.57 [1.52, 3.69] | 0.00 [0.00, 0.00] | 2.57 [1.52, 3.69] | -0.16 [-0.42, 0.00] |
| [7B / 6](../results/skills/spider/learn348/policy353_7_6/groups.csv) | 2.17 [1.01, 3.52] | 3.70 [2.68, 4.90] | 1.29 [0.68, 1.85] | 2.65 [1.61, 3.86] | -1.93 [-4.33, 0.19] |

| Dev charge | Draft input | Draft output | Judge input | Capped | Calls | Executable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B / 4](../results/skills/spider/learn348/policy353_1_4/costs.csv) | 938146 | 413139 | 209024 | 1716 | 4134 | 1273 |
| [7B / 4](../results/skills/spider/learn348/policy353_7_4/costs.csv) | 938146 | 394557 | 583213 | 1623 | 4613 | 3389 |
| [1B / 6](../results/skills/spider/learn348/policy353_1_6/costs.csv) | 1668165 | 493656 | 360044 | 1720 | 6619 | 2203 |
| [7B / 6](../results/skills/spider/learn348/policy353_7_6/costs.csv) | 1664817 | 480348 | 909542 | 1623 | 7095 | 5263 |

A contested case has two or more different ordered results. The W, R, and M ablations permit updates to the OLMo output row, compiled program or procedure memory respectively. All include the fixed readout prior and basic voting structure. Independent fits each procedure with a sigmoid and uses the probability of the chosen procedure. Brier fits the structured outcome using squared error. Judge input counts the readout over every valid action. Actual offline caching reused identical text. Calls count parsed statements before deduplication. Review versus first try compares review with the candidate the review actually saw, which can be a fallback. The two increments compare perfect selection to that of the original pool. Those increments overlap.

### Findings

1. B gains over P in all four configurations. For 7B six drafts, 44 more correct answers on development and 102 more in the stream. This is evidence that a rejected commitment can be informative even without a unique answer.
2. The agreement model has little advantage over independent scoring at deployment. The memory contribution to this ranker is small. One cannot infer the necessity of all three components. Prompting and proposal coverage matter. At 1B adding the extra independent draft correctly solves 32 development questions previously unavailable. Review adds zero. At 7B the corresponding numbers are 33 and 16. Review has better stand-alone accuracy at 7B but is more redundant.
3. The same task-level comparison benefits a cheaper decision rule as well. [Related work](351_sqlprior.md) already studies continual reranking. A useful test is a [generative recipient without access to the proposals at deployment](354_results.md).

All grades were collected after CPU reconstruction of the eight updates in each of 64 variants across settings. One 7B extra feature job rejected a storage cast. The lossless rerun and check identified exactly one changed activation on casting. The stored rerun uses float32. See [ledger](../QUEUE.md).
