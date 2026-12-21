# What pays for itself across three generations?

[Experiment](384_loop_pre.md) · [First run](384_results.md) · [Repeats and prices](388_pricing_pre.md) · [Paired analysis](../src/repeat418.py) · [Cost calculation](../src/price418.py)

We ran six ways of learning across three rounds and three paired permutations of the same 4,311 training requests. All have a single submission per request. They update a rank-eight adapter, a retrieval store and a selector that chooses among three SQL drafts. Each row gets its own later stream outcomes. Within each size and permutation the first generation is shared. Development has 1,244 requests on 28 other databases. Results are paired by request before resampling databases. The seeds change the order within each block. We validate both the order within each matched experiment and the exact membership of every block across permutations.

**Using every incumbent approval is the strongest of these systems on both immediate service and later accuracy.** It also uses substantially more training steps and retains a larger store. Optimizing the cost of an exact learning rule by skipping unnecessary submissions helps the agent serve more requests than blindly executing that same rule. The learning rule itself has no demonstrated advantage over simpler policies in final development accuracy.

### 7B results

[Development](../results/skills/spider/learn348/teaching381/loop384/pooled418_384_7_3841_3842_3843/dev.csv) · [Service](../results/skills/spider/learn348/teaching381/loop384/pooled418_384_7_3841_3842_3843/service.csv) · [Compute](../results/skills/spider/learn348/teaching381/loop384/pooled418_384_7_3841_3842_3843/compute.csv). Service counts the correct answers on the 4,311 learning requests. The remaining accuracy figures are percentages on development after the third update. Start at 45.18% selected. Mean per call averages the three attempts. Reach is success on at least one. Vote is a plurality of ordered answers.

| Archive | Service | Steps | Mean per call | Reach | Vote | Selected |
|---|---:|---:|---:|---:|---:|---:|
| Paired | 2,125.0 | 48 | 44.12 | 58.76 | 51.61 | 53.97 |
| Flat | 2,108.0 | 48 | 44.41 | 58.90 | 51.69 | 54.34 |
| Ordinary | 2,083.7 | 48 | 44.42 | 59.11 | 51.55 | 54.18 |
| Weighted | 2,099.7 | 48 | 45.04 | 59.49 | 52.57 | 54.96 |
| Greedy | 2,191.7 | 48 | 44.68 | 59.11 | 51.63 | 54.29 |
| All | 2,307.3 | 289.3 | 49.93 | 64.07 | 57.07 | 59.43 |

Paired minus ordinary is −0.21 points [−1.27, 0.74] after three rounds. Each seed gives +0.80, −4.10 and +2.65 points. Paired minus flat is −0.38 [−1.05, 0.31], minus greedy −0.32 [−1.17, 0.52], minus weighted −0.99 [−1.87, −0.08]. The all minus greedy effect is +5.14 [3.55, 6.97], positive for each draw. Their only prescribed difference is how many approvals they retain and how they use them. Later training inputs and verdicts can change. All trains from about 2,307 and retrieves from the same number of cases. Each capped agent trains from 384 and retrieves from 72.

### 1B results

[Development](../results/skills/spider/learn348/teaching381/loop384/pooled418_384_1_3841_3842_3843/dev.csv) · [Service](../results/skills/spider/learn348/teaching381/loop384/pooled418_384_1_3841_3842_3843/service.csv) · [Compute](../results/skills/spider/learn348/teaching381/loop384/pooled418_384_1_3841_3842_3843/compute.csv). Start at 17.77% selected. Here capped policies train from 144 and retrieve from 36 cases. All keeps about 1,105 for both.

| Archive | Service | Steps | Mean per call | Reach | Vote | Selected |
|---|---:|---:|---:|---:|---:|---:|
| Paired | 973.0 | 18 | 25.22 | 35.29 | 32.07 | 33.28 |
| Flat | 980.7 | 18 | 25.88 | 35.69 | 32.10 | 33.36 |
| Ordinary | 953.7 | 18 | 25.12 | 35.32 | 31.83 | 32.50 |
| Weighted | 959.0 | 18 | 24.66 | 34.78 | 31.03 | 32.34 |
| Greedy | 997.0 | 18 | 24.90 | 34.81 | 31.24 | 32.45 |
| All | 1,105.0 | 139.7 | 29.75 | 39.92 | 36.04 | 37.11 |

Paired minus ordinary is +0.78 [−0.07, 1.66]. Paired minus flat is −0.08 [−1.07, 0.87], minus greedy +0.83 [−0.28, 1.88], minus weighted +0.94 [−0.03, 1.91]. All minus greedy is +4.66 [2.77, 6.84]. At both sizes ordinary and paired serve different archives. The cleaner estimate of the benefit of skipping useless calls compares paired with its own unredirected virtual actions. That accounting gives 60.3 extra correct submissions at 7B and 22.3 at 1B with matched training records, on average.

### How expensive is selectivity?

An agent may want a store of demonstrations it failed to produce with the direct call or that the whole incumbent would have missed. In each frozen generation use the [exact probability formula](387_frontier.md) to compare two collection rules. Separate searches for demonstrations among the entire block. Nested looks only among the weight-training offers taken. The latter can stop exploring sooner. Both have the same practice distribution. We evaluate the two rules on each realized starting state from the paired agent, holding proposals and outcomes fixed and redrawing the order and random decisions. The [full pricing table](../results/skills/spider/learn348/teaching381/loop384/cost418.csv) contains half, nominal and double budgets. Quantities here are sums over rounds averaged over runs. TV is the mean total variation distance per round between the two joint record distributions.

| Size | What the demo must fix | TV | Demos separate / nested | Departures separate / nested | Lost separate / nested | Recovered separate / nested | Service separate / nested |
|---|---|---:|---:|---:|---:|---:|---:|
| 7B | Direct | .019 | 72.0 / 71.9 | 216.7 / 216.5 | 94.2 / 94.2 | 38.1 / 38.1 | 2,127.5 / 2,127.6 |
| 7B | Incumbent | .992 | 67.0 / 38.1 | 390.7 / 216.5 | 172.6 / 94.2 | 67.1 / 38.1 | 2,078.1 / 2,127.6 |
| 1B | Direct | .081 | 36.0 / 35.5 | 62.6 / 62.2 | 23.1 / 22.9 | 12.2 / 12.2 | 973.4 / 973.6 |
| 1B | Incumbent | .994 | 27.5 / 12.2 | 149.3 / 62.2 | 57.1 / 22.9 | 27.5 / 12.2 | 954.7 / 973.6 |

At the nominal memory budget the 7B agent pays about 49.5 net correct answers to get 29 more demonstrations that fix the full incumbent. Doubling the budget raises its mean separate list to 79.0 but the nested list remains about 38.1. These fixed-state comparisons cannot predict what happens after a new agent trains from the changed list. The [389 intervention](389_rare_pre.md) measures those later effects.
