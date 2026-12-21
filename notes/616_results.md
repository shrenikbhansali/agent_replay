# All-command training closes the accuracy gap

20 December 2026 • [Plan](616_pre.md) · [Matched controls](607_results.md) · [Two-part fits](../src/full616.py) · [Rollouts](../src/play617.py) · [Joint analysis](../src/compare618.py)

We retained all 7,450 primitive action targets in 681 demonstrations. Both variants use 9,576 positions before two passes and take 2,394 optimizer steps on the same seven releases. One fills extra training slots using a reservoir of old games, the other uses more commands from the current stage. Both include all new commands in each release. A separate experiment tests distribution shift.

| Policy | 1B open | 1B constrained | 7B open | 7B constrained |
|---|---:|---:|---:|---:|
| Call, 896 slots | 88 | 89 | 94 | 94 |
| Primitive, 896 slots | 20 | 18 | 60 | 63 |
| Primitive, 3,584 slots | 78 | 85 | 97 | 98 |
| Every position, extra replay | 98 | 97 | 95 | 96 |
| Every position, fresh only | 92 | 92 | 96 | 99 |

Wins on 120 human descriptions of training-source games. [1B scores](../results/program/618/olmo1/both/summary.csv) · [7B scores](../results/program/618/olmo7/both/summary.csv) · [1B effects](../results/program/618/olmo1/both/effects.csv) · [7B effects](../results/program/618/olmo7/both/effects.csv)

The extra-replay comparison is +5.00 points [−1.65, 11.40] for 1B open and +4.17 [−2.75, 10.79] constrained. It is −0.83 [−6.15, 4.71] for 7B open and −2.50 [−8.08, 2.86] constrained. The [first apparent 7B advantage](607_results.md) for bundled calls depends on giving the primitive agent too few updates. We also lack evidence for a reliable advantage from replay during this balanced mixture. Neither finding justifies eliminating replay from actual changing-skill experiments.

Resource costs still favor the interpreter. The 1B open replay actor takes 735 seconds of timed fitting, makes 2,261 decisions and reads 1,897,868 prompt tokens in the simulator. The 1B open translator takes 48 seconds of fitting, makes 120 decisions and reads 59,210 tokens. The 7B fresh constrained direct agent reads 1,921,553 tokens and makes 2,277 decisions. The constrained translator makes 120 calls, reads 59,210 tokens and still uses 1,477 game commands. It receives a strong built-in search policy. Report all these currencies. A comparison where only inference warrants the additional architecture should include the cost to maintain the tool and to create labels. We have no measurement yet of the cost to author a general interpreter.

The default for the next [new-operation test](624_pre.md) uses all command positions and replay on a four-type initialization. Both policies start fresh. The early six-type prompt itself leaks examples of the additional commands, even when its weights are reset. We removed those examples.
