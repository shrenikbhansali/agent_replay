# The same three examples have different effects after different training

20 December 2026 • [Plan](620_pre.md) · [Exposure intervention](../src/mix620.py) · [Prompts](../src/cross621.py) · [Rollout](../src/ground622.py) · [Paired estimates](../src/effect623.py)

## What we changed

At each size use two starting points from [the six-type experiments](597_results.md). D fits one human request per demonstration, T fits the parallel template. X and Y repeat the post-initialization fits of D and T, respectively, with three earlier examples visible on one of the two presentations of every practice slot. They use the same target, positions, optimizer restarts and step count. Their extra context has a cost. During deployment, all four agents see identical prompts and examples within a memory condition. The 120 novel-to-training games are the **same development assignments** throughout these studies. They use the primary human rendering. The learned routine inventory, the handwritten location preferences and the action budget of 50 are fixed.

## Wins out of 120 with valid call syntax

Each cell counts native successes after actually executing the model's predicted call. The first two letters after the baseline column denote retrieval order and the text of the chosen examples, respectively. H means human, T means template and R means random selection. A template is paired with its original human request and the same action. The key comparison is HH against empty memory.

| Model and practice | Empty | HH | HT | TH | TT | RH | RT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7B D | 94 | 87 | 86 | 87 | 88 | 84 | 87 |
| 7B T | 60 | 73 | 60 | 71 | 67 | 64 | 69 |
| 7B X | 94 | 94 | 94 | 95 | 95 | 90 | 90 |
| 7B Y | 61 | 69 | 62 | 67 | 67 | 65 | 68 |
| 1B D | 89 | 85 | 85 | 88 | 85 | 84 | 88 |
| 1B T | 46 | 70 | 54 | 64 | 55 | 55 | 49 |
| 1B X | 90 | 92 | 89 | 88 | 87 | 85 | 86 |
| 1B Y | 46 | 59 | 48 | 55 | 49 | 49 | 48 |

[7B table](../results/program/623/olmo7/7848953/7849662/syntax/native/summary.csv) · [7B effects](../results/program/623/olmo7/7848953/7849662/syntax/native/effects.csv) · [1B table](../results/program/623/olmo1/7848943/7849663/syntax/native/summary.csv) · [1B effects](../results/program/623/olmo1/7848943/7849663/syntax/native/effects.csv)

**The training condition changes the effect of memory.** At 7B the human examples cost D seven wins while T gains thirteen. The change for D minus the change for T is −16.67 percentage points [−28.07, −6.90]. D's own change, −5.83 [−13.45, 0], is less decisive than the difference between the effects. At 1B the corresponding effect difference is −23.33 [−33.61, −13.56]. T gains 24 wins without losing any. Human examples are useful to a model trained on the other style. Relative to randomly chosen human examples, retrieving by similarity adds nine wins at 7B and fifteen at 1B for T. The gains over random are smaller for D.

**The interaction becomes weaker with ordinary exposure during practice.** For X versus Y the corresponding estimates are −6.67 [−16.98, 3.96] at 7B and −9.17 [−20.79, 1.83] at 1B. The paired change from the original interaction is +10.00 [+0.97, +20.95] at 7B and +14.17 [+5.37, +22.73] at 1B. Training with demonstrations may prevent the disruption from adding context. The improvement is partly due to less benefit for Y as well. In the main 7B contrast, X with memory reaches the same score as D without it. An agent which always uses the human training signal and never retrieves is a serious competitor.

## Free-form sensitivity

At [7B](../results/program/623/olmo7/7848953/7849662/open/native/summary.csv), D goes from 94 to 83, T from 34 to 67, X from 94 to 94 and Y from 36 to 59. At [1B](../results/program/623/olmo1/7848943/7849663/open/native/summary.csv), the pairs are 88 to 85, 19 to 51, 89 to 92 and 19 to 34. The larger effects include changes in how often the model emits a valid call. Use the constrained results for interpretation. All four original anchors agreed at each size and decoder. The execution queue collapsed identical bindings within the same game and setting. The [7B syntax replay](../results/program/622/olmo7/7848953/7849662/syntax/checked.json) used 322 distinct executions for 3,360 decisions, and [1B](../results/program/622/olmo1/7848943/7849663/syntax/checked.json) used 339.

## What survives

The basic effect persists with the same three examples and with identical syntax requirements. There is no basis yet for spending additional learning resources on a routing policy. T has worse language match and more headroom than D. X and Y read more tokens than their controls. The intervals above are paired room resamples conditional on the histories and the particular fits. Both models use the same room assignments, so their evidence is dependent. The panel has informed prior experiments and receives no claim of confirmatory significance. We need to beat matched exposure, always-on and never-on memory with a policy based on earlier evidence. A transfer test should change which procedures are available while keeping the language source fixed.
