# 1195 · Losing the memory can erase gains on ScienceWorld

[Plan](1195_pre.md) · [Verified practice bank](1192_pre.md) · [All six learners and direct controller](../results/program/1195/baseline.json) · [Analysis](../src/report1195.py). Training-source development games only. Analyses 7934957 and 7935342.

We measured all 165 variations from 30 task types. A student acts in the live text simulator, with no list of admissible commands or reward messages. Its only optional help is a suggestion retrieved from past successful interactions. The learning conditions use the same 4,651 actions from 154 completed games, in identical order over 582 updates. During practice the memory excludes the demonstration being used. The learner acts either alone or with a suggestion, without weight changes between deployments.

The first outcome gives each task type equal weight and averages the nonnegative final game scores (0–100). A full win requires reaching complete success. Report raw numbers of wins separately because task types have unequal numbers of games.

| Policy | Solo score | Assisted score | Solo wins | Assisted wins |
|---|---:|---:|---:|---:|
| Direct retrieval of the proposed action | — | 34.14 | — | 26 |
| OLMo 3 7B before fitting | 2.96 | 4.84 | 0 | 2 |
| OLMo, independent practice | 48.24 | 35.37 | 54 | 30 |
| OLMo, assisted practice | 9.52 | 48.03 | 0 | 56 |
| Qwen3-8B before fitting | 19.37 | 36.21 | 11 | 36 |
| Qwen, independent practice | 54.17 | 51.22 | 55 | 64 |
| Qwen, assisted practice | 21.81 | 50.49 | 7 | 67 |

The mean score immediately after reset was 1.47. An unchanged model or a controller that simply executes every recommendation does worse than at least one trained agent in both families. A score above reset is possible even when the agent never completes a task. This is particularly important for the OLMo student practicing with advice. It scores 9.52 without the memory and completes **none** of the 165 games.

| Independent minus assisted practice | Solo | Assisted | Difference of practice effects |
|---|---:|---:|---:|
| OLMo | +38.72 [29.02, 48.19] | −12.66 [−21.93, −3.95] | +51.38 [38.83, 63.51] |
| Qwen | +32.36 [22.81, 41.93] | +0.74 [−7.36, 8.79] | +31.62 [18.29, 44.85] |

These differences concern score points. Paired intervals resample task types conditional on the first seed. OLMo changes which kind of practice wins when help is restored. Qwen's two assisted results are close despite the 32-point difference alone. The independently trained Qwen agent takes 56.42 steps per game with help under equal task weighting, versus 43.57 for the always-assisted agent. Task completion, partial credit and cost give different information. This study tests the same expert actions under two displays. It says nothing by itself about the value of collecting more demonstrations, exchanging labels or reusing a self-generated memory. Compare [the matched collector study](1198_qrepeat.md) for those separate questions.
