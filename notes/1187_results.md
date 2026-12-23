# 1187 · Direct and native ALFWorld clients agreed on a rehearsal

[Protocol](1187_pre.md) · [Driver and validator](../src/bridge1187.py) · [Independent student](../results/program/1187/7927501/checked.json) · [Assisted student](../results/program/1187/7927547/checked.json)

The separate uncached client and the published Gym client each replayed the same commands produced on 14 of the original training-source games. Both matched every reset and state digest, legal action list, win flag and terminal result of the original traces. Native file discovery enrolled all 14. The Gym run used the evaluation settings, batch size two, ALFWorld 0.4.2 and TextWorld 1.8.0. The PDDL tasks were compiled directly in the first client.

| Policy | Replayed actions | Invalid | Wins | Capped failures |
|---|---:|---:|---:|---:|
| Independent | 185 | 1 | 12 | 2 |
| Assisted practice | 298 | 95 | 10 | 4 |

The two replays provide an engineering check on known trajectories. They expose neither an official result nor a new model comparison. Native verification reads the task type in the benchmark's own loader. The model sees no file names, type labels or trajectory annotations. The 120-game rehearsal using the previous accelerated interface is documented in [1172](1172_results.md).
