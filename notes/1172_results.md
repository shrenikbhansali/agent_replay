# 1172 · Replaying the two OLMo policies in the released ALFWorld client

[Plan](1172_pre.md) · [Program](../src/parity1172.py) · [Independent replay](../results/program/1172/7925080/checked.json) · [Assisted-practice replay](../results/program/1172/7925081/checked.json)

The authors' ALFWorld 0.4.2 Gym environment with TextWorld 1.8.0 reproduced the public text, admissible commands, native score and win status after every issued action. The two trajectories per task expose the environment to qualitatively different behavior. They include many invalid moves as well as full-length unsuccessful games.

| Practice | CPU replay | Games | States including reset | Actions | Invalid | Successes | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|
| Independent | 7925080 | 120 | 1,725 | 1,605 | 122 | 107 | 13 |
| Assisted | 7925081 | 120 | 3,547 | 3,427 | 1,265 | 68 | 52 |

Only directory discovery was replaced with the explicit list of 120 training-source development games. The replay used the original game files, authors' evaluation configuration, public wrappers and native 50-step limit. The agent received none of the environment's file metadata. The Gym wrapper's end signal at the time limit was checked separately from the task's success flag.

These checks give evidence for using the faster simulator on this class of trajectories. They do not compare differently prompted agents or provide an official evaluation. The policies observe available commands, a material distinction from studies using only the room description.
