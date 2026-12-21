# A paid command interface changes what a grid result means

20 December 2026 · [Protocol](577_pre.md) · [Layout audit](../src/layout577.py) · [Enrollment digest](../results/program/577/bundle.json) · [AgentBoard adapter](../src/board578.py) · [Rule verification](../results/program/578/T/verified.json) · [Hash verification](../results/program/578/R/verified.json) · [Batch alignment](../results/program/579/alignment.json)

The AgentCL ordering and group sizes were reconstructed on 32 fresh environment seeds in eight independent bundles of four seeds each. The released tasks remain excluded. Single development layouts are fresh. The task families and many wordings are familiar. All 896 resets reproduced exactly. The 896 layouts represent 174 distinct mission strings. Eleven of the 224 harder targets in the dependent streams share their exact mission text with a simpler source within the same bundle.

We used the native mission. The [AgentBoard reset](https://github.com/hkust-nlp/AgentBoard/blob/bb7255e2daf1989069a186dad9e53f70680961db/agentboard/environment/babyai_env.py#L629-L644) replaces two temporal expressions with a conjunction. In 68 layouts its string differed from the native mission, spanning OpenRedBlueDoorsDebug (32), OpenDoorsOrderN4Debug (26) and GoToSeqS5R2 (10). This is important for learning ordered operations. A model has to know the requested order before a test can ask whether it learned to respect that order.

## Validation under native stopping

The policy gets the result of a real check command before every substantive action. Every check consumes one external decision. Success requires positive native reward at termination. The model has no access to subgoal annotations or hidden simulator state. A verifier checked every emitted list against the simulator, then repeated each selected macro command through a second native path, confirming actions, primitive effects, observations and reward. An additional batch-level check on T reproduced every recorded trajectory under the learning harness. The T policy is the previous hand-authored grid controller. R selects by a deterministic hash, with the same repeated-action filter.

| Development grouping | Layouts | T wins after 12 substantive actions | T wins after 25 | R wins after 12 | R wins after 25 |
|---|---:|---:|---:|---:|---:|
| Unique union with complement | 896 | 567 | 608 | 309 | 391 |
| Dependent | 448 | 314 | 340 | 162 | 206 |
| Simpler source within dependent | 224 | 189 | 195 | 117 | 138 |
| Harder target within dependent | 224 | 125 | 145 | 45 | 68 |
| Conventional | 320 | 223 | 237 | 143 | 176 |
| Complement | 288 | 131 | 137 | 81 | 99 |

Each dependent and conventional pair shares 20 layouts. The rows overlap and should never be added. These frozen policies do not acquire any experience on the stream. Their difference between source and target success illustrates the change in difficulty alone. It cannot identify a transfer gain.

T used 18,572 external commands and 24,032 primitive moves. R used 28,362 and 29,142 respectively. Under T, 177 terminal actions stopped before the full macro completed, 28 native terminal flags differed from the wrapper flag and six episodes truncated. For R the corresponding counts are 202, 80 and five. Counts are based on the native end flag and wrapper end flag recorded at the same action. They need not reflect a difference in official progress because no released progress annotations were used. These are development controls, not AgentCL leaderboard scores.

[Planned deployment of learned states](579_pre.md).
