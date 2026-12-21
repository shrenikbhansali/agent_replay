# A retrieval mistake can become a training label

20 December 2026 • [Follow-up design](596_pre.md) · [Previous learner](570_results.md) · [Simulation code](../src/remove596.py) · [Receipt](../results/program/596/verified.json) · [Intervention outcomes](../results/program/596/cases.json)

**Discovery example.** In nine 1B uniform-replay successes the agent took an object, heated it, cooled it and moved it. The two transformations were both actions selected by the memory operator. Removing just the heating command preserved all nine wins. Removing just cooling preserved none. Every one of these games entered memory. Four heating commands were selected for fresh training, each in both training passes. The one occurrence under 1B G was on a game shared by U in block two. The evidence establishes delivery of a needless action to the learner. It does not establish that training on that specific action lowered future performance.

## Scope of the check

For 531 and 548 we considered all household successes. For 570 we took all wins in each independent 576-game acquisition path. The large-scale screening condition is at least two different legal types among heat, cool and clean. A command designated legal can still have a redundant effect. There were 54 qualifying policy episodes over 43 unique games. A seeded check added 18 single-transformation controls. Together these 72 policy episodes concern 57 unique games. The original scripts, individually omitted steps and complete omissions cost 320 resets and 4,886 issued commands including verification. The single-step deletion and all-deletion checks on single-transformation controls are the same intervention run twice. CPU job 7848886.

| Source | Wins | With any transformation | With mixed transformations | Transform commands in mixed wins | Removable one at a time | Removable slots selected for training |
|---|---:|---:|---:|---:|---:|---:|
| Warm demonstrations | 119 | 59 | 0 | 0 | 0 | — |
| Later demonstrations | 572 | 284 | 0 | 0 | 0 | — |
| 7B U | 399 | 208 | 3 | 8 | 5 | 1 |
| 7B G | 414 | 215 | 4 | 8 | 4 | 0 |
| 1B U | 267 | 182 | 40 | 123 | 85 | 28 |
| 1B G | 244 | 162 | 7 | 19 | 12 | 3 |

All original runs reproduced exactly on public prompts and outcomes. Each of the 54 mixed wins tolerated at least one single deletion. Removing every legal transformation eliminated every win. None of the 18 single-transformation controls still succeeded after the transformation was taken out. For the 158 legal transformation decisions in mixed wins, deletion preserved 106. Those comprised 86 memory actions, 18 model actions and two other procedure actions. Memory made 136 of the 158 decisions under study. Both the numerator and this exposure are important.

## How does a command travel?

For those 106 individually removable commands the four histories together include 31 fresh training slots and one later reservoir slot. All 32 slots were presented twice, for 64 command presentations. Only two of these 106 command records appeared in a subsequent reservoir. **The main route here is fresh practice on accepted episodes.** It would be incorrect to attribute most of the exposure to revisiting old data. All 54 episodes entered the active memory at a subsequent release, including release six after the last acquisition block. Further use of an episode by future retrieval is a separate question. Counts are additive over policies and include a repeated game across policies.

## Nonadditivity

In two 1B U episodes *each* individual transformation was dispensable while dropping all of them failed. One trajectory included six such commands on an egg. The other included nine on a pot. This rules out treating the set of single-step dispensability judgments as an equivalent compressed script. A comparison of retained subsets can test whether removing redundant commands jointly requires conditioning on previous deletions. This is a post-hoc diagnosis of selected episodes. A positive paper result requires a useful decision rule under real learning costs and an improvement on new games.
