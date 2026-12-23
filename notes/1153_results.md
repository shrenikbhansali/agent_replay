# 1153 · Memory almost halved the cost of collecting household demonstrations

23 December 2026. [Design](1153_pre.md) · [Worker](../src/teacher1153.py) · [Receipt](../results/program/1153/checked.json) · [Paired report](../results/program/1153/paired.json) · [Analysis](../src/compare1154.py).

The same scripted ALFWorld agent used three rules for choosing the next unsearched location on the same 240 training games across 52 rooms. The empirical memory ranks locations by object-specific and then global pickup counts from 112 successful unaided games in the earlier 120-game bank. It has no test-time access to the game identifier or the actual object location. The search order is the intervention. The parser and procedures for navigating, transforming and delivering are common.

| Order | ≤10 actions | ≤15 | ≤30 | ≤50 | Mean cost, failures cost 50 |
|---|---:|---:|---:|---:|---:|
| Fixed hash | 67 | 118 | 191 | 227 | 20.00 |
| Learned from pickups | 179 | 209 | 226 | 237 | 10.81 |
| Authored prior | 154 | 180 | 216 | 233 | 13.18 |

Memory gained 11 games and lost one at 50, a 4.17 percentage point gain with a room bootstrap interval of 0.40 to 8.49. Within 10 commands it gained 46.67 points [37.82, 54.65]. It saved 9.20 actions per task [6.63, 11.67]. The intervals resample 52 rooms with replacement 10,000 times, conditional on this memory and task panel. The acquisition cost of the prior is excluded from these per-task numbers. Hash search is a weak baseline. The authored prior is competitive in final wins.

226 games were solved by both hash and empirical memory. The three-way overlap is 222. On those 222, the hash, memory and authored trajectories have 4,011, 2,225 and 2,605 commands and 2,050, 938 and 1,150 location decisions respectively. Of these commands, 22, 12 and 11 were outside the corresponding menus. Retain them as experienced history, omit them as supervision. Even when the outcome is held fixed, the amount and kind of practice available change. This does not yet tell us which trajectories are better for students.

The 240 games and 120 downstream probes have no overlap at scenario-directory level. The earlier pickup bank and the probe share 14 distinct scenario directories. The bank supplies aggregate counts only. Report a probe sensitivity excluding those scenarios and keep independent rooms for a later locked test. All are development data from the training source, with the Study 516 menu rendering correction and Study 518 simulator.

Collector jobs 7901808–7901810. CPU 7901813 replayed all 720 attempts with the same simulator and reconstructed the controller's decisions, feedback, menu and terminal state. Tokenization preflight 7901963 exercised all 8,796 eligible training commands on four tokenizers. The optional visible suggestion in [1154](1154_pre.md) matches 886 of 938 search decisions in the memory log before sampling. It is an approximation computed from public history. It does not reveal the actor's internal state.
