# 1167 · What the 20 deployed agents actually saw

[Protocol](1167_pre.md) · [Source runs](../results/program/1166/paired.json) · [Archive checks](../results/program/1167/index.json) · [Replay](../src/archive1167.py) · [Next experiment](1168_pre.md)

CPU jobs 7924195 through 7924214 replayed all 2,400 sessions from Study 1166. Job 7924215 verified the index. Every public observation, menu, command, and transition matched its original digest. Each of the 2,069 successes contained a legal command usable for training. There are 120 distinct starting tasks. Several collectors and displays acted on each. The rows below combine the same five practice policies per model and deployment condition.

| Agent | Deployment | Sessions | Wins | Commands overall | Commands in wins | Legal in wins | After deduplication |
|---|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | Unaided | 600 | 416 | 13,532 | 4,332 | 4,218 | 4,196 |
| OLMo 3 7B | Assisted | 600 | 533 | 8,725 | 5,375 | 5,290 | 5,284 |
| Phi-4 14B | Unaided | 600 | 535 | 9,975 | 6,725 | 6,500 | 6,477 |
| Phi-4 14B | Assisted | 600 | 585 | 6,982 | 6,232 | 6,160 | 6,150 |

Deduplication counts only the first instance of an identical observation, menu and issued command in a session. The main training recipe keeps legal repeats. Invalid moves remain visible as history. Every logged state is reconstructed from the text simulator, without inferring the intended behavior or assigning a perfect command. The raw text stays local.
