# 1184 · Free-text actions also show dependence on memory

[Prospective design](1184_pre.md) · [Paired results](../results/program/1184/first.json) · [Prompt construction](../src/nomenu1184.py)

We removed the admissible action list for both practice and deployment. Students received a fixed explanation of command syntax and the public observation history. The 1,776 targets from 222 demonstrations, their order, and the limits of 20 tokens and 50 moves were held fixed. Each model trained at seed 115401 and acted twice on 120 training-source ALFWorld tasks. I saw no recommendations in training, A saw them throughout. The command syntax, token amounts and observations differ from the menu study. A comparison between the studies cannot identify just one of these changes.

| Student | Fit | Solo wins | Helped wins | Within 10 alone / helped | Cost alone / helped | Invalid commands per game alone / helped |
|---|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | I | 107 | 79 | 87 / 57 | 13.85 / 23.55 | 1.93 / 8.16 |
| OLMo 3 7B | A | 58 | 112 | 41 / 81 | 30.57 / 12.10 | 10.94 / 0.78 |
| Qwen3-8B | I | 113 | 108 | 89 / 67 | 11.82 / 17.16 | 0.44 / 1.25 |
| Qwen3-8B | A | 91 | 115 | 35 / 85 | 25.85 / 10.82 | 4.53 / 0.14 |

Cost charges 50 for a failure. The change in the independent-practice advantage when the recommendation disappears is **68.33 pp** [56.52, 79.39] on OLMo and **24.17 pp** [14.05, 35.09] on Qwen. The paired intervals resample rooms 10,000 times. This large change includes both improved and impaired performance. For OLMo the advantage is +40.83 pp alone and −27.50 with recommendations. For Qwen it is +18.33 and −5.83. Making a policy work well in both circumstances is difficult with free text. Invalid actions rise sharply under a change of display.

All four fits passed separate CPU checks. Analysis 7932630 ran `src/report1179.py text first bx125 bx126 bx127 bx128`. No claim about later learners or the published splits follows from this particular comparison. Mixed exposure and untrained baselines remain separate comparisons.
