# Exchanging approved demonstrations teaches a default

Development, 22 December 2026. [Design](1054_pre.md) · [Probe](../src/authority1054.py) · [Analysis](../src/report1054.py) · [First results](../results/program/1054/two.json), CPU 7884593.

Change one word of the same instruction between the list and the examples. The input contains two human-authored registries for the same task. The client accepts the method and argument names of the designated source. No data from these prompts have been used during learning. Of the 730 development questions, the examples contain the target method on 562 and also all the required output keys for it on **506**. Only this latter subset enters the primary comparison. A prompt need not identify the corresponding roles unambiguously, even when a name is present.

| Outcome on 506 covered requests | Recorded | Exchanged | Change in points |
|---|---:|---:|---:|
| Correct complete call when the list governs | 34.19 | 55.34 | +21.15 [18.51, 23.87] |
| Correct complete call when examples govern | 12.65 | 1.19 | −11.46 [−13.53, −9.49] |
| Equal mixture | 23.42 | 28.26 | +4.84 [3.38, 6.30] |
| Both calls right for the same question | 1.09 | 0.10 | −0.99 [−1.68, −0.39] |
| Both method names right | 2.67 | 0.20 | −2.47 [−3.48, −1.55] |
| Any method in the list vocabulary both times | 76.28 | 93.38 | +17.09 [14.93, 19.36] |
| Chosen namespace follows each instruction | 3.06 | 0.30 | −2.77 [−3.84, −1.76] |
| Both full calls right after translating | 63.04 | 63.34 | +0.30 [−2.40, 3.00] |

The two individual models need separate interpretation. On OLMo 3 7B the treatment effect is +20.55 points when the list governs and −23.12 for examples. Granite 8B already uses list names on 98.42% of the examples-authoritative cases after recorded replay. It improves 21.74 points on list-governed questions but moves only +0.20 points on the other condition. Its list performance can still change greatly **within** the same namespace through choosing a different operation, keys or values. The pooled equal-mixture gain hides −1.28 in OLMo and +10.97 in Granite.

**Only one of the 1,012 agent-question pairs** gets both full calls right with Block, compared with 11 with Replay. With the display order reversed simultaneous accuracy is 0.10% and 0.59%, and with a differently worded early request it is 0% and 0.10%. This is a poor regime for flexible source use. The trained agents had always been rewarded for naming a tool in the current list. Neither agent was taught to select the authority when prompted. [1055](1055_pre.md) tests whether conditional supervision teaches that ability. The same dialogue clusters enter every reported difference. The interval describes variation over the covered dialogues under fixed policies. Findings on this constructed client request do not measure a prevalence in real deployments.
