# A ScienceWorld score can be positive despite a drop from reset

20 December 2026. [Design](529_pre.md) · [Environment and related protocols](528_results.md) · [Open reader](../src/free529.py) · [Verifier](../src/verify529.py).

There are 87 training games drawn from 16 task types. Weight task types equally in the first table. Each agent sees the observation, visible room, inventory and past interactions. The reader has 50 free-text actions and no list of allowable commands or hidden progress. The main endpoint is the terminal score floored at zero, in game points. "Prior" takes the last nonnegative score on a path that ended in failure.

| Agent | Reset | Floored at 15 | Floored at 30 | Floored at 50 | Raw final | Raw change | Prior |
|---|---:|---:|---:|---:|---:|---:|---:|
| [OLMo 7B](../results/program/529/olmo7/summary.csv) | 4.29 | 14.09 | 13.49 | 13.49 | −7.86 | −12.15 | 14.89 |
| [Zephyr 7B](../results/program/529/zd/summary.csv) | 4.29 | 10.48 | 9.97 | 10.59 | −9.20 | −13.49 | 14.88 |

| Agent | Solved | Negative terminal score | Reached cap | Actions | Absent verbatim from menu | Unchanged public observation | Immediate repeated commands |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 7B | 2 | 19 | 66 | 3,413 | 3,074 | 2,750 | 2,320 |
| Zephyr 7B | 3 | 19 | 65 | 3,440 | 3,347 | 3,137 | 1,701 |

All 6,853 actions reproduced in new Java processes, including terminal scores. The simulator sometimes understands aliases, so menu mismatch alone does not count a failed transition. The terminal floor changes the sign of progress relative to reset. Last-nonnegative scoring nearly erases the gap between the two agents. Preserve the predefined main endpoint and disclose both sensitivities. Neither reader supplies a reliable stream of positive self-training targets yet. A procedure for syntax, binding and state changes needs an independently costed control here.

