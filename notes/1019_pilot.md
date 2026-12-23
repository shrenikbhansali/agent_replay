# Reusing outputs magnifies both the gain and the cost of errors

[Protocol](1019_pre.md) · [two learners](../results/program/1019/two.json), CPU 7881962. OLMo 3 7B and Granite 8B, [1002](1002_pilot.md) one presentation per success. Each of the 700 episodes starts from a correct supplied state in the prior or active vocabulary. On each turn, retain a legal model output as the new state even when its arguments are wrong. A rejected output leaves state unchanged. Subsequent user and system text is recorded and fixed. No simulator response or live customer, no extra use of the answer to select or correct the next state.

| Earlier spelling differs from current | OneMatch | OneCross | Difference |
|---|---:|---:|---:|
| First call correct | 1.39 | 53.00 | +51.61 |
| All calls correct | 0.71 | 33.14 | +32.43 |
| End state current and correct | 1.07 | 39.68 | +38.61 |
| End correct on 495 longer episodes | 1.11 | 35.35 | +34.24 |
| At least one wrong accepted state | 4.46 | 58.71 | +54.25 |
| Obsolete names persist to end | 94.46 | 5.54 | −88.93 |

End-state gain +38.61 [35.93, 41.18], with +36.21 and +41.00 across learners. On the longer subset +34.24 [31.21, 37.27]. C terminal is 45.14 versus 46.50 when starting with a perfectly converted previous state. A registry translation therefore remains a strong option.

**Structural acceptance does not ensure progress.** Across 1,564 subsequent turn positions per condition, OneCross changes direct accuracy from 1.25 to 40.65, rejection from 95.35 to 10.73 and accepted errors from 3.40 to 48.63. The C case has 47.97 wrong calls for OneCross. It is risky to replace rejection by a confident complete-looking answer. [1026](1026_pre.md) quantifies what action checks can recover for a single lookup.
