# Two changed contexts affect calls to other operations

[Locked selection](1123_pre.md) · [numerical issue and resolution](1123_check.md) · [original selection code](../src/turn1123.py) · [deterministic worker](../src/fixed1123.py) · [report](../src/reportfixed1123.py) · [three learners](../results/program/1123/large3.json) CPU 7895796. Development. The first comparison uses one deliberately high-contrast turn and cannot by itself tell us how often a random exchange matters.

We kept the 328 approved answers to 164 dialogues from the same collector. At step four we exchanged which two example vocabularies got credit with those answers on training turn 81 alone. This choice was based on a likelihood score measured before this practice. The mean gap in agreement advantage between this turn and the lowest scoring eligible turn in that same step was 0.5025 nats per token. We refit the agreement control deterministically and tested on 730 turns from 320 development dialogues with unseen method and field names. Every training run here passed the identical prefix test.

| History | Competing method | Correct conflict | Valid | Legal error | Translator | Matched | Direct | All three |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Agree | 42.79 | 23.93 | 33.11 | 9.18 | 68.08 | 70.73 | 47.63 | 13.24 |
| Large | 9.59 | 54.66 | 75.66 | 21.00 | 64.20 | 72.05 | 52.60 | 34.34 |
| Change | −33.20 | +30.73 | +42.56 | +11.83 | −3.88 | +1.32 | +4.98 | +21.10 |

**All three learners change.** Use of a method from the competing registry falls by 41.10 points on Granite 8B, 32.19 on Phi-4 and 26.30 on OLMo 2 13B. Mean reduction 33.20 [30.89, 35.40]. For the operation in the changed example, 65 turns, it falls 59.49 [49.51, 69.01]. On **665 turns requesting other operations**, it falls 30.63 [28.28, 32.88]. This partition is by semantic operation. It does not imply all other services changed or that syntax is unaffected. The deterministic Agree baseline differs by −0.46 points in competing-method use from the old run.

The user-facing gain is large only for some clients. First-call correctness increases by 30.73 points [27.93, 33.47]. A client that can translate the competing method and fields had more correct calls before the intervention, by 3.88 [2.11, 5.72]. Errors that pass the active schema rise by 11.83 [9.93, 13.81]. All comparisons are paired across dialogue clusters and conditional on the trained models, with no new formal confirmation. [1124](1124_pre.md) tests the subsequent optimizer state independently. The seven-learner criterion and comparison to the second example at the same step are still outstanding.
## Cross-service check

[Analysis](../results/program/1132/orig3.json) 7896071. This is a follow-up after inspecting the three original changes. The edited record is a banking call. Of the 730 conflict turns, 97 involve banking and **633 ask about one of nine other services**. On the latter, use of a competing name decreases by 31.54 points (Granite 42.81, Phi-4 29.23, OLMo 2 13B 22.59). Correct calls rise by 25.96, legal errors rise by 13.38 and correctness after vocabulary translation falls by 4.53. Within banking the corresponding changes are −43.99, +61.86, +1.72 and +0.34. The deterministic comparison changes two demonstration contexts for one service. A subsequent count in [1133](1133_pre.md) found that seven other services have practice turns in this log. Music and events have none. These two are absent from this practice stage only. The shift in performance is broader than the operation name or service appearing on those demonstrations. [1132](1132_pre.md) tests whether the score predicts which other training requests have such leverage.
## Two choices in the same step

[Three learners, both choices](../results/program/1123/first3.json) CPU 7896225. Small is a bus request. It lowers competing-name use from 42.79 to 14.43%, a reduction of 28.36 points. On its 49 matched operations the reduction is 38.78 [30.82, 46.81], and on all other operations it is 27.61 [25.43, 29.85]. The benefits on first calls are 22.74 points. The cost after translation is 3.79, and the increase in legal errors 10.37. The contrast in competing names between Large and Small is 4.84 points in favor of Large (Granite +7.26, Phi-4 +0.27, OLMo 2 13B +6.99). Large gains an additional 7.99 points on the first response and has 1.46 points more legal errors. Changing two contexts is influential even at the low end of the score range in this particular batch. [The other 14 batches](1132_pre.md) were locked before this comparison.

## All seven models

[CPU 7897700](../results/program/1124/moment7.json) checks the deterministic arms and the two [state exchanges](1124_pilot.md). We use the same 164-turn, 328-response history and 730 evaluation turns from 320 dialogues throughout. The comparison among eligible steps motivated the choice at step four. These effects are for two different single training decisions at that particular step. A separate [14-step test](1132_pre.md) concerns breadth.

| Policy | Competing name | Correct first attempt | Legal error | Correct translated | Correct matching | Correct direct |
|---|---:|---:|---:|---:|---:|---:|
| Agree | 42.17 | 23.54 | 8.28 | 65.60 | 68.85 | 49.55 |
| Large, banking | 17.51 | 46.18 | 17.71 | 62.27 | 68.43 | 51.82 |
| Small, buses | 25.48 | 38.57 | 14.99 | 62.49 | 67.85 | 48.67 |

Changing the banking turn raises first-attempt success by **22.64 points [20.67, 24.58]** with conflicting retrieved examples. Every learner gains (3.42 to 38.77). It reduces competing method names by 24.66 [23.02, 26.26] but increases legal errors by 9.43 [8.26, 10.67], losing 3.33 [2.09, 4.60] after translation. The fraction getting all three attempts right rises from 15.09 to 31.02%. The low-score example from buses yields a 16.69-point reduction in competing names and a 15.03-point first-attempt gain. Both choices insert exactly one disagreement pair, preserving the step and all response targets. Selecting the banking example over buses reduces competing names in all seven models by 7.96 points on average [6.82, 9.11]. It gains 7.61 [6.33, 8.90] on first attempts with six positive learners. The translated contrast between choices is −0.22 [−1.12, 0.66].

The historical Agree differs by +0.06 points in competing-name rate when retrained in the new deterministic setting, with a change of −0.18 on correct first responses. OLMo 3 7B also uses a different accelerator class in that comparison. Use only the new controls to estimate effects.

