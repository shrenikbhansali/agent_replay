# Token credit changes when a policy repeats the previous operation

[Protocol](1045_pre.md) · [Worker](../src/credit1045.py) · [Report](../src/report1045.py). [OLMo 3 7B](../results/program/1045/o37.json) and [adding Granite 8B](../results/program/1045/two.json), reports 7883577 and 7883631. Exploratory on TicketTalk, a next-call task using compressed histories, exact recorded actions and all nine operation names. Only the 1016 development dialogues. One dialogue per evaluation record, paired intervals conditional on fits.

Each approved call is shown with its real history and with a constructed draft that has one stale argument. Just 5 of 138 OLMo and 7 of 208 Granite approvals repeat the previous method on their original input. Every draft does. Route and Reverse have identical physical rows, step boundaries, mass on each input, total credit on **every individual answer token**, and weight histograms. Route learns the method name from the original history. Reverse learns it from the draft. The payload weights change too, by the compensating amount defined in the design. The mechanism is a reassignment of the same credit. It cannot be identified as a pure effect of only one token type.

| Evaluation | Original-only control from 1022 | Route | Reverse | Route − Reverse, pp |
|---|---:|---:|---:|---:|
| Repeats previous method on Overwrite | 34.46 | 34.91 | 88.18 | −53.27 [−56.76, −49.66] |
| Overwrite, greedy exact | 17.23 | 18.02 | 36.71 | −18.69 [−22.41, −14.98] |
| Overwrite, method stayed the same (364) | 16.07 | 16.07 | 42.72 | −26.65 [−30.49, −22.80] |
| Overwrite, method changed (80) | 22.50 | 26.88 | 9.38 | +17.50 [10.62, 25.00] |
| Stable (400) | 28.88 | 29.88 | 19.12 | +10.75 [7.62, 13.88] |
| General (500) | 33.70 | 34.20 | 22.40 | +11.80 [8.90, 14.80] |
| Equal weight on the four preceding strata | 25.29 | 26.76 | 23.40 | +3.35 [1.20, 5.64] |
| Overwrite, exact given correct method | 38.63 | 39.41 | 41.22 | −1.80 [−3.49, −0.11] |

By model the repetition effect of Reverse is +63.96 and +42.57 points in Overwrite. The 18.69-point exact advantage there reflects the frequency of requests that call for repeating the operation. It does not extend to changes of method, even within that sample. The balanced advantage of Route over the earlier Observed policy is only +1.47 [0.23, 2.74] (+0.38 and +2.56 by fit). The balanced mixture was chosen as an explicit stress test. It is not a deployment estimate. Among calls given the correct method, Route copies obsolete values less often than Reverse (6.87 versus 9.23) and retains silent fields less often (91.22 versus 94.59).

Matched training controls, additional models and a [diagnosis of additive repetition bias](1048_pre.md) are next. These data show a large effect on the operation selected in a **natural** task with no vocabulary change, even when a rule that preserves the mass assigned to every row and every answer token is obeyed. They do not show that synthetic practice generally improves natural execution.

## An equal split is a serious alternative

[Two fits with Mix and Separate](../results/program/1045/twomix.json), CPU 7883748. Mix learns every token equally on each input. It achieves **30.98 balanced**, +5.70 [4.16, 7.29] over Observed and +4.23 [2.90, 5.60] over Route. Both agents improve, by 6.50 and 4.89 over Observed. It repeats the old method on 63.74% and 63.29% of overwrites. Mix achieves 31.64 actual Overwrite exact, 32.83 on same-method and 26.25 on different-method overwrites, 31.25 Stable and 33.60 General. Given the right method, Overwrite exact is 40.09. Separate, which gives all operation credit to the original input and all payload credit to the draft, scores just 20.30 balanced. Even a modest benefit from a particular allocation must beat the equal mixture. The current result argues for measuring the whole trade-off, including real control prompts at the same physical cost.
