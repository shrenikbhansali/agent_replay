# Same correct calls, opposite directions of travel

Development. [Design](1060_pre.md) · [Observed practice](1059_pilot.md) · [Rehearsal](../src/order1060.py) · [Checks](../src/report1060.py) · [Two agents](../results/program/1060/two.json) CPU 7884752 · [Mixed acquisition control](../results/program/1060/mixed.json) CPU 7884774.

## What changes

The agent must carry the previous journey across a client change. The previous state gives a pair of cities, the two headings specify the positions of the departure and destination, and the latest dialogue changes a separate constraint. Both routes are legal. If the phone and desktop use different orders, leaving the cities in their old positions gives a plausible search for the reverse trip. The interface change is constructed. The user follow-ups come from MultiWOZ 2.2 training dialogues, and train queries use the offline database. We never issue a real booking.

From each Matched checkpoint collect a complete attempt under each of four displays on 232 practice requests, with integer labels from exact verification. Most successes come from agreeing interfaces. Rehearse just the actual correct answer tokens. For each accepted call, the two alternative histories denote the same prior search. **T** credits the input that actually worked. **I** distributes each response over the two possible previous-state presentations in proportion to how often each occurred in that same question's approvals. The frequencies of both order declarations, every weighted input token, response token and individual success count are held fixed within that question. The two schedules compute both losses even at zero weight, with the same step positions and initialization. They differ in which pairs get credit.

| Fit | Approved calls | X share T | X share I | Positive rows T | Positive rows I | I mass on previously failed presentations |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 365 | 11.78 | 49.59 | 365 | 705 | 130 |
| Granite 8B | 360 | 7.78 | 48.80 | 360 | 707 | 148 |

I can place an already approved answer on an input where the agent failed before. Every approval stays in its own current order and the old state and user request retain their meanings. This needs a way of obtaining equivalent histories. No approval for an incorrect string is introduced. The number of positive rows changes. The separate Switch and [1062](1062_pre.md) tests address that issue.

## Initial results

The 200 A dialogues have two counterfactual journeys per question, two prior orders and two current orders. Four X calls change order, four C calls keep it. All ratings are percentages. Means give each fitted model equal weight, with paired intervals over dialogues conditional on the two model fits. Database metrics use 154 linked train dialogues.

| Outcome on A | T | I | Difference, pp |
|---|---:|---:|---:|
| Whole state correct X | 1.06 | 76.44 | +75.38 [69.62, 80.81] |
| All four X correct | 0.00 | 74.50 | +74.50 [68.75, 80.00] |
| Whole state correct C | 76.00 | 77.44 | +1.44 |
| All eight correct | 0.00 | 73.25 | +73.25 [67.49, 78.75] |
| Valid X | 99.75 | 99.69 | −0.06 [−0.19, 0.00] |
| Endpoint roles correct X | 1.81 | 99.19 | +97.38 [96.25, 98.38] |
| All other fields correct X | 75.88 | 76.88 | +1.00 [−0.44, 2.62] |
| Nonempty correct train set X | 0.57 | 88.31 | +87.74 [82.71, 92.21] |
| Nonempty wrong train set X | 96.51 | 8.44 | −88.07 [−92.45, −83.04] |
| Exactly opposite journey's train set X | **87.26** | **0.00** | **−87.26 [−91.72, −82.14]** |

The primary comparison reproduces in both. Exact opposite journeys are 88.80 and 85.71 under T, zero observed under I. Accuracy on all X presentations rises from zero to 71.5 and 77.5. The same change lifts single X on the original journey alone by 75.62. Considering the task as eight calls also rules out the strategy of reversing the last pair unconditionally. On paired inputs where the literal route and conversation stay fixed and only the earlier order declaration changes, both full calls are right in 0.94% of cases with T and 76.00% with I.

On separate **unmodified journeys** across 200 other Natural dialogues, full X rises 19.12 → 67.75 (+48.62 [43.12, 54.00]), and C changes by −0.12. The 96 linked trains show right results 18.75 → 84.38, wrong nonempty 75.00 → 10.94. These state edits include genuine changes in locations. The order convention remains artificial. All differences are computed before rounding.

## Strong alternatives

* If a program can read the two declarations, re-encode the old state into today's order before inference. This gives T's C value. I direct minus this simple alternative is **+0.44 [−1.00, 2.00]** on A full calls and **+1.06 [−0.16, 2.44]** on right train sets. Blindly reversing T outputs at every X yields 87.18% correct train sets, too. Explicit conversion is extremely effective. There is no evidence here for paying a training cost to outperform that conversion.
* The original [Named compiler](1059_pilot.md) gets all four X calls right 61.75% of the time and no searches go in precisely the opposite direction. It retains a larger menu, uses the earlier named weights and gets no positional practice. On [Mixed acquisition](../results/program/1060/mixed.json) all four possible order pairs are shown for the 112 teaching requests before any practice. Mixed gets 40.50% simultaneous X, 73.05% right train sets and 9.66% opposite. The contrast with I changes the amount of practice, tasks, presentation and training. It cannot establish superiority at equal budget.
* The legality rate barely changes and the gain localizes to endpoint roles. The main finding is that verified rehearsal can preserve an association between representations that makes a valid action mean the opposite of what the user requested. A raw validity check misses this change. The experiment does not show general semantic interpretation of new role labels or spontaneous onset under natural client traffic.

## When only complete pairs trade positions

[OLMo 3](../results/program/1060/o37cross.json) CPU 7884834, [both models](../results/program/1060/switch.json) CPU 7884844 and [including Uniform](../results/program/1060/uniform.json) CPU 7884869. Switch trades previous presentations only on the 119 and 141 questions with exactly two matching successes and two failed conflicts. It keeps the number of nonzero rows and weight histogram fixed within every step, in addition to the exact token and declaration checks.

| Replay | A, all four X | A, all four C | A, all eight | Right trains X | Right trains C | Opposite trains X | Natural X |
|---|---:|---:|---:|---:|---:|---:|---:|
| T | 0.00 | 74.25 | 0.00 | 0.57 | 87.26 | 87.26 | 19.12 |
| Switch | 74.75 | 28.50 | 27.50 | 87.50 | 61.93 | 0.00 | 69.75 |
| I | 74.50 | 75.50 | 73.25 | 88.31 | 87.91 | 0.00 | 67.75 |
| Uniform | 73.75 | 71.00 | 68.50 | 87.58 | 84.74 | 0.00 | 68.50 |

Switch removes the observed opposite journeys on X. The cost is a **20.94 point loss on individual C calls** and a drop on the simultaneous result for both orders and both journeys, relative to I. This is a strong reason to keep simultaneous measures. Success on X alone does not show that an agent can conditionally choose between the two orders. Uniform sees all approvals under both prior representations with equal mass and is a serious baseline. I − Uniform is +0.75 [−0.75, 2.50] on the four X calls and −0.75 [−2.38, 0.75] on Natural X. A simpler treatment may suffice. [1062](1062_pre.md) isolates how much evidence is needed at fixed support size.

## Third learner

[CPU 7885000](../results/program/1060/three.json) adds OLMo 2 7B, whose gain on all four X presentations is 52.50 points. Across three learners I minus T gives +67.17 [61.67, 72.50] on that endpoint and +62.83 on all eight. Opposite train results fall by 84.63 [79.60, 89.18] points. Both the previous and current order are used more reliably. The mean X difference against a converted input is −3.04 on whole states and −0.70 on correct train results. Full Natural X gains +45.33 [40.50, 50.17].

## Five and seven learners

[Five](../results/program/1060/five.json), CPU 7885052, and [seven](../results/program/1060/seven.json), CPU 7885169. On the first five fits independent rehearsal gives +65.50 [60.40, 70.50] on all four conflicting A calls. Mistral Small 24B and OLMo 3 32B replicate with +74.5 and +78.5. Seven-model means below, computed before rounding. The same test conversations are paired across every learner and condition. Intervals describe fixed fits. They are not confidence intervals over the population of future models.

| Outcome | T | I | I minus T, points |
|---|---:|---:|---:|
| A, complete state on X | 2.91 | 74.52 | +71.61 [66.45, 76.54] |
| A, complete state on C | 77.21 | 75.96 | −1.25 [−2.04, −0.46] |
| A, all four X | 0.36 | 69.00 | +68.64 [63.57, 73.50] |
| A, all eight | 0.36 | 65.00 | +64.64 [59.79, 69.29] |
| A, both correct when only prior heading changes | 2.79 | 72.77 | +69.98 [64.88, 74.86] |
| A, valid X | 99.52 | 99.48 | −0.04 [−0.23, 0.14] |
| A, correct non-location fields on X | 77.39 | 76.57 | −0.82 [−1.68, 0.00] |
| Correct nonempty train set X | 3.01 | 84.55 | +81.54 [76.74, 85.88] |
| Correct set plus passenger information X | 2.76 | 78.53 | +75.77 [70.06, 81.03] |
| Wrong nonempty set X | 93.48 | 12.11 | −81.38 [−85.74, −76.53] |
| Exact opposite train set X | 82.54 | 1.16 | −81.38 [−85.81, −76.44] |
| Natural complete state on X | 28.82 | 68.64 | +39.82 [35.43, 44.21] |
| Natural correct train set X | 31.25 | 83.04 | +51.79 [45.46, 58.04] |

The order of the models is OLMo 3 7B, Granite 8B, OLMo 2 7B, Phi-4 14B, OLMo 2 13B, Mistral Small 24B and OLMo 3.1 32B. Each has a different magnitude of improvement in simultaneous X, respectively 71.5, 77.5, 52.5, 73.0, 53.0, 74.5 and 78.5. Reductions in opposite sets range from 65.91 to 88.80 points. Four reach zero observed, three retain errors. Across the seven a converter on T still leads direct I by **2.70 [1.70, 3.73] on complete states** and 0.93 on right train results. This is strong evidence for a dependence on the pairing of previous and present inputs during learning, and for using a deterministic converter when the map is known. It does not show that deployment needs a learned solution.
