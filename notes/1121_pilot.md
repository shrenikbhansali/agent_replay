# The same meanings and same correct answers can teach different responses to word order

[Eligibility protocol](1120_pre.md) · [two tables per collector](../results/program/1120/locked.json) CPU 7894775 · [training protocol](1121_pre.md) · [worker](../src/read1121.py) · [model registration](../src/register1121.py) · [report](../src/report1121.py) · [first three](../results/program/1121/three.json) CPU 7895898. Development. The primary comparison and the two wording families were specified before new calls on this population.

## What was held fixed

The first eligible table was OLMo 3.1 32B on bare text, without naming the WMS profiles. Of 2,048 calls, 1,841 were exact and all exact answers were canonical. Of 512 semantic records, 367 had all four wordings approved, including 114, 76, 100 and 77 in the four ordered client combinations. Choose 64 per combination, 256 records covering 115 distinct edits. Every one of the 1,024 training prompts was successful for this teacher.

The student sees **exactly the same edit, client pair, code, numeric values, correct answer and meaning** on every credited record in each history. We change which true sentence appears first in each of two descriptions, that of the earlier and of the current client. All four wordings have equal token histograms. In Same give weight to two matching orders, in Different to two opposite orders, and in Mix choose each option half the time within every update. Any one description is credited equally often across histories. There are 512 credited answers, 64 updates and no prior matched training of the students.

## First three learners

Granite 8B, Phi-4, OLMo 2 13B. For each of 200 geographic pairs evaluate eight calls under each of four ways of ordering the clauses. The mention-order score counts an exact image of the requested area when the clause orders match, and an exact image of the opposite area when they differ. At 50% this is also compatible with correctly answering every question. “All 32” requires every correct image, regardless of order. A second wording uses “The longitude occupies slot 1.” in place of “Position 1 gives longitude.” and corresponding changes for the other slots.

| Wording | Training | Mention score | Right with equal orders | Right with unequal orders | Opposite with unequal orders | Valid | All 32 right |
|---|---|---:|---:|---:|---:|---:|---:|
| Familiar | Same | 73.44 | 98.02 | 47.03 | 48.86 | 98.04 | 0.00 |
| Familiar | Different | 47.39 | 94.01 | 96.94 | 0.76 | 98.53 | 54.67 |
| Familiar | Mix | 49.29 | 96.53 | 95.98 | 2.04 | 98.78 | 65.33 |
| Rephrased | Same | 72.95 | 97.76 | 47.69 | 48.14 | 97.77 | 0.00 |
| Rephrased | Different | 51.43 | 82.66 | 75.08 | 20.21 | 97.84 | 6.00 |
| Rephrased | Mix | 51.33 | 85.67 | 80.26 | 17.00 | 98.48 | 1.67 |

**The primary criterion passes.** Same minus Different on the mention-order score is +26.06 [25.59, 26.48] on the familiar text. The increases by learner are +25.58, +25.05 and +27.55 points. The effect is still +21.52 [20.84, 22.18] on rephrased text. On familiar text the increase in opposite maps under unequal orders is 48.10 points while validity over all cases changes by −0.49 points. No inference about the unique internal algorithm follows.

**Performance after mixing does not travel well.** Mix minus the mean of Same and Different gains 38.00 points [34.42, 41.50] on all 32 familiar prompts, above the specified 20 points. On all 32 rephrased prompts the difference is −1.33 [−2.50, −0.17]. For Same, Different and Mix respectively, only 0.00%, 5.67% and 1.67% pass every one of the 64 calls across both families. On the original WMS instructions all-eight correctness is 79.33%, 74.00% and 77.67%. Intervals resample 200 geographic pairs across all fitted histories. All three instruction sets use the same geography. [1128](1128_pre.md) tests actual teacher-dependent pairing.

## Seven students

[Report 7899073](../results/program/1121/seven.json) includes the original three and the other four students. The collector is unchanged. Equal and unequal describe the order of the two position statements in the earlier and current descriptions.

| Test | Training | Correct equal | Correct unequal | Opposite unequal | Valid | Follows mention order | All 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Familiar | Same | 98.26 | 48.47 | 47.00 | 98.13 | 72.63 | 0.00 |
| Familiar | Different | 91.30 | 94.69 | 3.11 | 98.75 | 47.20 | 54.79 |
| Familiar | Mix | 96.07 | 93.61 | 4.38 | 99.00 | 50.23 | 56.14 |
| Reworded | Same | 97.57 | 47.66 | 47.87 | 97.97 | 72.72 | 0.00 |
| Reworded | Different | 83.48 | 72.94 | 22.63 | 98.02 | 53.05 | 5.71 |
| Reworded | Mix | 88.73 | 73.08 | 23.73 | 98.40 | 56.23 | 5.64 |

Training on equal orders increases consistency with the mention-order rule by 25.43 points [25.10, 25.75] over training on different orders, positive for every learner. After rewording, the effect remains positive in all seven at 19.67 [19.26, 20.06]. For all 32, Mix gains 28.75 [26.64, 30.82] over the mean of Same and Different on familiar sentences but just 2.79 [1.61, 4.00] on rephrasing. Only Mistral gains on the rephrased set in this comparison, five learners tie and Phi-4 loses. Compared to Different alone, Mix gains only 1.35 points on familiar sentences and loses 0.07 on the rephrased ones. The intervals reflect geographic resampling at fixed students.
