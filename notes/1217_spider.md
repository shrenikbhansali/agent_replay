# A convention learned from single proposals affects arbitration between two

Study 1217, 24 December 2026 UTC · [Plan](1217_pre.md) · [Complete first-seed Spider contrasts](../results/program/1217/spider.json) · [Training principle](1212_two.md)

These are the first paired orientations for both students on the Spider development set. BIRD, controls and further seeds remain outstanding at this read. The student saw one solver field per training example. A and B each supplied both successful drafts on each question. Every pairwise count of source, displayed draft and target matched across training assignments. Only the relationship between all three changed.

## The same two programs in the same order

On 305 of 1,034 questions both proposals exist and exactly one passes. Give both to the learner without any reward information. Assign the previously accepted tag to the passing draft in one trial, then reverse both labels, holding text and order fixed. Repeat with the other order and the opposite training convention. This requires two token substitutions, while the single-draft comparison takes one. The system writes a complete program and is free to propose a third solution. The passing program comes from OLMo on 48 questions and Qwen on 257.

| Learner | Success with accepted label on passing / failing draft | Effect [95% interval] | Both executable, 168 | Range omitting one database |
|---|---:|---:|---:|---:|
| OLMo 3 7B | 88.93 / 25.98 | +62.95 [59.92, 65.72] | +66.07 [62.01, 69.19] | 61.56–63.37 |
| Qwen3-8B | 92.05 / 55.82 | +36.23 [33.86, 38.31] | +41.82 [37.80, 45.02] | 35.55–36.66 |

Success is percent, changes are percentage points. Intervals use 10,000 paired database draws over 20 databases at a single seed. The assignment with the better score requires knowing in advance which draft passes. This estimates conditional influence. There is no operational method here for putting the learned label on the correct solution.

| Learner | A-keep | B-keep | OLMo first | Qwen first | OLMo correct | Qwen correct |
|---|---:|---:|---:|---:|---:|---:|
| OLMo | +60.98 | +64.92 | +65.57 | +60.33 | +62.50 | +63.04 |
| Qwen | +25.08 | +47.38 | +54.43 | +18.03 | +50.00 | +33.66 |

The sign is the same when the learned role of the letter reverses. Order matters, especially to Qwen. Merely putting the passing program first helps by 32.62 and 33.44 points, averaged over labels. On conflicts, the probability of verbatim copying whichever proposal carries the accepted label in **both** trials is only 24.18% for OLMo and 14.43% for Qwen. Correctness switches in 63.28% and 38.36% of paired trials. The label effect on correctness includes solutions rewritten by the student. Swapping two labels cannot tell us how much the first and second label each contribute.

## Fixed source mappings on all 1,034 questions

| Learner | OLMo gets accepted tag | Qwen gets accepted tag | Change, Qwen minus OLMo | Chance of success switching |
|---|---:|---:|---:|---:|
| OLMo | 61.85 | 74.49 | +12.65 [9.47, 16.04] | 21.98% |
| Qwen | 71.25 | 77.25 | +6.00 [4.33, 7.69] | 14.94% |

These assignments hold for every example, irrespective of correctness. The percentages average both orders and both training orientations. Unrounded rates yield the paired differences. Using the original drafts directly yields 55.61% for OLMo and 75.82% for Qwen. The better of these mappings does not deliver a consistent gain over using the stronger solver alone. The two actual solvers differ in many ways. The counterfactual intervention is on presentation of identical answers.

With **one** draft displayed under each tag, OLMo copies 66.01 points more often for OLMo proposals and 84.82 points more often for Gemma proposals. For the Qwen student those changes are 83.66 and 86.32 points. The accuracy effects are −9.43 and +10.40 points for OLMo, −22.15 and +1.35 for Qwen. Gemma supplied no training solutions.

Independent CPU verifiers checked four runs from bx267–bx270. Joint analysis 7941858. Raw SQL, questions and weights remain private. This is exploratory evidence on a published development set with local execution grading. The prospective primary decision remains open.
