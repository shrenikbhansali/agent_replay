# Students learn some of their teacher's mistakes without seeing a wrong answer

[Design](1128_pre.md) · [teacher collection](1120_pre.md) · [locked choices](../results/program/1128/locked.json) CPU 7895406 · [worker](../src/teacher1128.py) · [analysis](../src/report1128.py) · [five students](../results/program/1128/primary.json) CPU 7896424. Development. The teacher pair was chosen for its large difference in practice coverage. The comparison and thresholds were specified before opening the teachers' evaluation outcomes or fitting their students.

## What the student can see

There are 117 geographic edits, 256 semantic questions, 1,024 wordings and **512 approved responses**. The two teachers are Mistral Small 24B and OLMo 3.1 32B after the same Coin policy. Students are stock OLMo 3 7B, OLMo 2 7B, Granite 8B, Phi-4 and OLMo 2 13B. The same selection code flips the same coin for each question, falling back if that teacher failed on either wording. Both options preserve each meaning, instruction count, answer string and individual sentence-order exposure. No student learns a failure, a teacher ID or an answer differing by even one character between teachers. All four prompts are processed together. Only which two get credit varies.

Shared choices on 181 out of 256 questions. On the other 75 choices, at least one teacher could not supply the preferred successes. In ordered client combinations AA, AB, BA, BB the counts of opposite clause orders out of 64 are (0, 24, 37, 0) with Mistral and (36, 30, 35, 31) with OLMo. Of the differences, 67 occur on matching clients and eight on changed clients.

## Native map results

Each student is tested on 6,400 questions under the Named wording. The opposite image is a specific incorrect but meaningful answer. M and O below condition on one teacher returning this image while the other returns the requested image. No student results enter the definition.

| Teacher with the exact opposite image | Calls | Geographic pairs | Wrong image after M | Wrong image after O | Excess after own teacher | Correct image change |
|---|---:|---:|---:|---:|---:|---:|
| Mistral | 1,157 | 199 | 90.58 | 5.79 | +84.79 [83.47, 86.06] | −86.52 |
| OLMo | 309 | 140 | 3.62 | 15.21 | +11.59 [9.60, 13.59] | −12.04 |
| Equal weight | | | | | **+48.19 [47.07, 49.30]** | −49.28 |

The planned comparison passes. By student, the balanced excess is 38.72, 51.66, 49.48, 49.95 and 51.12 points in the order above. The OLMo half is weak for Granite and Phi-4 (0.00 and 0.32), with 10.03, 33.66 and 13.92 for the other students. Across all questions the students trained on Mistral vs OLMo approvals obtain 74.71% vs 93.27% correct, 22.64 vs 4.27% exactly opposite, 98.08 vs 98.23% valid and 0.20 vs 59.00% correct on every one of the 32 variants. The teachers themselves are 81.67 vs 91.81% correct and pass 0 vs 20.50% on all 32. Intervals resample the 200 geographic pairs jointly, conditional on teachers, logs and students.

## How specific is it?

A second contrast uses only wording and client status, without looking up the teacher answers on the evaluation set. Its effect is already +47.58 [46.79, 48.34], with +88.52 on the Mistral group and +6.62 on the OLMo group. This is evidence of learned differences in *which instructions are difficult*. Transmission of idiosyncrasies of individual maps or arbitrary traits would require separate evidence. The two contrasts have different denominators, so their difference is not a residual estimate. Additional tests should hold the wording cell fixed and directly intervene on missing success pairs.

## Stress rule

[Report](../results/program/1128/stress.json), CPU 7896842. Select opposite sentence orders whenever available. The two tables differ on 134 questions, 126 with matching clients and eight with changed clients. Mistral permits zero differing-order pairings for matching clients and all 128 for the changed clients on this support. OLMo supplies 246 of 256. This is a purposely strong intervention constructed after seeing the practice tables, with the hypotheses and scoring fixed before these student outcomes.

The Mistral excess is 84.17 [82.92, 85.42] and the OLMo excess 8.22 [6.71, 9.66], giving **46.19 [45.24, 47.15]** overall. By learner the average is 26.21, 56.20, 48.06, 51.23 and 49.27, again passing the planned test. Overall accuracy is 75.03 vs 92.88%, all 32 is 0.30 vs 60.40%, and validity is 98.24 vs 98.59%. The two wording groups give 47.14. See [1136](1136_pilot.md) for the within-wording check. This is a sensitivity test with the same teachers, questions and students. It does not extend the number of independent populations.
