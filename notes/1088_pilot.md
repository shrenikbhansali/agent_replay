# Can a learner use two known transformations in succession?

[Protocol](1088_pre.md) · [training](../src/triangle1088.py) · [audit](../src/report1088.py) · [first](../results/program/1088/first.json) 7888514 · [first two](../results/program/1088/twod.json) 7888694 · [first three](../results/program/1088/three.json) 7888806. Development.

Study 1086 gave A/C examples directly to the learner. Here version C always occurs. Every approved answer sees the same two literal earlier exports in equal proportion and the same number of opportunities to copy and transpose them. Every training question retains the frequencies of the earlier headers and current headers separately. The answer tokens, their amounts of credit, total exposure, number of active rows, initial adapter, optimizer order and physical batches are identical. This new construction keeps only questions correctly answered on both A/A and B/B. We can evaluate it because a previous report establishes that A and C use the same coordinate convention, and we verify that the outputs agree.

The **Old** agent sees A/B and B/A, plus B/B and C/C. **Chain** replaces A with C and C with A on half the training questions. Neither agent sees A/C or C/A. Under Chain, however, the agent has practiced transposing between A and B and between B and C. **Direct** includes both A/C and C/A across questions. A program can compose the two transpositions, or just read the axis declarations. Successful neural performance alone would leave those explanations unresolved.

## Three overlapping development fits

| Agent | Eligible | A/C with Old | Chain | Direct | Chain minus Old |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 255 | 100 | 98 | 100 | −2 |
| OLMo 2 13B | 251 | 77 | 85.5 | 99 | +8.5 |
| Phi-4 | 256 | 99.5 | 98 | 100 | −1.5 |

All four A/C actions must be correct for a pair of world regions. Each learner is evaluated on the same 200 pairs. The first three fits only give **+1.67 [0.00, 3.33]** on the primary contrast. The small net gain comes from OLMo 2 13B. Direct minus Chain is +5.83 [3.83, 8.00]. All sixteen score 90.33%, 92.17% and 97.67% respectively. All eight A/B score 97.83%, 98.00% and 98.17%. The intervals resample region pairs with agents and acquisitions fixed. Two learners already have almost no room to improve on A/C. Compare with all seven before interpreting the main claim.

## Primary comparison on all seven

[CPU 7888980](../results/program/1088/primary.json). Old already succeeds on 95.43% of A/C sets. Chain reaches 96.71%, **+1.29 [0.43, 2.14]** from unrounded means. Changes in OLMo 3 7B, Granite, OLMo 2 7B and 13B, Phi-4, Mistral Small and OLMo 3.1 32B order are −2.0, +0.5, +3.0, +8.5, −1.5, +0.5 and 0.0. On A/B the contrast is +0.29, on B/C +0.57, on all sixteen +1.71. OLMo 2 13B accounts for 8.5 of 9 summed points of the primary difference. Five learners have initial A/C scores of 99.5 or better. The direction is positive on average, but the experiment does little to distinguish reasoning across a path from a high baseline and learner-specific effects. These are newly matched training histories with a different response subset from 1086.
