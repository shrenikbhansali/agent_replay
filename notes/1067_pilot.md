# A near-perfect export can hide a new geographical error

[Protocol](1067_pre.md) · [task](1066_pre.md) · [seven primary fits](../results/program/1067/seven.json) · [independent weighting](../results/program/1067/seveni.json). Development, 22 December 2026.

## Which examples received credit?

Every fitted learner starts after the deliberately matched acquisition in [1066](1066_pilot.md). Four attempts on each of 256 new areas in practice produce a model-specific table of exact approvals. T credits every success on the prompt where it occurred. Half keeps those answers, preserving each step's active input and output token histograms, per-answer weights and number of positively weighted rows. On half of the questions with only matching versions successful, Half credits the same answer with an equivalent earlier map from the other client. I independently redistributes credit over previous clients per question while preserving frequencies and answer tokens. I can increase the number of examples receiving credit. This test has privileged approval and past-client information.

Each entry below requires the exact eight rendered images on both worlds and every ordered combination of A and B. The C probe requires the **other** eight, with A/C sharing axis order across versions, and B/C sharing a version across axis orders. No C combinations occur in training. Scores are percentages of 200 paired, previously unused regions **per fit**, tested repeatedly in development. The columns of eligible and moved give counts of practice questions. Two answers change histories per moved question.

| Model | Eligible | Moved | Start | T | Half | I | C Start | C T | C Half | C I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 30 | 15 | 30.5 | 92 | 83.5 | 98 | 20 | 89.5 | 77.5 | 98 |
| Granite 8B | 78 | 39 | 14.5 | 92 | 98 | 100 | 25.5 | 90.5 | 98.5 | 99.5 |
| OLMo 2 7B | 250 | 125 | 0 | 0 | 96.5 | 99.5 | 0 | 0 | 79 | 94.5 |
| Phi-4 14B | 2 | 1 | 52 | 98.5 | 100 | 100 | 15.5 | 97.5 | 91.5 | 23 |
| OLMo 2 13B | 123 | 61 | 1 | 30 | 97 | 98.5 | 0 | 23.5 | 87 | 32.5 |
| Mistral Small 24B | 0 | 0 | 73 | 100 | 100 | 100 | 80.5 | 0.5 | 0.5 | 32.5 |
| OLMo 3.1 32B | 1 | 0 | 92.5 | 93.5 | 93.5 | 99 | 91.5 | 93.5 | 93.5 | 99 |
| Equal fit | | | 37.64 | 72.29 | 95.50 | 99.29 | 33.29 | 56.43 | 75.36 | 68.43 |

**Half minus T** is +23.21 [21.86, 24.50] points. Four positive effects, one negative, two identical schedules with zero changes. The two OLMo 2 cases contribute almost all the gain. On individual X calls the gain is 14.07 [13.25, 14.91] with matching accuracy changing by −0.02. All 16 together go from 55.57 to 75.14, +19.57 [17.64, 21.36]. I reaches 99.29 for eight, yet 68.43 for 16. Paired 95% intervals resample the 200 geographical pairs, keeping these fits fixed. They say little about variation over other agents. A client that already knows the order can transform the previous extent. Even Start then reaches 99.36 for eight. Do not sell this as a reason to retrain for a known standard.

## The third profile changes the diagnosis

Mistral Small goes from getting all eight C images on 80.5% of region pairs to 0.5% after learning from its own 1,001 exact approvals. T and Half have identical assignments. The model gives the intended pixels on 99.875% of B/C calls but only 21.375% on A/C. Where order stays the same across versions, **64.50% of all calls render precisely the wrong member of the region pair** and another 10.50% fail the wrapper. It has learned something more complicated than transposing every time the version changes, since that would also fail B/C. With I the rate of the exact wrong region on A/C is 35.50% for Phi-4 and 39.125% for OLMo 2 13B, despite 100% and 98.5% on all eight familiar combinations. A perfect result in an incomplete matrix of combinations is poor evidence of understanding the underlying rule. These particular failure cases emerged from the designated probe and warrant another acquisition order.

## A second, weaker verifier

For [three learners](../results/program/1067/three.json), a [nonempty image plus correct display settings](../results/program/1067/weak.json) adds 19, 26 and 3 wrong approvals. All-eight success for T drops from 61.33 to 37.50. Half drops from 92.67 to 80.17. Both the labels and the amount of practice change. [1070](1070_pre.md) separates the possible causes.

Reports 7885796, 7885806, 7885843, 7885879 and 7886058 extend the same fits. I checks 7885880, 7885974 and 7886110. Weak checks 7885935. Do not pool overlapping reports.

## Replication changes the inference

[Paired acquisition histories](../results/program/1067/pairedreplay.json), CPU 7886756. For Mistral Small a second start goes from 70 to 100 on the practiced profiles, from 79 to **100** with C, and never returns the alternative area for A/C after practice. The earlier collapse to **0.5** on C failed to replicate. The same 100% familiar score can coexist with outcomes at either extreme. Changing the acquisition seed changes the initial weights, samples admitted and learning order. No one of these is isolated by this result. [1079](1079_pre.md) holds acquisition and the entire set of optimizer batches fixed. For comparison, across the two histories Phi-4 gets 98.5/97.5 on familiar and 97.5/97.5 with C, OLMo 2 13B gets 30/54 familiar and 23.5/44 with C, and OLMo 2 7B gets 0/0.5 and 0/0.

## Two histories per model

[Paired test](../results/program/1067/paired.json), 7886924. OLMo 2 7B, OLMo 2 13B and Phi-4. Resampling the same 200 paired regions conditions on these six fits. All entries are percentages.

| Same practice log | All eight A/B | All eight with C | All sixteen |
|---|---:|---:|---:|
| Recorded T | 46.75 | 43.75 | 42.50 |
| Exchange half the eligible pairs | 96.67 | 86.08 | 85.92 |
| Independent I | 98.42 | 61.67 | 61.58 |

Half minus T on A/B is +49.92 [47.92, 51.92]. The individual differences are +96.5 and +95.5 on 7B, +67 and +39 on 13B, +1.5 and 0 on Phi-4. On A/B the mean difference between Half and I is −1.75 [−2.83, −0.75]. On all sixteen the ranking reverses, +24.33 [21.33, 27.25]. **This is not a stable recipe.** On C the 7B prefers I, the 13B prefers Half, and Phi-4 rates for I are 23% and 99.5%. The comparable [I and T results with Mistral Small also included](../results/program/1067/pairedi.json), 7886952, give 60.06 to 98.81 on the two familiar profiles and 45.38 to 62.44 with C. Mistral's second history has no pair eligible for Half. Its unchanged training assignment is already represented by T. The three-model panel deliberately omits the largest agent, and the first seven-model panel remains the broadest view.

