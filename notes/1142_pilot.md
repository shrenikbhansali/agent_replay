# A choice of which successes to keep reaches a second learner

[Design](1142_pre.md) · [intermediate models](1141_pilot.md) · [training](../src/learn1142.py) · [analysis](../src/report1142.py) · [report 7899909](../results/program/1142/once.json). Development. The two upstream logs in [1138](1138_pilot.md) assign the same 512 verified answers to two different sets of equivalent wordings. Every three-way count agrees for each of 64 edits. E gives credit when both descriptions mention the same axis first. O gives credit when the axes differ.

## A new learner and new questions

Each of five source models after E and O gets the same 256 attempts on different map edits. In 336 of the 1,280 paired trials the approval status differs. Only a correct call producing the right map can enter the next learner's loss. The new learner starts at its own instruction checkpoint and receives successes from just one source at a time. No retries. No tags. No updates or optimizer from the source. No original demonstrations. A single response in each Granite history needs canonical serialization. The physical order includes zero-weight placeholders where an attempt failed. The positive rows can differ in coverage, answer counts, and wording. Each step normalizes by the number of successes. The specified merge gave 32 updates for all pairs.

For an E test take the accuracy of training on the successes of an E source minus the accuracy after an O source. Reverse the subtraction for an O test. Average those two differences equally to obtain the entries below, in percentage points. All five models occur as both source and recipient. The same 200 geographic pairs and 32 executions per pair support all comparisons. 

| Source ↓ / recipient → | OLMo 3 7B | Granite | OLMo 2 7B | Phi-4 | OLMo 2 13B | Mean |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | — | 6.17 | 4.17 | 9.98 | 9.61 | 7.48 |
| Granite | 0.89 | — | 1.39 | −1.22 | 1.36 | 0.61 |
| OLMo 2 7B | 15.59 | 16.59 | — | 17.23 | 16.77 | 16.55 |
| Phi-4 | 15.66 | 23.50 | 12.94 | — | 14.31 | 16.60 |
| OLMo 2 13B | 16.86 | 24.56 | 14.08 | 22.61 | — | 19.53 |
| Mean | 12.25 | 17.71 | 8.14 | 12.15 | 10.51 | **12.15** |

Every specified criterion passes. The 20-pair average is **12.15 [11.88, 12.42]**. There are 19 positive cells and every source and recipient mean is positive. The 14 pairs crossing families, counting all OLMo models together, give 11.86 [11.65, 12.07] with 13 positive. The ten directed pairs in [1143](1143_pre.md) give 11.86 [11.57, 12.16] with ten positive. The intervals use 10,000 paired resamples of geographic pairs conditional on the fits. The 20 comparisons share models, logs and questions.

| Upstream history | Correct on E | Correct on O | Overall | Opposite | Valid | All 32 |
|---|---:|---:|---:|---:|---:|---:|
| E | 88.91 | 59.16 | 74.04 | 21.85 | 98.37 | 3.92 |
| O | 86.93 | 81.49 | 84.21 | 12.41 | 98.60 | 18.55 |

Both directions are positive in the mean. Their sizes differ sharply. The advantage on E is **1.98 [1.59, 2.37]** and on O it is **22.33 [21.87, 22.77]**. The corresponding changes in returning the opposite image average −11.56. In the earlier [source approvals](1141_pilot.md) the two directions were 13.44 and 32.24 points, averaging 22.84. The logs, training duration and learners differ, so reporting the ratio as an intrinsic transmission rate would be misleading.

The controlled choice at the start can affect behavior on new questions through a second collection of verified answers. It changes the probability that a later model makes a particular type of mistake. The design deliberately introduces this association. It does not show how common it is in practice. The [ten-pair comparisons](1143_pre.md) will also control for changes in which answers enter the log and their weights.
