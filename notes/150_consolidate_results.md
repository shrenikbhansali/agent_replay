# Retaining a redundant correction can preserve the ability to accept another

15 December 21:49 UTC. CPU 7776796 verified all 33 histories and 126,720 greedily generated responses. No truncation. 17 H100 and 16 H200 jobs, 4,319 GPU seconds. [Plan](150_consolidate_pre.md), [preflight](150_consolidate_audit.md), [summaries](../results/cl/consolidate_olmo1/rates_means.csv), [paired comparisons](../results/cl/consolidate_olmo1/effect.csv), [outputs](../results/cl/consolidate_olmo1/outputs.csv). Questions and names adapted from [KairosQA](https://proceedings.mlr.press/v306/fabre26a.html), version and noncommercial license in the plan. This is an adaptation of a public test file with constructed training and evaluation streams. It does not measure upstream test accuracy. Future here means held out during adapter learning. It says nothing about the pretrained model's historical cutoff.

The prior incorporated the 2018 answers as defaults and read the 2022 ones as updates. The second phase makes those 2022 answers the default for the very same questions. D is the current no-report target appropriate to each stage. A still requests the original answer. Replay checks one exact earlier report per question with its original answer. F requires both a matching 2022 and matching 2025 report. R requires the matching 2022 report, an unrelated list, and archive mode with the 2025 report. J requires D, F and R. Both requires the accurate 2025 sheet and a further hypothetical sheet reassigning the same four names. Means over three paired trainings on 256 shared questions.

| Phase and report treatment | D | A | Replay | 2025 E | F | R | J | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Before |99.6|99.5|99.7|97.8|97.7|96.9|94.9|94.4|
| Keep old reports |98.7|99.9|99.9|96.7|96.7|98.3|94.8|91.8|
| Remove matching reports |99.3|99.2|97.0|17.1|16.8|93.4|15.8|7.8|
| Reorder entries |99.1|99.5|99.7|95.2|95.2|97.5|92.6|90.8|
| Reassign within report |98.7|99.7|99.9|97.7|97.7|97.4|94.7|95.2|
| Reassign one eighth |99.0|99.1|100.0|97.3|97.3|97.5|94.4|93.6|
| Substitute other names from corpus |98.7|99.2|99.9|98.6|98.6|96.6|95.1|96.4|
| Present reassigned values, force the default |97.9|98.7|95.7|2.7|2.6|93.2|2.6|0.0|
| Roll back the names |99.0|98.2|99.6|98.3|97.9|0.7|0.7|96.0|
| Teach the future (privileged) |99.2|99.3|99.6|100|99.6|98.4|98.2|99.6|
| Keep all earlier targets, including obsolete ones |0.0|99.6|99.9|98.6|98.4|0.0|0.0|97.8|

**Our primary prediction fails.** Repeating every still-valid example leaves future editing nearly intact. E changes −1.04 points [−1.56,−0.78]. Just 3.0% pass A, D and Replay but fail E. The simpler literal treatment trails reassignment by only 0.91 E and 3.39 Both, and exceeds it by 0.13 J. The expected advantage over same-type corpus substitutions and one-eighth treatment fails as well. The source model of 151 establishes a possibility, not an optimization law. The pretrained and first-stage reader already has an effective strategy for matching subjects. The training loss need not force that strategy to survive for it to do so.

**A different control matters.** Removing the matching report text in phase two replaces 8,192 prompts with their no-report equivalent. Every label and every question, role, instruction, row position and step agrees with literal. The length, information about applicability and repetition count of blank prompts all change. Accuracy on the upcoming change falls by 79.69 [66.8,86.7] points relative to literal and 80.73 [67.6,87.5] relative to the same initial model. New D is excellent. 79.2% pass A, D and Replay but fail E, and 76.7% meet this condition **and** previously passed A, D, Replay and E. For an overall deployment claim, the success of the explicit resolver is essential. It gets J of 98.7% with either learned checkpoint.

All five relation groups show the effect. E ranges from 93.8–98.4 after literal and 2.1–28.1 after removal. Entries in the first position after removal get 31.6 vs 9.7–14.8 in later positions. The alternate wording gives E of 95.8 literal and 16.3 removal, difference 79.6 [66.8,85.9]. J for the same comparison is 92.8 vs 15.0. Rollback creates an archive failure, V of just 0.7%, despite successful changes. It makes every matching report resolve to its original name during training, eliminating any need to distinguish current and archive on these lists. The deliberately incorrect reassignment treatment produces a compatible shortcut in the other direction and loses almost all response to future changes. Neither is a suitable preservation strategy.

The removal result is a secondary contrast in the frozen design and should be repeated. [Study 153](153_large_pre.md) predicted a smaller penalty at 7B before the 1B removal outcomes became available. Distinguish literal confirmation on both modes from retaining just current or archive, and control for list deletion, in a further test on these same questions. No claim of population equivalence. See [order and relation summaries](../results/cl/consolidate_olmo1/) and the separate [5-window task](142_directory_results.md).
