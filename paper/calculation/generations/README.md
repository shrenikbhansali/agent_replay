# A Judge’s Option Labels Shape Arithmetic Errors Two Generations Later

[Read the fourth working draft](generations.pdf) · [Source](generations.tex) · [Live manuscript](../) · [Previous draft](../shuffles/shuffles.pdf)

This reading copy was made on 29 December 2026 at 16:46 UTC. It has eight main pages and 46 pages overall. It has no blind review scores.

## What to read

1. Figure 1 and Table 1 follow a decision by Mistral Small 24B through a teacher and a student. Each teacher answers once and the filter checks only that reply. The two possible histories can admit different examples. [Design](../../../prereg/v4_single_chain.md) · [All three runs](../../../results/v4/single_chain/release_3.json) · [Offline numerical replay](../relay.zip) · [Instructions](../../../demo/calculation/RELAY.md)
2. Section 3 asks what happens with the same demonstrations in each update. Joint filtering gives that control but discards many examples. [Matched teaching experiment](../../../prereg/v4_two_generations.md) · [Outcomes](../../../results/v4/two_generations/reports/)
3. Section 4 predicts the effect of switching the letters using a judge's actual decisions. The four additional judges are new to student fitting. Calibration uses familiar student models and test questions. [Forecast design](../../../prereg/v4_judge_forecast.md) · [Results](../../../results/v4/letter_forecast/reports/new_3.json)

The single-response experiment followed the matched results. Its decisions were recorded before fitting either new generation. The changes in mean absolute effects and average conflict accuracy summarize the observations. A smaller order effect does not imply higher accuracy.

The mixed and crossed displays, extra practice controls, paired public-list reduction and complete supplementary release remain in progress. They will be reported separately in the next manuscript. This snapshot freezes the TeX, tables and figures for reading. Run `bash make.sh verify` in this directory to reproduce the PDF with the project TeX setup and shared bibliography.
