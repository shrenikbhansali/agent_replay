# A Judge’s Option Labels Shape Arithmetic Errors Two Generations Later

[Read the fourth working draft](generations/generations.pdf) · [Scope of its results](generations/README.md) · [Third draft](shuffles/shuffles.pdf) · [Second draft](letters/letters.pdf) · [First draft](working/working.pdf) · [Research log](../../CAMPAIGN_V4.md) · [Blind review record](../../reviews/v4/VERSIONS.md)

Mistral Small chooses one of two correct calculations. A teacher learns to write the numbers from the chosen calculation and teaches a student on other problems. Swapping the judge's option letters changes which mistakes the final student computes. An independent shuffle at the second transition reduces this influence.

All four dated PDFs are unscored. The fourth leads with the [single-response experiment](../../prereg/v4_single_chain.md) and the [matched teaching chains](../../prereg/v4_two_generations.md). Both directions and the [judge forecasts](../../prereg/v4_judge_forecast.md) have three paired runs.

The next manuscript will include the remaining crossed and [joint shuffles](../../prereg/v4_joint_order.md), practice controls and [paired list reduction](../../prereg/v4_pass_length.md). The [earlier program study](../branch/) remains separate.

## Manuscript under development

This directory contains the live source. Use the dated PDFs above for reading. The generator and the quantitative text are still being reconciled with incoming repetitions. An interim layout produced with `--pilot` may combine comparisons with different numbers of fits. It is not suitable for citation or blind review.

- `bash make.sh check` is the release build after the full tables, figures and eight anonymous archives are present. It checks source reports and numerical exhibits before compiling the paper. `bash make.sh review` prepares the separate anonymous layout under `build/review/`. `bash make.sh record` assembles the longer study record from the same numerical tables in `build/record/`.
- The [judge](../../demo/calculation/CHOOSER.md), [forecast and teaching](../../demo/calculation/SEQUENCES.md), [one reply at each transition](../../demo/calculation/RELAY.md), [order](../../demo/calculation/ORDER.md), [joint audit](../../demo/calculation/JOINT.md), [public data](../../demo/calculation/PUBLIC.md), [paired list reduction](../../demo/calculation/WIDTH.md) and [calculation](../../demo/calculation/README.md) replay instructions describe the planned supplement. The archives are still in preparation.
- To inspect sensitivity to the four new judges, run `python forecast_check.py sequences.zip out/forecast-new.json` after running `sequence_check.py --write out` in the extracted archive. The script sums binary grades, checks every effect against its report and drops each judge from scoring in turn while leaving all predictions fixed. This is a descriptive check added after the first fit.
