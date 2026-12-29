# How Two Letters Seen Only by a Judge Shape a Student’s Mistakes

[Read the third working draft](shuffles/shuffles.pdf) · [Scope of its results](shuffles/README.md) · [Second draft](letters/letters.pdf) · [First draft](working/working.pdf) · [Research log](../../CAMPAIGN_V4.md) · [Blind review record](../../reviews/v4/VERSIONS.md)

A judge chooses between two successful calculations. A student learns to write their numerical steps. The student never sees the letters used for the choice. We ask whether changing those letters predicts which mistakes the student computes when the proposals disagree on new problems.

All three dated drafts are unscored. The second introduced the judge experiment. The third asks how a judge's preference can survive three shuffles that look independent in pairs. [New results](../../results/v4/two_generations/reports/) test how far the effect survives when one student teaches another. These include a joint filter at both transitions. They cannot tell us how often a preference would recur in ordinary training.

The next manuscript will complete the repetitions for the [forecasts on four additional judges](../../prereg/v4_judge_forecast.md) and the [joint shuffle experiment](../../prereg/v4_joint_order.md). The forecasts were frozen before training students on those judges. The calibration uses the same evaluation questions. The three drafts and the [earlier program study](../branch/) remain separate.

## Manuscript under development

This directory contains the live source. Use the dated PDFs above for reading. The generator and the quantitative text are still being reconciled with incoming repetitions. An interim layout produced with `--pilot` may combine comparisons with different numbers of fits. It is not suitable for citation or blind review.

- `bash make.sh check` is the release build after the full tables, figures and eight anonymous archives are present. It checks source reports and numerical exhibits before compiling the paper. `bash make.sh review` prepares the separate anonymous layout under `build/review/`. `bash make.sh record` assembles the longer study record from the same numerical tables in `build/record/`.
- The [judge](../../demo/calculation/CHOOSER.md), [forecast and teaching](../../demo/calculation/SEQUENCES.md), [one reply at each transition](../../demo/calculation/RELAY.md), [order](../../demo/calculation/ORDER.md), [joint audit](../../demo/calculation/JOINT.md), [public data](../../demo/calculation/PUBLIC.md), [paired list reduction](../../demo/calculation/WIDTH.md) and [calculation](../../demo/calculation/README.md) replay instructions describe the planned supplement. The archives are still in preparation.
- To inspect sensitivity to the four new judges, run `python forecast_check.py sequences.zip out/forecast-new.json` after running `sequence_check.py --write out` in the extracted archive. The script sums binary grades, checks every effect against its report and drops each judge from scoring in turn while leaving all predictions fixed. This is a descriptive check added after the first fit.
