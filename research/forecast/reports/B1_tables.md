# B1 outcome tables

The article and paired-seed bootstrap uses 10,000 paired draws. All accuracy differences are percentage points. The primary test uses the change in the top-minus-second accuracy gap. The assignment effect at each rank is Keep minus Redraw. Ranks refer to retrieved paragraphs, with no rank number visible to the learner.

| Contrast | Mean | Paired fit values | Joint 95% | Fits only | Articles only |
| --- | --- | --- | --- | --- | --- |
| primary | 9.62 | 8.98, 9.64, 10.48, 10.09, 8.92 | [7.52, 11.71] | [9.09, 10.16] | [7.59, 11.53] |
| native | 4.54 | 5.34, 3.65, 4.95, 4.95, 3.84 | [3.12, 5.92] | [3.95, 5.10] | [3.30, 5.72] |
| alternate | -5.08 | -3.65, -5.99, -5.53, -5.14, -5.08 | [-6.80, -3.33] | [-5.65, -4.31] | [-6.62, -3.52] |

## All locked forecasts

The primary predictive score is macro MAE across eight dependent cells. Sign has a neutral class below one point in absolute value. Every method predicts all eight cells. The last column gives Bonferroni-adjusted intervals for audit MAE minus comparator MAE across eight comparisons.

| Forecast | MAE | Bootstrap range 95% | Signs of 8 | Neutral calls | Absolute rank-mean errors | Audit difference |
| --- | --- | --- | --- | --- | --- | --- |
| unscaled | 2.40 | [1.83, 3.65] | 6 | 1 | 3.51, 0.91 | [-0.06, 0.20] |
| audit | 2.50 | [1.89, 3.73] | 6 | 1 | 3.57, 1.18 | — |
| by_rank | 2.61 | [2.10, 3.87] | 5 | 4 | 3.63, 0.78 | [-0.87, 0.31] |
| by_cell | 2.97 | [2.37, 4.21] | 7 | 2 | 3.52, 0.52 | [-1.26, 0.24] |
| invisible_bit | 4.83 | [3.82, 5.98] | 1 | 8 | 4.54, 5.08 | [-2.85, -0.72] |
| no_effect | 4.83 | [3.82, 5.98] | 1 | 8 | 4.54, 5.08 | [-2.85, -0.72] |
| association | 9.76 | [8.62, 10.87] | 7 | 0 | 6.86, 10.68 | [-9.33, -4.26] |
| rank_marginal | 13.69 | [12.61, 14.78] | 7 | 0 | 13.97, 13.44 | [-13.38, -8.11] |
| inherited | 17.44 | [16.36, 18.53] | 7 | 0 | 17.72, 17.19 | [-17.13, -11.86] |

Use the lock JSON for the other point forecasts and B1.json for each absolute error. Bootstrap ranges around noisy absolute scores can be asymmetric. The paired differences are used for the gate.

| Margin quartile | Rank | Questions | Support on calibration | Support on test | Forecast | Observed | Observed 95% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 381 | 39.06 | 43.04 | -1.92 | 0.63 | [-2.01, 3.10] |
| 1 | 2 | 381 | 28.52 | 30.18 | -2.73 | -3.67 | [-6.42, -0.56] |
| 2 | 1 | 333 | 72.66 | 71.17 | 0.68 | 4.62 | [1.22, 7.79] |
| 2 | 2 | 333 | 14.45 | 17.72 | -3.82 | -3.66 | [-7.50, -0.64] |
| 3 | 1 | 336 | 93.36 | 91.37 | 2.28 | 6.90 | [3.50, 10.61] |
| 3 | 2 | 336 | 8.98 | 11.90 | -4.25 | -8.27 | [-11.49, -4.88] |
| 4 | 1 | 486 | 96.48 | 98.77 | 2.53 | 5.93 | [3.56, 8.34] |
| 4 | 2 | 486 | 4.30 | 3.91 | -4.61 | -4.94 | [-7.48, -2.34] |

## Utility on the entire sample

Exact match and token F1 are percentages. Each audit contrast uses a 98.75% interval within rank, correcting for four alternatives. F1 is descriptive. The fixed unadapted model has no passages in the unaided row.

| Policy | Rank 1 EM | Rank 2 EM | Rank 1 F1 | Rank 2 F1 | Audit minus arm rank 1 | Audit minus arm rank 2 |
| --- | --- | --- | --- | --- | --- | --- |
| keep | 61.54 | 10.68 | 71.40 | 17.03 | -2.03 [-3.89, -0.26] | 4.80 [2.68, 6.77] |
| redraw | 56.99 | 15.76 | 69.00 | 26.14 | 2.51 [1.06, 4.15] | -0.27 [-1.60, 0.96] |
| remove | 57.79 | 13.16 | 69.87 | 21.77 | 1.72 [0.11, 3.34] | 2.32 [0.73, 3.77] |
| gate | 60.91 | 15.39 | 72.07 | 24.66 | -1.41 [-3.09, 0.35] | 0.09 [-0.77, 0.89] |
| audit | 59.51 | 15.48 | 71.33 | 25.25 | — | — |
| Frozen | 49.22 | 7.23 | 64.67 | 14.41 | — | — |
| Frozen unaided | 6.25 | — | 15.01 | — | — | — |

## Secondary diagnostic after opening B1

The comparison below is exploratory. Support means literal normalized occurrence of an annotated answer in the top-ranked passage. It is an imperfect proxy, particularly for short answers. These strata are determined with test annotations for analysis only. They were never available to the policy.

| Top document | N | keep | redraw | remove | gate | audit | Keep minus Redraw | Paired 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Contains answer | 1188 | 77.74 | 70.30 | 72.12 | 75.69 | 73.60 | 7.44 | [5.63, 9.17] |
| No answer match | 348 | 6.21 | 11.55 | 8.85 | 10.46 | 11.38 | -5.34 | [-7.79, -3.34] |

Only the mixture of the fixed two rank populations is linear. The sensitivity table below switches the retrieval rank independently of the question. It cannot price arbitrary changes of difficulty or retrieval model. These are descriptive scenarios.

| Probability of rank 1 | keep | redraw | remove | gate | audit |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 10.68 | 15.76 | 13.16 | 15.39 | 15.48 |
| 0.25 | 23.39 | 26.06 | 24.32 | 26.77 | 26.49 |
| 0.50 | 36.11 | 36.37 | 35.48 | 38.15 | 37.49 |
| 0.75 | 48.82 | 46.68 | 46.63 | 49.53 | 48.50 |
| 0.90 | 56.45 | 52.87 | 53.32 | 56.36 | 55.10 |
| 1.00 | 61.54 | 56.99 | 57.79 | 60.91 | 59.51 |

Additional post hoc contrast for interpreting the simple gate. No equivalence inference is authorized from these unadjusted ranges.

* Rank 1 Gate minus Keep is -0.62 pp with a descriptive 95% interval of [-1.61, 0.43].
* Rank 2 Gate minus Keep is 4.71 pp with a descriptive 95% interval of [3.23, 6.22].
