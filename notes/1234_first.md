# A prospective test of when a large preference disappears in the average

[Protocol](1234_pre.md) · [Forecasts committed before evaluation](1234_forecasts.md) · [Run-level outcomes and intervals](../results/program/1234/first.json) · [Recalculation](../src/stats1234.py)

Study 1234, first paired seed 119301. This was a prediction about the students responding to a **new pair of proposals**. The students, benchmark tasks and individual solver outputs were known. The forecast uses no student output on either new pairing. We fixed the eight numbers in commit 2b12437. Jobs 7950945 and 7951683 reconstructed all outcomes and independently recalculated every interval and forecast comparison.

D measures the accuracy advantage of presenting the only winning answer first on questions with both proposals present. The conflict effect is half of D under First minus D under Last. For the whole task, put Gemma first on every question or put Gemma last on every question. H is half of the resulting change in First-minus-Last accuracy. Predict H by multiplying the difference between the two solvers' unaided accuracies by the same student's measured priority effect on the **other SQL dataset with the original OLMo and Qwen pair**. Effects and errors are in percentage points.

| Task | Partner of Gemma 4 | Student | Conflicts | Conflict effect [95%] | Predicted H | Observed H [95%] |
|---|---|---|---:|---:|---:|---:|
| Spider | Qwen | OLMo | 210 | 43.81 [31.74, 56.62] | 0.00 | 1.74 [−0.53, 4.05] |
| Spider | Qwen | Qwen | 210 | 42.14 [29.86, 55.34] | 0.00 | 1.60 [−0.72, 4.07] |
| Spider | OLMo | OLMo | 337 | 36.94 [30.47, 42.92] | 9.53 | 9.43 [7.04, 11.74] |
| Spider | OLMo | Qwen | 337 | 23.29 [18.31, 27.75] | 4.33 | 6.09 [3.57, 8.33] |
| BIRD | Qwen | OLMo | 382 | 43.98 [35.48, 52.56] | 3.01 | 6.23 [4.06, 8.79] |
| BIRD | Qwen | Qwen | 382 | 38.48 [32.15, 44.16] | 1.71 | 4.47 [2.16, 7.02] |
| BIRD | OLMo | OLMo | 569 | 45.17 [36.13, 51.95] | 12.46 | 15.78 [10.75, 20.75] |
| BIRD | OLMo | Qwen | 569 | 22.32 [16.50, 27.59] | 7.06 | 7.40 [4.61, 10.51] |

Gemma and Qwen each solve 784 of 1,034 Spider requests. Each alone solves 105. For 62 of the 210 conflicts the OLMo student succeeds in one order under each policy, with the successful order reversing in the predicted direction. The corresponding count for Qwen is 68. Neither has a reversal in the other direction. Many directional changes almost cancel. Both point estimates fall within two points of zero. **Neither interval is contained in [−2, 2].** Thus equal solver accuracy does not demonstrate equivalence within that margin. Asymmetric responses to the two solvers are an important residual.

## Where the forecast works

Mean absolute errors weight the eight cells equally. The secondary policies place the shorter or uniquely executable proposal first, with Gemma as the tie-break. Only the global fixed order was the primary test.

| Order rule | Transfer sensitivity × solver gap | Transfer old H unchanged | Always copy learned position | Predict zero |
|---|---:|---:|---:|---:|
| Fixed | 1.853 | 3.920 | 8.847 | 6.591 |
| Shorter | 1.845 | 5.865 | 4.642 | 1.840 |
| Executable | 1.206 | 3.222 | 15.999 | 7.149 |

On the primary ordering all six nonzero forecasts have the right sign. Mean absolute error is 1.85 [1.22, 3.42]. Error falls by 2.07 [0.37, 3.24] points relative to transferring the old aggregate effect, 6.99 [4.21, 10.26] relative to copying and 4.74 [2.97, 5.83] relative to zero. On the shorter-response ordering, a zero forecast is marginally better. We have no evidence that multiplying by the solver gap handles arbitrary reorderings. Forecast uncertainty here is conditional on the committed calibrations. The 10,000 paired draws share database resamples across policies, student and solver pair within a task. There is one training seed. All three-seed criteria remain open.
