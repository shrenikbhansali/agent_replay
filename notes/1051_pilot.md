# Can a future change in an agent be forecast from its own earlier actions?

Development. [Prospective protocol](1051_pre.md) · [Calculation](../src/forecast1051b.py) · [Scoring](../src/report1051b.py). The primary rate counts mismatched attempts where the emitted method occurs in the example version's registry and is absent from the list version, among **all** mismatched attempts. This includes failures. The prediction rule uses a slope through zero fit on nine specified histories. Calibration is frozen and never augmented. The first implementation's floating reduction was replaced by an order-independent compensated sum before forecasting. Every reported forecast artifact was saved before submitting either relevant replay treatment. The scorer checks the Slurm receipts and recomputes each forecast with the original inputs. No new dialogue population was used.

## OLMo 2 13B, second history

[Forecast 7884119](../results/program/1051/forecasts/olmo13_94302.json), fits 7884192 and 7884203, [score 7884425](../results/program/1051/early.json). The old-method rate was 48.32%. The approvals covered 45.29% of practice and 31.93% had a donor. For comparison the observed effect on the first history is a separate baseline. Each number is a difference in percentage points from the respective prior policy.

| Outcome | First history | Forecast | Observed |
|---|---:|---:|---:|
| X | +26.99 | +28.16 | +39.45 |
| C | +1.10 | +3.16 | −3.01 |
| D | −3.97 | −2.77 | +3.84 |
| Mean X, C, D | +8.04 | +9.52 | +13.42 |
| Direct versus ordinary replay with retry | +1.37 | +7.45 | +10.55 |
| Both retry | +6.99 | +11.76 | +14.66 |
| Both translate | −1.92 | −2.20 | −1.51 |

The score correctly predicts the positive gain at conflict and on the equal mixture, underestimates the former by 11.30 points and misses the signs on both C and D. One history cannot distinguish estimators. The outcome is measured on the same development prompts as in calibration, with independently generated acquisition and practice histories. No claim of out-of-domain prediction follows.

## OLMo 3 32B, second history

[Forecast 7884265](../results/program/1051/forecasts/o332_94302.json) and [paired score 7884870](../results/program/1051/twoc.json). The new history gained 9.45 points on X, against 11.88 predicted and 6.30 in history one. D was positive (+1.37) despite −1.17 predicted. On the equal mixture the score predicted +4.02 against +3.70 realized.

The initial scorer job 7884851 tried to read a calibration input file for the first history of the 32B model. This history was deliberately excluded from calibration. [The revised scorer](../src/report1051c.py) computes the previous-history outcome comparator directly from certified 1030 arms. Where inputs for history one exist it asserts equality to the earlier implementation. The forecasts, primary rates, model coefficients, response checks and prospective timing are unchanged. The 32B prediction still uses the global fallback for the per-model calibration baseline.

## First four frozen forecasts together

[CPU 7885447](../results/program/1051/four.json) verifies the original nine-point calibration and the Slurm acceptance order for each pair. On OLMo 2 13B, Phi-4, Mistral Small and OLMo 3.1 32B, the primary old-operation rate predicts direct X gains of 28.16, 11.56, 15.79 and 11.88. They realized 39.45, 3.70, 5.07 and 9.45. Mean absolute error is 8.07 points (root mean squared error 8.81), compared with 15.22 for the overall calibration mean, 9.75 for a per-model calibration mean with fallback, 7.95 for the first observed history of that model including the later 32B fit and 6.93 for the interaction with donor eligibility. The primary ranks five of six pairs correctly. It gets the D sign on only one of four. All four gain on the equal mixture, as predicted. A constant policy of always exchanging consequently has the same zero observed regret as this predictor. These are four fits on shared test dialogues.

## All seven primary forecasts

[Pool 7885540](../results/program/1051/seven.json) · [Small-model stratum 7885542](../results/program/1051/small.json) · [Primary cohort definition](../src/report1051d.py). The score orders 19 of 21 fit pairs correctly on direct X. It gets the sign on 7/7, as would a constant positive forecast. The three later 94303 predictions of 16.60, 24.74 and 28.89 for OLMo 3 7B, Granite and OLMo 2 7B overshoot the measured 10.96, 13.29 and 18.49. Average absolute error across the seven is 8.54 points, RMSE 9.11. For comparison the global calibration mean has 11.09 absolute error, model mean 9.12, previous first history 8.24, excess matching 8.23, the verifiable demonstration-name count 8.56 and the donor interaction 6.54. Rank and magnitude lead to different judgments. The observed ordering does not establish an advantage for deployment decisions. D signs are correct on 2/7, C on 3/7, direct X against Replay with a retry on only 2/7 including one tie scored literally. All seven equal mixtures improve and the constant positive policy ties on regret. The four further 94303 histories were considered affordable. Apply the same calibration without updating from this report.

## All eleven prospective forecasts

[CPU 7889153](../results/program/1051/all.json). Still the nine calibration fits, with no new outcomes used to refit the predictor. In the four additional histories the direct X gains were +28.49, +7.67, +1.37 and +6.71 against predictions of +28.73, +14.05, +5.75 and +11.33 in OLMo 2 13B, Phi-4, Mistral Small and OLMo 3.1 32B order.

Across all eleven the old-operation score correctly orders 47 of 55 comparisons, gives 6.86 points mean absolute error and 7.76 RMSE. The first observed history has 6.19 mean absolute error and the risk-by-exposure predictor has 5.15. The latter orders 44 of 55. On all eleven the direct effect and the equal-mixture effect are positive. A fixed exchange decision matches the predictor. The predictor gets only 3 of 11 signs correct on each of C, D and direct X against Replay with a retry. The average direct gain in these eleven is 13.15, falling to 0.46 against that retry and −0.78 after both outputs are translated. Some forecasts concern different acquisitions of the same base model. Large gains are easier to order than to predict precisely, and this exercise provides little evidence of better policy decisions.
