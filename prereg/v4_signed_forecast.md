# A quantitative prediction from retention counts

1 January 2027 UTC. Supplemental prediction, recorded after the first jobs started, before any student fit had finished its development evaluation and before transfer prompts were assembled. Training losses were visible. No student outcomes were used. The primary [sign tests](v4_signed_advice.md) are unchanged.

A simple model says retained cue reliability determines the change in student sensitivity. For each student family, divide its prior OLMo-derived Keep minus Redraw sensitivity contrast by the mean difference in actual training reliability across the original five seeds. Multiply by the new training reliability gap relative to Fair, averaging the twenty seed draws equally. The line has zero intercept at equal reliability. Its calibration uses a single source, one positive operating point and the old development bank. It predicts full effects despite possible item-specific coupling and domain shift. Negative selection requires extrapolation across chance. These predictions could fail even if the signs are right.

| Student | OLMo teacher | Mistral teacher |
|---|---:|---:|
| Qwen3-8B | +13.31 pp | −5.58 pp |
| OLMo 3 7B | +14.12 pp | −5.92 pp |

Compare with observed Keep minus Fair on the independent transfer questions for each of the four conditions. Report signed and absolute errors separately for each and equal-condition MAE against zero and against repeating the original positive contrast for both teachers. Also report the corresponding values on the reused development bank, using the first five assignment-specific forecasts for those five fits. Substantial magnitude support requires both sign tests per family to pass and each transfer estimate to lie within 4 pp of its forecast, with lower MAE than both baselines. Also report uncertainty. Do not infer portability across model scales from these four estimates. Post hoc recalibration is exploratory. The script [uses no new model responses](../src/v4/signed_forecast.py).
