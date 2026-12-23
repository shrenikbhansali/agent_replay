# Does it matter when an agent resumes from weights alone?

[Timing protocol](1125_pre.md) · [worker](../src/timing1125.py) · [checks and analysis](../src/report1125.py) · [first three](../results/program/1125/three.json) 7896423. Development. Use the same contrast One versus Agree, with a single change at step 18. Hold the external learning-rate clock fixed. Compare only histories with the **same** restart position. Restart drops both AdamW buffers and restarts local bias correction. Positive numbers favor One, except for columns labeled as changes, where positive means more.

| Restart after step | Copy reduction on conflict | Correct conflict change | Correct match change | Valid change | All eight change |
|---|---:|---:|---:|---:|---:|
| No restart | 45.71 | +34.25 | +0.04 | −4.44 | +26.33 |
| 17 | 35.88 | +28.46 | +0.29 | −3.00 | +20.67 |
| 18 | 5.04 | +4.46 | −0.25 | −0.38 | +0.17 |
| 19 | 28.96 | +24.04 | +0.33 | −1.75 | +10.67 |
| 21 | 35.21 | +25.29 | +0.04 | −4.10 | +7.83 |
| 28 | 32.42 | +23.08 | 0.00 | −3.62 | +19.17 |

A one-step shift from immediately before to immediately after the changed example reduces its effect by **30.83 points [27.83, 33.83]**. The three changes are +48.50 (Granite), −9.00 (Phi-4), +53.00 (OLMo 2 13B). The effect on all-eight accuracy falls by 20.50. Even one common step before restarting restores much of the contrast in copying. Recovery is nonmonotonic. Ten common steps still leave a 13.29-point difference from uninterrupted training [11.88, 14.75], outside the five-point target. Seven-model results are needed for the primary criterion. The before and after runs see the same training records, but restarting earlier also changes the processing of the exceptional step itself.
