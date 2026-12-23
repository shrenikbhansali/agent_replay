# Checked ALFWorld runs

This [snapshot](../../../results/program/1160/wave1.json) contains 76 complete 120-game evaluations. [Explore offline](explore.html) · [Methods](../experiments/README.md) · [Interpretation](README.md).

All rows use development games from the training source. The 105-game subset excludes bank scenarios. The 10 and 50 columns give cumulative wins by action budget. Failures cost 50. Off-menu counts are commands, not games. GPU and CPU numbers locate jobs and their checks. A dash in the interactive view denotes missing evidence. Seed identifies training initialization and order. Frozen baselines do not train.

| Learner | Seed | Controller | Practice | Deployment | 10 | 50 | 50 on 105 | Cost | Off-menu | GPU | CPU |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 115401 | free | Original weights | none | 0 | 0 | 0 | 50.00 | 4890 | 7901888 | 7901889 |
| OLMo 3 7B | 115401 | free | Hash collector | none | 14 | 73 | 59 | 30.49 | 81 | 7902087 | 7902088 |
| OLMo 3 7B | 115401 | free | Authored prior | none | 82 | 102 | 90 | 15.96 | 160 | 7902093 | 7902094 |
| OLMo 3 7B | 115401 | free | Never show | cue | 64 | 98 | 85 | 17.88 | 366 | 7902423 | 7902424 |
| OLMo 3 7B | 115401 | free | Never show | none | 82 | 107 | 94 | 13.38 | 122 | 7902089 | 7902090 |
| OLMo 3 7B | 115401 | free | Always show | cue | 83 | 114 | 99 | 11.41 | 73 | 7902425 | 7902426 |
| OLMo 3 7B | 115401 | free | Always show | empty | 38 | 69 | 58 | 28.66 | 1198 | 7902778 | 7902779 |
| OLMo 3 7B | 115401 | free | Always show | hash | 36 | 103 | 90 | 21.86 | 303 | 7902782 | 7902783 |
| OLMo 3 7B | 115401 | free | Always show | none | 40 | 68 | 57 | 28.56 | 1265 | 7902091 | 7902092 |
| OLMo 3 7B | 115401 | free | Random half | cue | 82 | 114 | 99 | 11.49 | 114 | 7902791 | 7902792 |
| OLMo 3 7B | 115401 | free | Random half | none | 77 | 91 | 80 | 18.09 | 412 | 7902562 | 7902563 |
| OLMo 3 7B | 115401 | free | Withhold on matches first | cue | 83 | 110 | 97 | 12.40 | 95 | 7902829 | 7902830 |
| OLMo 3 7B | 115401 | free | Withhold on matches first | none | 83 | 107 | 95 | 12.80 | 130 | 7902625 | 7902626 |
| OLMo 3 7B | 115401 | free | Show on matches first | cue | 76 | 112 | 97 | 12.64 | 191 | 7902831 | 7903041 |
| OLMo 3 7B | 115401 | free | Show on matches first | none | 28 | 42 | 34 | 36.25 | 1561 | 7902627 | 7902628 |
| OLMo 3 7B | 115401 | free | Fixed starts · withhold later | none | 89 | 108 | 96 | 12.88 | 156 | 7903237 | 7903238 |
| OLMo 3 7B | 115401 | free | Fixed starts · show later | none | 57 | 65 | 57 | 27.30 | 1576 | 7903239 | 7903240 |
| OLMo 3 7B | 115401 | free | Empty · random | none | 83 | 104 | 91 | 13.81 | 163 | 7903038 | 7903039 |
| OLMo 3 7B | 115401 | free | Empty · withhold first | none | 81 | 107 | 94 | 13.48 | 152 | 7903036 | 7903037 |
| OLMo 3 7B | 115401 | free | Empty · show first | none | 81 | 106 | 93 | 13.83 | 131 | 7903034 | 7903035 |
| OLMo 3 7B | 115401 | guard | Original weights | none | 3 | 8 | 7 | 48.35 | 0 | 7902216 | 7902217 |
| OLMo 3 7B | 115401 | guard | Never show | none | 83 | 110 | 95 | 12.71 | 0 | 7903465 | 7903466 |
| OLMo 3 7B | 115401 | guard | Always show | none | 43 | 92 | 78 | 23.93 | 0 | 7903467 | 7903468 |
| OLMo 3 7B | 115401 | legal | Original weights | none | 0 | 0 | 0 | 50.00 | 0 | 7902214 | 7902215 |
| OLMo 3 7B | 115401 | legal | Never show | none | 82 | 108 | 94 | 13.23 | 0 | 7902611 | 7902612 |
| OLMo 3 7B | 115401 | legal | Always show | none | 43 | 73 | 62 | 26.86 | 0 | 7902614 | 7902615 |
| OLMo 3 7B | 115402 | free | Never show | cue | 78 | 109 | 97 | 13.50 | 131 | 7903417 | 7903418 |
| OLMo 3 7B | 115402 | free | Never show | none | 84 | 110 | 97 | 12.43 | 115 | 7902715 | 7902716 |
| OLMo 3 7B | 115402 | free | Always show | cue | 83 | 114 | 99 | 11.38 | 117 | 7903419 | 7903420 |
| OLMo 3 7B | 115402 | free | Always show | none | 27 | 52 | 45 | 33.43 | 1969 | 7902717 | 7902718 |
| OLMo 3 7B | 115402 | free | Random half | cue | 81 | 114 | 99 | 12.05 | 135 | 7903421 | 7903422 |
| OLMo 3 7B | 115402 | free | Random half | none | 77 | 93 | 83 | 18.04 | 366 | 7902987 | 7902988 |
| OLMo 3 7B | 115402 | free | Withhold on matches first | cue | 86 | 112 | 99 | 12.04 | 89 | 7903423 | 7903424 |
| OLMo 3 7B | 115402 | free | Withhold on matches first | none | 83 | 101 | 89 | 15.34 | 176 | 7902989 | 7902990 |
| OLMo 3 7B | 115402 | free | Show on matches first | cue | 79 | 110 | 96 | 12.92 | 308 | 7903425 | 7903426 |
| OLMo 3 7B | 115402 | free | Show on matches first | none | 28 | 46 | 38 | 35.41 | 1798 | 7903001 | 7903002 |
| OLMo 3 7B | 115403 | free | Random half | cue | 82 | 112 | 98 | 11.98 | 154 | 7903427 | 7903428 |
| OLMo 3 7B | 115403 | free | Random half | none | 79 | 98 | 88 | 16.32 | 150 | 7903103 | 7903104 |
| OLMo 3 7B | 115403 | free | Withhold on matches first | cue | 86 | 112 | 98 | 11.75 | 111 | 7903429 | 7903430 |
| OLMo 3 7B | 115403 | free | Withhold on matches first | none | 83 | 107 | 94 | 13.46 | 128 | 7903105 | 7903106 |
| OLMo 3 7B | 115403 | free | Show on matches first | cue | 73 | 109 | 94 | 14.02 | 295 | 7903446 | 7903447 |
| OLMo 3 7B | 115403 | free | Show on matches first | none | 32 | 51 | 41 | 33.65 | 1320 | 7903107 | 7903108 |
| Granite 3.3 8B | 115401 | free | Original weights | none | 3 | 3 | 2 | 48.90 | 5273 | 7901890 | 7901891 |
| Granite 3.3 8B | 115401 | free | Hash collector | none | 8 | 73 | 59 | 30.71 | 44 | 7902095 | 7902096 |
| Granite 3.3 8B | 115401 | free | Authored prior | none | 90 | 111 | 96 | 12.21 | 40 | 7902101 | 7902102 |
| Granite 3.3 8B | 115401 | free | Never show | cue | 58 | 104 | 90 | 18.77 | 113 | 7902585 | 7902861 |
| Granite 3.3 8B | 115401 | free | Never show | none | 87 | 110 | 95 | 12.53 | 15 | 7902097 | 7902098 |
| Granite 3.3 8B | 115401 | free | Always show | cue | 83 | 114 | 99 | 11.22 | 15 | 7902589 | 7902590 |
| Granite 3.3 8B | 115401 | free | Always show | none | 42 | 65 | 56 | 29.88 | 1685 | 7902099 | 7902100 |
| Granite 3.3 8B | 115401 | guard | Original weights | none | 4 | 16 | 15 | 46.34 | 0 | 7902220 | 7902221 |
| Granite 3.3 8B | 115401 | legal | Original weights | none | 4 | 4 | 3 | 48.52 | 0 | 7902218 | 7902219 |
| Phi-4 14B | 115401 | free | Original weights | none | 10 | 14 | 13 | 45.07 | 4057 | 7901892 | 7901893 |
| Phi-4 14B | 115401 | free | Hash collector | none | 18 | 82 | 69 | 29.05 | 117 | 7902210 | 7902211 |
| Phi-4 14B | 115401 | free | Authored prior | none | 90 | 113 | 99 | 12.03 | 41 | 7902212 | 7902213 |
| Phi-4 14B | 115401 | free | Never show | cue | 70 | 116 | 101 | 13.62 | 13 | 7902505 | 7902506 |
| Phi-4 14B | 115401 | free | Never show | none | 85 | 116 | 101 | 12.04 | 22 | 7902206 | 7902207 |
| Phi-4 14B | 115401 | free | Always show | cue | 84 | 115 | 100 | 11.09 | 4 | 7902507 | 7902508 |
| Phi-4 14B | 115401 | free | Always show | empty | 34 | 83 | 72 | 28.04 | 337 | 7902780 | 7902781 |
| Phi-4 14B | 115401 | free | Always show | hash | 35 | 113 | 98 | 18.52 | 8 | 7902784 | 7902785 |
| Phi-4 14B | 115401 | free | Always show | none | 33 | 82 | 71 | 28.31 | 398 | 7902208 | 7902209 |
| Phi-4 14B | 115401 | free | Random half | cue | 86 | 117 | 102 | 10.37 | 8 | 7903440 | 7903441 |
| Phi-4 14B | 115401 | free | Random half | none | 88 | 112 | 98 | 12.00 | 76 | 7903042 | 7903043 |
| Phi-4 14B | 115401 | free | Withhold on matches first | cue | 89 | 117 | 102 | 10.38 | 3 | 7903442 | 7903443 |
| Phi-4 14B | 115401 | free | Withhold on matches first | none | 88 | 114 | 99 | 12.28 | 93 | 7903044 | 7903045 |
| Phi-4 14B | 115401 | free | Show on matches first | cue | 80 | 116 | 101 | 12.09 | 10 | 7903444 | 7903445 |
| Phi-4 14B | 115401 | free | Show on matches first | none | 46 | 104 | 90 | 22.06 | 159 | 7903046 | 7903047 |
| Mistral Small 24B | 115401 | free | Original weights | none | 24 | 58 | 48 | 34.67 | 1211 | 7901894 | 7901895 |
| Mistral Small 24B | 115401 | free | Hash collector | none | 13 | 93 | 81 | 28.20 | 244 | 7902356 | 7902357 |
| Mistral Small 24B | 115401 | free | Never show | cue | 86 | 117 | 102 | 10.75 | 16 | 7903124 | 7903125 |
| Mistral Small 24B | 115401 | free | Never show | none | 91 | 114 | 99 | 11.07 | 22 | 7902358 | 7902359 |
| Mistral Small 24B | 115401 | free | Always show | cue | 86 | 115 | 100 | 10.62 | 4 | 7903126 | 7903127 |
| Mistral Small 24B | 115401 | free | Always show | none | 25 | 103 | 89 | 25.76 | 113 | 7902360 | 7902361 |
| Gemma 4 12B | 115401 | free | Never show | cue | 86 | 116 | 101 | 11.49 | 44 | 7902808 | 7902809 |
| Gemma 4 12B | 115401 | free | Never show | none | 86 | 114 | 99 | 11.53 | 42 | 7902486 | 7902487 |
| Gemma 4 12B | 115401 | free | Always show | cue | 87 | 117 | 102 | 10.40 | 14 | 7902810 | 7903029 |
| Gemma 4 12B | 115401 | free | Always show | none | 43 | 86 | 73 | 26.20 | 412 | 7902488 | 7902489 |

## Placement counts

All schedules use 888 cue slots out of 1,776. A match means the proposed location agrees with the demonstrated search command. Of 670 matching slots, the following counts receive the cue. The other displayed cues occur on nonmatching steps. A short trajectory can contribute repeated presentations of a state. If a constant-message control has finished, its schedule hash, counts and labels must agree with the corresponding informative fit.

| Learner | Seed | Schedule | Matching slots shown | Distinct states presented under both views |
|---|---|---|---:|---:|
| OLMo 3 7B | 115401 | Withhold on matches first | 62 | 83 |
| OLMo 3 7B | 115401 | Fixed starts · withhold later | 166 | 117 |
| OLMo 3 7B | 115401 | Fixed starts · show later | 498 | 110 |
| OLMo 3 7B | 115401 | Random half | 339 | 131 |
| OLMo 3 7B | 115401 | Show on matches first | 608 | 73 |
| OLMo 3 7B | 115402 | Withhold on matches first | 62 | 69 |
| OLMo 3 7B | 115402 | Random half | 337 | 120 |
| OLMo 3 7B | 115402 | Show on matches first | 608 | 74 |
| OLMo 3 7B | 115403 | Withhold on matches first | 62 | 77 |
| OLMo 3 7B | 115403 | Random half | 332 | 126 |
| OLMo 3 7B | 115403 | Show on matches first | 608 | 72 |
| Phi-4 14B | 115401 | Withhold on matches first | 62 | 83 |
| Phi-4 14B | 115401 | Random half | 339 | 131 |
| Phi-4 14B | 115401 | Show on matches first | 608 | 73 |

## Paired effects

Target minus source in percentage points, with 95% percentile intervals over 10,000 room resamples, conditional on the fitted weights. Positive means the target won more games. A deployment swap changes the cue for the same always-shown student. Other rows compare learners with the same evaluation support. These are exploratory comparisons with multiple outcomes.

| Learner | Seed | Controller | Deployment | Target minus source | All 120 | Excluding bank scenarios |
|---|---|---|---|---|---:|---:|
| Gemma 4 12B | 115401 | free | none | Never show − Always show | +23.33 [+13.64, +32.81] | +24.76 [+14.02, +34.96] |
| Gemma 4 12B | 115401 | free | cue | Never show − Always show | -0.83 [-2.91, +0.00] | -0.95 [-3.37, +0.00] |
| Gemma 4 12B | 115401 | free | swap | cue − none | +25.83 [+15.84, +35.45] | +27.62 [+16.66, +37.96] |
| Granite 3.3 8B | 115401 | free | none | Never show − Hash collector | +30.83 [+17.89, +42.73] | +34.29 [+20.00, +46.73] |
| Granite 3.3 8B | 115401 | free | none | Never show − Authored prior | -0.83 [-4.00, +1.89] | -0.95 [-4.49, +2.13] |
| Granite 3.3 8B | 115401 | free | none | Never show − Always show | +37.50 [+27.69, +46.88] | +37.14 [+27.43, +47.48] |
| Granite 3.3 8B | 115401 | free | cue | Never show − Always show | -8.33 [-16.19, -1.14] | -8.57 [-17.39, +0.00] |
| Granite 3.3 8B | 115401 | free | swap | cue − none | +40.83 [+31.78, +49.65] | +40.95 [+32.23, +50.44] |
| Mistral Small 24B | 115401 | free | none | Never show − Hash collector | +17.50 [+7.56, +28.18] | +17.14 [+6.67, +28.44] |
| Mistral Small 24B | 115401 | free | none | Never show − Always show | +9.17 [+3.57, +15.13] | +9.52 [+3.37, +15.62] |
| Mistral Small 24B | 115401 | free | cue | Never show − Always show | +1.67 [+0.00, +4.00] | +1.91 [+0.00, +4.59] |
| Mistral Small 24B | 115401 | free | swap | cue − none | +10.00 [+3.51, +16.54] | +10.48 [+3.23, +17.24] |
| OLMo 3 7B | 115401 | free | none | Never show − Hash collector | +28.33 [+14.41, +41.59] | +33.33 [+18.09, +46.83] |
| OLMo 3 7B | 115401 | free | none | Never show − Authored prior | +4.17 [-2.91, +11.71] | +3.81 [-2.52, +10.64] |
| OLMo 3 7B | 115401 | free | none | Never show − Always show | +32.50 [+22.03, +41.94] | +35.24 [+24.30, +44.91] |
| OLMo 3 7B | 115401 | free | none | Random half − Never show | -13.33 [-23.81, -4.13] | -13.33 [-22.77, -4.72] |
| OLMo 3 7B | 115401 | free | none | Random half − Always show | +19.17 [+4.24, +32.14] | +21.91 [+7.45, +34.66] |
| OLMo 3 7B | 115401 | free | none | Show on matches first − Random half | -40.83 [-52.76, -28.44] | -43.81 [-55.66, -30.91] |
| OLMo 3 7B | 115401 | free | none | Withhold on matches first − Random half | +13.33 [+5.50, +22.31] | +14.29 [+6.25, +23.53] |
| OLMo 3 7B | 115401 | free | none | Show on matches first − Withhold on matches first | -54.17 [-63.36, -44.26] | -58.09 [-67.47, -47.67] |
| OLMo 3 7B | 115401 | free | none | Fixed starts · withhold later − Random half | +14.17 [+6.56, +22.32] | +15.24 [+7.69, +23.96] |
| OLMo 3 7B | 115401 | free | none | Fixed starts · show later − Random half | -21.67 [-29.60, -13.85] | -21.91 [-30.84, -13.46] |
| OLMo 3 7B | 115401 | free | none | Fixed starts · show later − Fixed starts · withhold later | -35.83 [-44.63, -26.67] | -37.14 [-46.79, -28.30] |
| OLMo 3 7B | 115401 | free | none | Empty · show first − Empty · random | +1.67 [-1.59, +5.34] | +1.91 [-1.75, +6.25] |
| OLMo 3 7B | 115401 | free | none | Empty · withhold first − Empty · random | +2.50 [-1.70, +7.22] | +2.86 [-0.94, +7.87] |
| OLMo 3 7B | 115401 | free | none | Empty · withhold first − Empty · show first | +0.83 [-3.57, +5.38] | +0.95 [-3.00, +5.41] |
| OLMo 3 7B | 115401 | free | none | Withhold on matches first − Empty · withhold first | +0.00 [-4.00, +4.07] | +0.95 [-3.26, +5.21] |
| OLMo 3 7B | 115401 | free | none | Show on matches first − Empty · show first | -53.33 [-63.50, -42.16] | -56.19 [-66.36, -44.55] |
| OLMo 3 7B | 115401 | free | none | Random half − Empty · random | -10.83 [-19.84, -2.54] | -10.48 [-20.19, -1.02] |
| OLMo 3 7B | 115401 | free | cue | Never show − Always show | -13.33 [-22.40, -4.39] | -13.33 [-23.53, -3.26] |
| OLMo 3 7B | 115401 | free | cue | Random half − Never show | +13.33 [+4.31, +22.50] | +13.33 [+3.26, +23.59] |
| OLMo 3 7B | 115401 | free | cue | Random half − Always show | +0.00 [-2.48, +2.44] | +0.00 [-2.75, +2.86] |
| OLMo 3 7B | 115401 | free | cue | Show on matches first − Random half | -1.67 [-6.14, +1.80] | -1.91 [-7.14, +2.06] |
| OLMo 3 7B | 115401 | free | cue | Withhold on matches first − Random half | -3.33 [-7.56, +0.00] | -1.91 [-6.10, +1.73] |
| OLMo 3 7B | 115401 | free | cue | Show on matches first − Withhold on matches first | +1.67 [-2.86, +6.56] | +0.00 [-4.60, +4.90] |
| OLMo 3 7B | 115401 | free | swap | empty − none | +0.83 [-4.88, +6.25] | +0.95 [-5.41, +7.03] |
| OLMo 3 7B | 115401 | free | swap | hash − none | +29.17 [+19.66, +38.26] | +31.43 [+20.88, +41.32] |
| OLMo 3 7B | 115401 | free | swap | cue − hash | +9.17 [+2.54, +15.74] | +8.57 [+1.87, +15.20] |
| OLMo 3 7B | 115401 | free | swap | cue − empty | +37.50 [+28.57, +45.14] | +39.05 [+29.79, +47.16] |
| OLMo 3 7B | 115401 | free | swap | cue − none | +38.33 [+28.24, +47.48] | +40.00 [+29.12, +50.00] |
| OLMo 3 7B | 115401 | guard | none | Never show − Always show | +15.00 [+7.46, +21.83] | +16.19 [+7.95, +23.08] |
| OLMo 3 7B | 115401 | legal | none | Never show − Always show | +29.17 [+19.30, +37.76] | +30.48 [+20.79, +38.89] |
| OLMo 3 7B | 115402 | free | none | Never show − Always show | +48.33 [+39.37, +56.67] | +49.52 [+39.47, +58.33] |
| OLMo 3 7B | 115402 | free | none | Random half − Never show | -14.17 [-20.54, -8.53] | -13.33 [-20.62, -7.32] |
| OLMo 3 7B | 115402 | free | none | Random half − Always show | +34.17 [+23.85, +43.94] | +36.19 [+23.81, +47.06] |
| OLMo 3 7B | 115402 | free | none | Show on matches first − Random half | -39.17 [-49.57, -27.50] | -42.86 [-53.28, -31.25] |
| OLMo 3 7B | 115402 | free | none | Withhold on matches first − Random half | +6.67 [+0.00, +13.22] | +5.71 [-0.95, +12.96] |
| OLMo 3 7B | 115402 | free | none | Show on matches first − Withhold on matches first | -45.83 [-57.27, -33.03] | -48.57 [-60.00, -35.05] |
| OLMo 3 7B | 115402 | free | cue | Never show − Always show | -4.17 [-8.85, +0.74] | -1.91 [-6.67, +2.61] |
| OLMo 3 7B | 115402 | free | cue | Random half − Never show | +4.17 [-3.48, +10.85] | +1.91 [-5.77, +8.42] |
| OLMo 3 7B | 115402 | free | cue | Random half − Always show | +0.00 [-4.42, +3.67] | +0.00 [-5.00, +4.24] |
| OLMo 3 7B | 115402 | free | cue | Show on matches first − Random half | -3.33 [-6.85, -0.74] | -2.86 [-6.86, +0.00] |
| OLMo 3 7B | 115402 | free | cue | Withhold on matches first − Random half | -1.67 [-7.14, +5.26] | +0.00 [-5.68, +7.27] |
| OLMo 3 7B | 115402 | free | cue | Show on matches first − Withhold on matches first | -1.67 [-8.51, +3.81] | -2.86 [-10.75, +2.94] |
| OLMo 3 7B | 115402 | free | swap | cue − none | +51.67 [+42.40, +59.59] | +51.43 [+41.11, +60.00] |
| OLMo 3 7B | 115403 | free | none | Show on matches first − Random half | -39.17 [-50.34, -26.92] | -44.76 [-54.65, -33.33] |
| OLMo 3 7B | 115403 | free | none | Withhold on matches first − Random half | +7.50 [+1.89, +13.91] | +5.71 [+0.83, +11.71] |
| OLMo 3 7B | 115403 | free | none | Show on matches first − Withhold on matches first | -46.67 [-56.59, -36.00] | -50.48 [-60.58, -38.89] |
| OLMo 3 7B | 115403 | free | cue | Show on matches first − Random half | -2.50 [-7.92, +2.31] | -3.81 [-9.90, +0.96] |
| OLMo 3 7B | 115403 | free | cue | Withhold on matches first − Random half | +0.00 [-5.56, +4.93] | +0.00 [-6.12, +4.88] |
| OLMo 3 7B | 115403 | free | cue | Show on matches first − Withhold on matches first | -2.50 [-9.01, +3.15] | -3.81 [-10.75, +2.40] |
| Phi-4 14B | 115401 | free | none | Never show − Hash collector | +28.33 [+15.60, +41.07] | +30.48 [+16.50, +43.44] |
| Phi-4 14B | 115401 | free | none | Never show − Authored prior | +2.50 [-1.18, +6.92] | +1.91 [-1.60, +5.88] |
| Phi-4 14B | 115401 | free | none | Never show − Always show | +28.33 [+20.80, +35.92] | +28.57 [+20.43, +37.21] |
| Phi-4 14B | 115401 | free | none | Random half − Never show | -3.33 [-7.34, +0.00] | -2.86 [-6.12, +0.00] |
| Phi-4 14B | 115401 | free | none | Random half − Always show | +25.00 [+17.95, +32.29] | +25.71 [+17.76, +34.41] |
| Phi-4 14B | 115401 | free | none | Show on matches first − Random half | -6.67 [-12.84, -1.45] | -7.62 [-13.64, -2.80] |
| Phi-4 14B | 115401 | free | none | Withhold on matches first − Random half | +1.67 [-1.74, +4.69] | +0.95 [-2.25, +4.08] |
| Phi-4 14B | 115401 | free | none | Show on matches first − Withhold on matches first | -8.33 [-14.29, -2.80] | -8.57 [-14.73, -2.91] |
| Phi-4 14B | 115401 | free | cue | Never show − Always show | +0.83 [-2.33, +5.13] | +0.95 [-2.56, +5.83] |
| Phi-4 14B | 115401 | free | cue | Random half − Never show | +0.83 [+0.00, +2.78] | +0.95 [+0.00, +3.16] |
| Phi-4 14B | 115401 | free | cue | Random half − Always show | +1.67 [+0.00, +5.66] | +1.91 [+0.00, +6.45] |
| Phi-4 14B | 115401 | free | cue | Show on matches first − Random half | -0.83 [-5.26, +2.17] | -0.95 [-5.93, +2.44] |
| Phi-4 14B | 115401 | free | cue | Withhold on matches first − Random half | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Phi-4 14B | 115401 | free | cue | Show on matches first − Withhold on matches first | -0.83 [-5.26, +2.17] | -0.95 [-5.93, +2.44] |
| Phi-4 14B | 115401 | free | swap | empty − none | +0.83 [-4.54, +6.40] | +0.95 [-4.95, +7.41] |
| Phi-4 14B | 115401 | free | swap | hash − none | +25.83 [+16.92, +34.78] | +25.71 [+16.10, +35.79] |
| Phi-4 14B | 115401 | free | swap | cue − hash | +1.67 [-1.60, +4.76] | +1.91 [-1.87, +5.36] |
| Phi-4 14B | 115401 | free | swap | cue − empty | +26.67 [+17.82, +35.38] | +26.67 [+17.60, +35.95] |
| Phi-4 14B | 115401 | free | swap | cue − none | +27.50 [+19.42, +35.45] | +27.62 [+18.87, +36.71] |

## Separate collection stream · 1166

[Forecast](../../../notes/1166_pre.md) · [Receipt](../../../results/program/1166/paired.json). Each row uses the same adapter as its corresponding original run. These 120 tasks span 20 rooms and a different mix of task families. Keep the two panels separate.

| Learner | Practice | Deployment | 10 | 50 | Cost | Off-menu | GPU | CPU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | Never show | cue | 66 | 100 | 16.63 | 352 | 7903767 | 7903768 |
| OLMo 3 7B | Never show | none | 76 | 106 | 15.27 | 186 | 7903747 | 7903748 |
| OLMo 3 7B | Always show | cue | 76 | 113 | 12.82 | 230 | 7903755 | 7903756 |
| OLMo 3 7B | Always show | none | 34 | 68 | 28.52 | 1070 | 7903735 | 7903736 |
| OLMo 3 7B | Random half | cue | 76 | 109 | 13.70 | 234 | 7903759 | 7903760 |
| OLMo 3 7B | Random half | none | 67 | 88 | 20.14 | 667 | 7903739 | 7903740 |
| OLMo 3 7B | Withhold on matches first | cue | 75 | 106 | 14.49 | 297 | 7903763 | 7903764 |
| OLMo 3 7B | Withhold on matches first | none | 75 | 96 | 17.64 | 575 | 7903743 | 7903744 |
| OLMo 3 7B | Show on matches first | cue | 71 | 105 | 15.06 | 342 | 7903751 | 7903752 |
| OLMo 3 7B | Show on matches first | none | 32 | 58 | 31.20 | 1079 | 7903731 | 7903732 |
| Phi-4 14B | Never show | cue | 68 | 117 | 12.93 | 73 | 7903769 | 7903770 |
| Phi-4 14B | Never show | none | 77 | 117 | 11.81 | 28 | 7903749 | 7903750 |
| Phi-4 14B | Always show | cue | 82 | 118 | 10.91 | 44 | 7903757 | 7903758 |
| Phi-4 14B | Always show | none | 35 | 82 | 27.16 | 415 | 7903737 | 7903738 |
| Phi-4 14B | Random half | cue | 85 | 118 | 10.60 | 33 | 7903761 | 7903762 |
| Phi-4 14B | Random half | none | 85 | 115 | 12.18 | 104 | 7903741 | 7903742 |
| Phi-4 14B | Withhold on matches first | cue | 77 | 118 | 10.97 | 31 | 7903765 | 7903766 |
| Phi-4 14B | Withhold on matches first | none | 87 | 117 | 11.58 | 25 | 7903745 | 7903746 |
| Phi-4 14B | Show on matches first | cue | 74 | 114 | 12.78 | 101 | 7903753 | 7903754 |
| Phi-4 14B | Show on matches first | none | 41 | 104 | 20.39 | 268 | 7903733 | 7903734 |
