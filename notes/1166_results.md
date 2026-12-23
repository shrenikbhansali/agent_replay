# 1166 · Frozen agents on a separate stream of 120 household tasks

[Forecast](1166_pre.md) · [Allocation](../results/program/1166/allocation.json) · [Verified comparisons](../results/program/1166/paired.json) · [Run IDs](../directions/assisted-practice/results/runs.md) · [Interpretation](../directions/assisted-practice/results/README.md).

All models use their existing seed 115401 adapters with free text and a limit of 50 commands. The 120 new scenarios include 50 two-object tasks, 32 simple placements, 21 cleaning tasks, seven heating tasks, five cooling tasks and five light tasks. They occupy 20 rooms represented earlier in development. None of the scenario directories occurred in the first wave’s bank, teachers or probe. This is a prospective check within development. It is also a collection run for a later teaching experiment.

## What the forecast got right and wrong

- **Met** · We predicted at least five points for preferential withholding over random practice on unaided OLMo. The observed difference was +6.67 points.
- **Met** · We predicted a positive OLMo advantage averaged over both deployment settings. The observed difference was +2.08 points.
- **Met** · We expected withholding to beat showing on matches without assistance on both models.
- **Met** · We expected the absolute gap between those schedules to shrink with the aid restored on both models.
- **Met** · We expected a larger unaided spread on OLMo than on Phi. OLMo minus Phi was +20.83 (10.35, 32.76) points.

These are component checks of an exploratory forecast. They share tasks and fitted policies. The two OLMo conditions together define the primary forecast. The comparison with never showing hints is a separate practical check. An interval spanning zero does not establish equivalence.

## All deployments and collection yield

Each pair is unaided / assisted. Cost is mean commands with every failure charged 50. The archive columns count commands from verified successes. The legal count excludes actions missing from the displayed menu. The last column gives tasks solved under both deployments and the subset with an identical full command sequence.

| Learner | Practice | Wins | Cost | Successful commands | Legal | Joint wins · identical |
|---|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | Never show | 106 / 100 | 15.27 / 16.63 | 1132 / 996 | 1119 / 987 | 92 · 22 |
| OLMo 3 7B | Always show | 68 / 113 | 28.52 / 12.82 | 822 / 1189 | 782 / 1149 | 66 · 3 |
| OLMo 3 7B | Withhold on matches first | 96 / 106 | 17.64 / 14.49 | 917 / 1039 | 898 / 1032 | 91 · 25 |
| OLMo 3 7B | Random half | 88 / 109 | 20.14 / 13.70 | 817 / 1094 | 794 / 1072 | 85 · 14 |
| OLMo 3 7B | Show on matches first | 58 / 105 | 31.20 / 15.06 | 644 / 1057 | 625 / 1050 | 54 · 5 |
| Phi-4 14B | Never show | 117 / 117 | 11.81 / 12.93 | 1267 / 1401 | 1252 / 1385 | 116 · 22 |
| Phi-4 14B | Always show | 82 / 118 | 27.16 / 10.91 | 1359 / 1209 | 1311 / 1200 | 82 · 2 |
| Phi-4 14B | Withhold on matches first | 117 / 118 | 11.58 / 10.97 | 1240 / 1216 | 1226 / 1192 | 116 · 23 |
| Phi-4 14B | Random half | 115 / 118 | 12.18 / 10.60 | 1212 / 1172 | 1143 / 1162 | 114 · 19 |
| Phi-4 14B | Show on matches first | 104 / 114 | 20.39 / 12.78 | 1647 / 1234 | 1568 / 1221 | 98 · 3 |

## Paired comparisons

Cells show success differences in percentage points and 95% percentile intervals from 10,000 paired room resamples. The equal mix weights the two deployment regimes equally. Attenuation is the unaided difference minus the assisted difference. Intervals condition on one seed.

| Learner | Practice comparison | Unaided | Assisted | Equal mix | Attenuation |
|---|---|---:|---:|---:|---:|
| OLMo 3 7B | Withhold on matches first − Never show | -8.33 (-15.93, -1.65) | +5.00 (-0.88, 10.56) | -1.67 (-6.88, 3.39) | -13.33 (-21.67, -5.60) |
| OLMo 3 7B | Withhold on matches first − Random half | +6.67 (0.00, 12.29) | -2.50 (-7.77, 2.38) | +2.08 (-2.83, 5.93) | +9.17 (1.75, 16.22) |
| OLMo 3 7B | Withhold on matches first − Show on matches first | +31.67 (22.29, 43.51) | +0.83 (-6.67, 8.70) | +16.25 (10.16, 23.11) | +30.83 (18.33, 44.95) |
| OLMo 3 7B | Withhold on matches first − Always show | +23.33 (14.18, 34.40) | -5.83 (-11.36, 0.00) | +8.75 (2.75, 15.77) | +29.17 (19.70, 39.50) |
| OLMo 3 7B | Never show − Always show | +31.67 (21.05, 42.99) | -10.83 (-17.42, -4.72) | +10.42 (3.81, 17.48) | +42.50 (31.30, 54.20) |
| Phi-4 14B | Withhold on matches first − Never show | +0.00 (-2.31, 2.52) | +0.83 (-2.06, 5.22) | +0.42 (-1.42, 2.87) | -0.83 (-5.51, 3.01) |
| Phi-4 14B | Withhold on matches first − Random half | +1.67 (-1.50, 5.05) | +0.00 (-2.08, 2.52) | +0.83 (-0.66, 2.59) | +1.67 (-3.23, 5.59) |
| Phi-4 14B | Withhold on matches first − Show on matches first | +10.83 (3.77, 19.19) | +3.33 (0.00, 8.62) | +7.08 (2.78, 12.26) | +7.50 (0.00, 16.36) |
| Phi-4 14B | Withhold on matches first − Always show | +29.17 (21.43, 38.09) | +0.00 (-2.01, 2.73) | +14.58 (10.37, 19.89) | +29.17 (21.55, 37.00) |
| Phi-4 14B | Never show − Always show | +29.17 (22.41, 37.14) | -0.83 (-4.90, 2.38) | +14.17 (9.60, 19.23) | +30.00 (23.81, 37.00) |

### Gains and losses against simple alternatives

Each cell gives previously lost tasks that become wins / previous wins that become losses after switching to preferential withholding under the same evaluation support.

| Learner | Baseline | Unaided | Assisted |
|---|---|---:|---:|
| OLMo 3 7B | Never show | 3 / 13 | 11 / 5 |
| OLMo 3 7B | Random half | 14 / 6 | 6 / 9 |
| Phi-4 14B | Never show | 1 / 1 | 2 / 1 |
| Phi-4 14B | Random half | 3 / 1 | 1 / 1 |

## Sensitivity to the task mix

This descriptive analysis was added after the first results arrived. It uses only seed 115401 and unaided deployment. Reweight the original six task-family differences by their frequencies on this new stream, then compare with the observed gap. Both sets of weights sum to one. The last column gives the observed difference under equal family weights. Some families now have just five tasks. The exercise cannot separate room and scenario effects. All differences are in percentage points.

| Learner | Practice comparison | Original | Original at new frequencies | New | New at equal frequencies |
|---|---|---:|---:|---:|---:|
| OLMo 3 7B | Never show − Always show | +32.50 | +30.00 | +31.67 | +26.75 |
| OLMo 3 7B | Withhold on matches first − Random half | +13.33 | +13.50 | +6.67 | +7.87 |
| OLMo 3 7B | Withhold on matches first − Show on matches first | +54.17 | +52.17 | +31.67 | +37.12 |
| Phi-4 14B | Never show − Always show | +28.33 | +34.04 | +29.17 | +22.66 |
| Phi-4 14B | Withhold on matches first − Random half | +1.67 | +0.62 | +1.67 | +0.67 |
| Phi-4 14B | Withhold on matches first − Show on matches first | +8.33 | +8.00 | +10.83 | +9.74 |

## What a common-success comparison would keep

Changing the underlying agent can alter both the tasks solved and the route to success. Counts below hold deployment support fixed and include no further training. The recipient experiment still needs independent outcome measurement.

| Learner | First practice | Second practice | Support | Joint wins | Identical histories of commands | Commands on common tasks, first / second |
|---|---|---|---|---:|---:|---:|
| OLMo 3 7B | Withhold on matches first | Show on matches first | cue | 95 | 56 | 869 / 895 |
| OLMo 3 7B | Withhold on matches first | Show on matches first | none | 55 | 9 | 448 / 617 |
| OLMo 3 7B | Never show | Withhold on matches first | cue | 95 | 61 | 917 / 888 |
| OLMo 3 7B | Never show | Withhold on matches first | none | 93 | 55 | 917 / 873 |
| OLMo 3 7B | Never show | Random half | cue | 96 | 58 | 947 / 895 |
| OLMo 3 7B | Never show | Random half | none | 85 | 38 | 793 / 784 |
| OLMo 3 7B | Never show | Show on matches first | cue | 94 | 56 | 898 / 904 |
| OLMo 3 7B | Never show | Show on matches first | none | 56 | 6 | 478 / 636 |
| OLMo 3 7B | Never show | Always show | cue | 95 | 57 | 910 / 864 |
| OLMo 3 7B | Never show | Always show | none | 62 | 4 | 560 / 757 |
| OLMo 3 7B | Random half | Withhold on matches first | cue | 100 | 67 | 953 / 967 |
| OLMo 3 7B | Random half | Withhold on matches first | none | 82 | 41 | 734 / 707 |
| OLMo 3 7B | Random half | Show on matches first | cue | 101 | 79 | 937 / 1003 |
| OLMo 3 7B | Random half | Show on matches first | none | 54 | 7 | 433 / 596 |
| OLMo 3 7B | Always show | Withhold on matches first | cue | 101 | 59 | 963 / 960 |
| OLMo 3 7B | Always show | Withhold on matches first | none | 59 | 6 | 722 / 514 |
| OLMo 3 7B | Always show | Random half | cue | 105 | 78 | 1011 / 1016 |
| OLMo 3 7B | Always show | Random half | none | 55 | 5 | 664 / 448 |
| OLMo 3 7B | Always show | Show on matches first | cue | 103 | 82 | 969 / 1027 |
| OLMo 3 7B | Always show | Show on matches first | none | 47 | 14 | 509 / 518 |
| Phi-4 14B | Withhold on matches first | Show on matches first | cue | 114 | 71 | 1152 / 1234 |
| Phi-4 14B | Withhold on matches first | Show on matches first | none | 102 | 4 | 1089 / 1615 |
| Phi-4 14B | Never show | Withhold on matches first | cue | 116 | 51 | 1381 / 1196 |
| Phi-4 14B | Never show | Withhold on matches first | none | 116 | 56 | 1242 / 1192 |
| Phi-4 14B | Never show | Random half | cue | 116 | 46 | 1375 / 1157 |
| Phi-4 14B | Never show | Random half | none | 115 | 35 | 1235 / 1212 |
| Phi-4 14B | Never show | Show on matches first | cue | 112 | 47 | 1311 / 1218 |
| Phi-4 14B | Never show | Show on matches first | none | 102 | 3 | 1091 / 1592 |
| Phi-4 14B | Never show | Always show | cue | 116 | 47 | 1381 / 1193 |
| Phi-4 14B | Never show | Always show | none | 81 | 2 | 837 / 1352 |
| Phi-4 14B | Random half | Withhold on matches first | cue | 117 | 81 | 1152 / 1181 |
| Phi-4 14B | Random half | Withhold on matches first | none | 114 | 41 | 1188 / 1154 |
| Phi-4 14B | Random half | Show on matches first | cue | 113 | 81 | 1093 / 1196 |
| Phi-4 14B | Random half | Show on matches first | none | 101 | 10 | 1076 / 1559 |
| Phi-4 14B | Always show | Withhold on matches first | cue | 117 | 74 | 1189 / 1198 |
| Phi-4 14B | Always show | Withhold on matches first | none | 80 | 4 | 1322 / 752 |
| Phi-4 14B | Always show | Random half | cue | 117 | 89 | 1174 / 1162 |
| Phi-4 14B | Always show | Random half | none | 81 | 3 | 1352 / 808 |
| Phi-4 14B | Always show | Show on matches first | cue | 113 | 84 | 1108 / 1214 |
| Phi-4 14B | Always show | Show on matches first | none | 78 | 28 | 1273 / 1103 |

[Rebuild this table](../src/table1166.py) from the immutable report. Each run required a complete parent receipt, the same adapter and device class, and a separate CPU replay. The next 212 scenarios in different rooms were excluded from scoring.
