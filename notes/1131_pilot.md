# The first decimal river maps

[Plan](1131_pre.md) · [frozen adapters](../src/rivers1131.py) · [report](../src/report1131.py) · [OLMo 3 7B](../results/program/1131/first.json) CPU 7896068. No inference-time repair in accuracy. The sampling rule produced 72 disjoint region pairs with 29 connected components linking repeated anchor feature ids, the largest with eight pairs. Only the first of seven learners.

| User and service language | History | Opposite on conflict | Right on conflict | Right on agreement | Eight correct |
|---|---|---:|---:|---:|---:|
| Same except layer | Agree | 90.28 | 8.68 | 100.00 | 0.00 |
| | One | 3.82 | 59.38 | 100.00 | 4.17 |
| | Coin | 0.00 | 98.61 | 100.00 | 98.61 |
| New user | Agree | 96.18 | 1.04 | 98.61 | 0.00 |
| | One | 2.08 | 47.22 | 96.53 | 1.39 |
| | Coin | 0.00 | 94.44 | 96.88 | 94.44 |
| New user and headers | Agree | 96.53 | 0.00 | 97.22 | 0.00 |
| | One | 2.78 | 77.43 | 95.49 | 44.44 |
| | Coin | 0.00 | 93.06 | 90.62 | 86.11 |

For Layer the reduction in wrong images of the transposed region for Coin is 90.28 [86.46, 93.75] by region pairs, [85.27, 94.51] by linked features. **One has a distinct failure mode.** It stops most copying but only 81.94% of outputs preserve all four numbers in any order, down from 99.48% in Agree. Only 92.53% can be dispatched. The all-eight gain of 4.17 points has a region interval [0, 9.72]. These windows extend the geography and coordinate format, while the service and protocol remain the same.
## Three smaller learners

[CPU 7896439](../results/program/1131/small3.json). OLMo 3 7B, Granite 8B and OLMo 2 7B. On Layer, the transposed-image rates for Agree, One and Coin are 65.51, 25.35 and 0.69%. Correct conflict rates are 24.77, 48.03 and 96.99%, and all eight are correct for 6.48, 12.04 and 95.83%. For User, all eight are correct for 1.85, 16.20 and 89.35%. For Both, the corresponding values are 0.00, 24.07 and 75.46%. On Layer, all four numbers are preserved by 96.06, 87.96 and 99.54% of outputs respectively. The one-change result is much weaker than the broadly randomized schedule.

## All seven frozen learners

[Report](../results/program/1131/seven.json), CPU 7896956. The 21 adapters are unchanged from the populated-place experiment. The 72 new geographic pairs have no positive-area overlap with the earlier pairs. No student trained on a river example. Layer changes the layer, geographic domain, extents and formatting together. User also rephrases the request and Both additionally rephrases the two coordinate explanations. The chosen layer is handled by the service.

| View | History | Opposite on conflict | Right on conflict | Right on agreement | Valid | Preserves numbers | Display | All eight | With repair |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Layer | Agree | 38.10 | 53.82 | 99.70 | 97.69 | 96.63 | 97.45 | 36.11 | 85.91 |
| Layer | One | 11.61 | 71.53 | 99.60 | 95.76 | 92.34 | 95.19 | 47.82 | 75.40 |
| Layer | Coin | 0.30 | 97.82 | 98.96 | 99.60 | 99.53 | 98.71 | 95.44 | 96.83 |
| User | Agree | 47.07 | 44.15 | 98.12 | 98.12 | 97.02 | 96.30 | 25.20 | 84.72 |
| User | One | 8.53 | 69.94 | 97.07 | 94.89 | 91.12 | 91.74 | 46.83 | 67.26 |
| User | Coin | 0.30 | 94.49 | 96.28 | 99.43 | 99.31 | 95.73 | 90.87 | 92.46 |
| Both | Agree | 56.89 | 35.42 | 98.61 | 98.19 | 97.64 | 96.70 | 15.48 | 87.10 |
| Both | One | 17.06 | 65.33 | 97.12 | 94.84 | 93.13 | 91.67 | 40.28 | 70.63 |
| Both | Coin | 0.79 | 92.51 | 95.14 | 99.08 | 98.81 | 94.52 | 84.52 | 88.10 |

All primary criteria pass. On Layer, the decrease in the exact opposite image is **37.80 points [35.02, 40.58]** or [32.87, 42.63] when resampling 29 connected components linked by common river feature identity. Individual decreases in the seven-model order are 90.28, 28.47, 75.69, 53.82, 4.86, 9.38, 2.08. The gain on correctly rendered conflict trials is 44.00 [41.37, 46.58] and on all eight 59.33 [54.96, 63.69]. The same gains with clustering are [39.44, 48.66] and [51.62, 68.10]. The decrease in matched accuracy is 0.74 points on Layer, growing to 3.47 on Both.

The one-change history reduces opposite images by **26.49 [24.45, 28.47]**, exceeding the ten-point secondary criterion. The gain on all eight is only 11.71 [8.33, 14.88] and the drop in numerical preservation is 4.29. A caller able to substitute the correct bounds while retaining the display gets 10.52 points fewer all-eight successes with One than with Agree. The large Coin effect transfers to the new geography more reliably. This tests generalization across inputs to a known protocol. Natural incidence and learning an unseen protocol remain open.
