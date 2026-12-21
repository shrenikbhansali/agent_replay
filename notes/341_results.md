# Giving a failure to different learners

[Objective](341_route_pre.md) · [Precision check](346_precision_pre.md) · [Training](../src/routefit.py) · [Longer fits](../src/exactfit.py) · [Tables](../src/afterorders.py)

Condition on each of the original histories. W refers to two OLMo readout rows, R to the program, and M to the archived signed votes. For each subset, failures train only the selected components while successes train everything. Outside the subset, the failure probability uses the fit to approvals from the same log. Deploy all newly learned components. This allows indirect effects of a failure on the other components. No new outcomes during the fit.

HF and MM denote the Hugging Face and multimedia domains. P or B labels the source collector. The hit fit uses approvals alone from this log. W, R, M, WR and All are improvements relative to that hit fit in percentage points. The two-way contrast is the joint gain less the two separate gains, with no direct route of failure information to M. The three-way contrast measures the increase in this interaction when M also sees failures directly. The remaining column repeats the two-way contrast with up to 300 optimization steps. Paired 95% intervals resample tool sets on the same development tasks.

| Log | Hit fit (%) | W | R | M | WR | All | W × R | W × R × M | W × R at 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF B](../results/skills/graphs/route341_1_h_v1_groups.csv) | 37.97 | -5.20 | 1.27 | 0.70 | 4.08 | 2.67 | 8.02 [5.23, 10.89] | -4.50 [-7.21, -1.82] | 7.74 [4.90, 10.56] |
| [1B HF P](../results/skills/graphs/route341_1_h_v1_groups.csv) | 31.36 | 0.14 | 4.92 | 2.11 | 8.72 | 8.72 | 3.66 [0.58, 6.71] | 0.28 [-2.50, 3.07] | 3.80 [0.72, 6.89] |
| [7B HF B](../results/skills/graphs/route341_7_h_v1_groups.csv) | 44.30 | -3.23 | -0.98 | -0.56 | 2.25 | 1.27 | 6.47 [3.38, 9.69] | -2.39 [-4.96, 0.00] | 6.47 [3.30, 9.68] |
| [7B HF P](../results/skills/graphs/route341_7_h_v1_groups.csv) | 38.40 | -1.13 | 3.94 | 1.27 | 5.49 | 6.75 | 2.67 [-0.59, 5.99] | 1.97 [-0.29, 4.36] | 2.67 [-0.73, 6.06] |
| [1B MM B](../results/skills/graphs/route341_1_m_v1_groups.csv) | 59.12 | -2.77 | 0.69 | -0.23 | -0.69 | 0.00 | 1.39 [-2.03, 4.92] | -0.23 [-3.04, 2.58] | 0.92 [-2.59, 4.52] |
| [1B MM P](../results/skills/graphs/route341_1_m_v1_groups.csv) | 57.04 | -0.69 | 2.54 | 0.23 | 2.54 | 2.54 | 0.69 [-2.38, 3.81] | 1.15 [-1.62, 4.13] | 0.46 [-3.05, 4.00] |
| [7B MM B](../results/skills/graphs/route341_7_m_v1_groups.csv) | 63.97 | -8.31 | 0.00 | 0.00 | 2.54 | 2.77 | 10.85 [6.79, 15.06] | -1.62 [-3.89, 0.47] | 10.85 [6.82, 15.05] |
| [7B MM P](../results/skills/graphs/route341_7_m_v1_groups.csv) | 62.12 | -7.16 | 3.23 | -0.46 | 6.24 | 5.77 | 10.16 [6.38, 14.06] | -1.39 [-3.95, 0.94] | 10.16 [6.33, 14.12] |

| Longer fit | Largest absolute change in pp |
| --- | ---: |
| [1B HF](../results/skills/graphs/exact346_1_h_v1_groups.csv) | 0.70 |
| [7B HF](../results/skills/graphs/exact346_7_h_v1_groups.csv) | 0.28 |
| [1B MM](../results/skills/graphs/exact346_1_m_v1_groups.csv) | 0.69 |
| [7B MM](../results/skills/graphs/exact346_7_m_v1_groups.csv) | 1.62 |

In the 7B HF B log, learning from failures in W and R yields 2.25 points. Learning in W alone costs 3.23 points, and R costs 0.98. In the P log the W effect is still negative and the R effect changes sign. The complementarity depends on which experience the collector supplies. There is little evidence that routing failure through all three gives a special benefit. Giving M the signal directly attenuates the W × R interaction on the B logs.

The largest change with longer optimization is 1.62 points in the 7B MM B log, R and M exposed. This exceeds the predeclared threshold of one point. The W × R comparison is relatively stable. None of 64 refits reached 300 steps. The maximum final gradient norm was 0.00341. This is a stationary-point check. The collection strategies still used the 60-step solver. The first grading script incorrectly required identical decisions at the new and old endpoints. After removing that check from the comparison and retaining the replay verification, [the comparison](../src/exactstats.py) ran on the same saved states. See [eight more orders and fixed-component controls](347_results.md).
