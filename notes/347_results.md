# What a large interaction can hide

[Plan](347_complement_pre.md) · [Fitting](../src/mixorder.py) · [Replay](../src/mixcheck.py) · [Grades](../src/mixstats.py) · [Tables](../src/afterorders.py)

Reuse each of [eight B histories](344_results.md) per setting. Hit and full columns are the positive fit and binary fit on that same history. All other entries are differences in percentage points. The outcomes are exact graph success on the TaskBench Hugging Face (HF) and multimedia (MM) development requests. Paired intervals resample training order and tool set. Only eight orders. No new training queries.

The first table gives failures to selected parts of the agent, W for weights and R for program, with the remainder contributing its positive-fit scores on failures. All parts can adapt to approvals. The interaction is the combined gain less the sum of separate gains. The other tables test alternative interventions.

- Fixed locks the complement during all training and deployment.
- Reset trains as in the first table but at deployment replaces each unselected component by its original positive fit.
- Swap substitutes the selected finished components of the full binary fit into the positive fit, with no reoptimization.

| Collector | Hit (%) | Full (%) | W | R | WR | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/mix347_1_h_groups.csv) | 37.90 | 40.91 | -3.67 [-5.47, -1.99] | 1.39 [-0.49, 3.25] | 2.36 [0.56, 4.12] | 4.64 [2.58, 6.76] |
| [7B HF](../results/skills/graphs/mix347_7_h_groups.csv) | 44.43 | 45.66 | -2.34 [-4.39, -0.28] | -2.30 [-4.30, -0.31] | 1.00 [-0.68, 2.73] | 5.64 [3.44, 8.02] |
| [1B MM](../results/skills/graphs/mix347_1_m_groups.csv) | 58.95 | 59.93 | -2.74 [-4.87, -0.79] | 1.36 [-0.80, 3.58] | 1.47 [-0.78, 3.72] | 2.86 [0.63, 5.18] |
| [7B MM](../results/skills/graphs/mix347_7_m_groups.csv) | 64.61 | 66.63 | -7.65 [-10.31, -5.11] | 0.17 [-2.08, 2.48] | 1.99 [-0.17, 4.19] | 9.47 [6.60, 12.47] |

| Interaction | Fixed | Reset | Swap | Fixed − routed | Routed WR − full agent¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1B HF | 1.51 [-0.29, 3.33] | 19.50 [15.26, 23.86] | 1.39 [0.09, 2.70] | -3.13 [-5.61, -0.77] | -0.65 [-1.86, 0.46] |
| 7B HF | 3.41 [1.33, 5.55] | 14.26 [10.45, 18.45] | 2.14 [0.56, 3.75] | -2.23 [-4.38, -0.16] | -0.23 [-1.41, 0.92] |
| 1B MM | 1.73 [0.32, 3.24] | 23.41 [18.09, 29.14] | 0.35 [-0.61, 1.32] | -1.13 [-3.29, 0.97] | 0.49 [-0.34, 1.38] |
| 7B MM | 3.72 [1.77, 5.72] | 26.85 [22.56, 31.16] | 1.01 [-0.23, 2.28] | -5.74 [-8.33, -3.27] | -0.03 [-0.92, 0.85] |

| Effect | Fixed W | R | WR | Reset W | R | WR | Swap W | R | WR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1B HF | -0.60 | 1.55 | 2.46 | -10.67 | -11.50 | -2.67 | 0.02 | 0.97 | 2.37 |
| 7B HF | -1.04 | -1.64 | 0.74 | -8.70 | -10.09 | -4.54 | 0.30 | -1.53 | 0.91 |
| 1B MM | -1.27 | 0.95 | 1.41 | -17.26 | -5.63 | 0.52 | 0.23 | 0.92 | 1.50 |
| 7B MM | -1.82 | 0.17 | 2.08 | -24.71 | -0.87 | 1.27 | 0.17 | 0.81 | 1.99 |

¹ This last column compares the first table's combined change with the usual fit of all three components to both outcomes. It is an absolute success difference. The other entries of this middle table concern interactions.

Average W-only changes are negative everywhere under routing. The combined changes are positive but only 1B HF has a corresponding interval excluding zero. Under the fixed treatment W has a smaller cost. The interaction survives with smaller magnitude, and the combined gains remain close to their routed values. Reset makes the separate changes extremely bad. The resulting very large interaction can appear even with a harmful joint update. For example, 7B HF loses 4.54 points for WR despite a 14.26-point interaction. The models are sensitive to mismatch among the parts, with different effects of learning and deploying each. Emphasize absolute performance and the fixed comparison. No general case for resetting individual components or requiring all three at deployment.
