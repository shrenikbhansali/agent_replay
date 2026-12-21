# Does the effect survive a change of stream?

[Plan](344_orders_pre.md) · [Collector](../src/orderfit.py) · [Independent replay](../src/ordercheck.py) · [Scores](../src/orderstats.py) · [Tables](../src/afterorders.py)

Each setting has eight further shuffles of the original stream, each with four rounds and one submitted workflow per training request. Both collectors use exactly the same public input and normalization in each shuffle. The extra approvals column counts how many more requests B solves in the stream than P. Terminal exact success on separate development requests is in percent, all differences are in percentage points. HF denotes the Hugging Face domain and MM denotes multimedia. The unit of task grouping is the reference tool set. Intervals resample groups and orders independently. They describe the observed task families and training orders. We repeatedly study these same development examples.

- Own gain compares each collector on its own history.
- History trains fresh positive-only recipients on the two archives. Equal count additionally balances the number of successes in each round. Count + length balances within round and required tool count. The same draw of the matched subsets is kept within a repetition. These estimates include variation in that draw.
- Interaction is the advantage of B over P as a source for a binary learner, less that advantage for a positive learner.

| Collector | Extra approved | P (%) | B (%) | Own gain | History | Equal count | Count + length | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/orders344_1_h_8_groups.csv) | 90.2 | 31.61 | 40.91 | 9.30 [6.79, 11.91] | 6.29 [4.15, 8.55] | 5.13 [3.26, 7.08] | 4.91 [3.10, 6.86] | -5.50 [-8.28, -2.78] |
| [7B HF](../results/skills/graphs/orders344_7_h_8_groups.csv) | 54.0 | 39.57 | 45.66 | 6.08 [3.63, 8.55] | 4.85 [3.12, 6.60] | 3.89 [2.35, 5.44] | 3.34 [1.82, 4.92] | -5.03 [-7.18, -2.95] |
| [1B MM](../results/skills/graphs/orders344_1_m_8_groups.csv) | 27.2 | 57.42 | 59.93 | 2.51 [-0.15, 5.20] | 1.53 [-0.06, 3.14] | 1.07 [-0.32, 2.40] | 0.89 [-0.52, 2.25] | -1.67 [-3.82, 0.37] |
| [7B MM](../results/skills/graphs/orders344_7_m_8_groups.csv) | 22.1 | 62.85 | 66.63 | 3.78 [1.29, 6.34] | 1.76 [0.37, 3.18] | 1.39 [0.08, 2.75] | 1.01 [-0.20, 2.30] | -2.51 [-4.51, -0.54] |

| Orders with a positive contrast | Own gain | History | Equal count | Count + length | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1B HF | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 0 / 8 |
| 7B HF | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 0 / 8 |
| 1B MM | 8 / 8 | 7 / 8 | 7 / 8 | 6 / 8 | 1 / 8 |
| 7B MM | 8 / 8 | 8 / 8 | 8 / 8 | 6 / 8 | 0 / 8 |

There is clear evidence of better success archives on HF, including after round and length matching. All sixteen corresponding size and order cells are positive. Training on failures at the recipient makes the differences between the two original collectors smaller. That negative interaction is consistent with partial substitution between information in accepted workflows and the rejection log. It does not imply the information is identical. MM is weaker. Every full-path comparison is positive there, but both matched contrasts have intervals spanning zero in at least one setting. The same issue matters for claims about [weight-only transfer](339_results.md).

For audit, each linked summary has matching files ending in orders.csv and cases.csv. The original order is excluded from all eight-order results.
