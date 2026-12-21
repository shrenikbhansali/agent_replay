# Rehearsing some automated decisions

20 December 2026 · [Protocol](540_pre.md) · [Training budgets](../results/program/540/olmo7_1.json) · [Rollout means](../results/program/542/olmo7/bank1/URACFKJDLSV_all/means.csv) · [Contrasts](../results/program/542/olmo7/bank1/URACFKJDLSV_all/comparisons.csv) · [Mixture curve](../results/program/542/olmo7/bank1/URACFKJDLSV_all/mixtures.csv). OLMo 2 7B Instruct, one training draw. These 840 games were used to develop the hypothesis.

Each row keeps 1,056 unique training commands over two passes, with 132 updates. Raise the quota of commands from decisions on which the cross-fitted procedure fires. Draw up to q for each selector, or reserve the same aggregate count by domain with a simple lottery. The remaining actions stay identical within each pair. P and H report the equal-domain mean percentage of full successes, respectively unaided and with the original executable procedure.

| Quota | Reserved commands, home / grid / shop | Grouped P / H | Lottery P / H | Grouped minus lottery H, points [paired 95% interval] |
|---|---|---:|---:|---:|
| 1 | 17 / 4 / 4 | 35.3 / 60.2 | 35.1 / 58.5 | +1.69 [0.64, 2.97] |
| 4, primary | 65 / 14 / 16 | 45.8 / 60.5 | 44.2 / 58.8 | +1.70 [−0.06, 3.54] |
| 12 | 170 / 30 / 48 | 53.2 / 59.2 | 51.6 / 57.9 | +1.32 [−0.61, 3.30] |

The primary grouped and lottery variants used 1,460,824 and 1,458,570 padded token positions, 14,392 and 14,398 target tokens. Grouping changes both assisted and unassisted performance by similar amounts. Their difference of differences is +0.07 [−2.32, +2.83]. The q = 1 pattern is secondary with multiple comparisons. Intervals are conditional on these fitted readers and the chosen cluster definitions.

The full range of delegation matters more than grouping. Practicing only residual decisions gave 26.8 / 58.4. Uniform sampling gave 54.9 / 58.4. The q = 4 grouped condition gained 2.13 assisted points [−0.50, 5.05] against uniform while losing 9.03 unaided [−12.12, −5.94]. The point estimates cross if the procedure is unavailable on about 19% of whole episodes. This calculation is an interpolation across complete rollouts. The experiment did not simulate partial withdrawal. Unrestricted training on all examples, with 326 updates, scored 61.7 / 61.3.

A practical learner should keep a broad old sample and expose both regimes. Prioritize the prospective comparison with uniform reservoir replay, include a higher-spend comparator, and measure which changes matter as the system and environment actually evolve. There is no basis here for a universal quota or a free advantage from delegation.
