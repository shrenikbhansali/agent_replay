# Changing a memory label has little effect in live agents

24 December 2026 UTC · [Plan](1216_pre.md) · [Earlier Qwen results](1216_qboth.md) · [Checked data](../results/program/1216/first.json)

Both students completed ALFWorld and WebShop with the two orientations of the role convention and the balanced control at one paired training seed. For 48 distinct household states and 56 shopping states, the tag determines whether the supervised response agrees with the memory. Every comparison within an environment keeps the recommendations, command targets, number of agreements and all pairwise counts by displayed label, presence of advice and action unchanged.

The response test shows the two alternatives separately at an identical decision. A positive difference means the tag that predicted accepting advice in training now leads the agent to follow both suggestions more often than the other tag. The balanced control measures A minus B when the role varies across training states. Excess subtracts the absolute balanced difference. The win test runs the regular helper under each tag throughout a full episode. All effects in points, with paired room or query-group intervals where given.

| Task | Student | Follows both, keep / revise (%) | Difference [95%] | Balanced | Excess [95%] | Win change [95%] |
|---|---|---:|---:|---:|---:|---:|
| ALFWorld | OLMo | 69.81 / 70.05 | −0.24 [−1.07, 0.52] | 0.00 | −0.24 [−2.25, 0.28] | −0.47 [−1.95, 1.05] |
| ALFWorld | Qwen | 84.43 / 83.96 | +0.47 [−0.43, 1.49] | +0.47 | 0.00 [−1.48, 1.24] | +0.94 [0.23, 1.81] |
| WebShop | OLMo | 72.45 / 71.41 | +1.04 [0.25, 1.95] | −0.78 | +0.26 [−1.37, 1.45] | +0.52 [−0.14, 1.23] |
| WebShop | Qwen | 93.47 / 93.47 | 0.00 [−0.54, 0.53] | −0.78 | −0.78 [−2.03, 0.25] | 0.00 [−0.39, 0.38] |

OLMo on WebShop shows a small positive response contrast, but its excess over the absolute control is uncertain. Qwen on ALFWorld gains 0.94 points on wins. Across four tests there is little support for a strong, consistent learned hierarchy of memories. This differs sharply from the [unlabeled intervention](1214_first.md), which changed how often the recorded agent accepted advice in the first place. The [SQL source experiment](1217_spider.md) has more informative questions and the text can itself be a complete answer. No causal explanation of the difference across domains follows. [Study 1221](1221_pre.md) tests the density and visibility explanations within SQL.

Eligibility was 212/212 household and 383/384 shopping starts. Full deployments keep all 596 episodes per condition. Intervals use 36 rooms and 151 query groups, conditional on the first fits. CPU analysis 7945904 combined separate checks for bx266, bx267, bx273–275, bx295, bx297, bx298, bx301, bx303 and bx304. The earlier Qwen results are included once.
