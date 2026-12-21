# Testing the two better agents recovers the cost of running the trial

[Protocol](452_feedback_pre.md) · [Previous three-agent comparison](437_results.md) · [Using earlier failures](451_learn_failures.md) · [Implementation](../src/adapt452.py) · [Raw decisions](../results/skills/native435/adaptive452/trials.csv) · [Summary](../results/skills/native435/adaptive452/summary.csv) · [Differences](../results/skills/native435/adaptive452/pairs.csv)

The strong object-density policy alone completes 1,771 of the 2,284 learning requests. The 7B agent with revised weights, memory and search program completes 1,744. In 437 our pilot also tried the original model. Even using the optimal prefix of the learned order in hindsight could only bring mean service to 1,657.42 after that pilot. In 452 try just the two stronger agents with equal probability of either agent or deferral. Do they justify a trial on this same queue?

**Yes for the learned policies in these simulations. No at the proposed 5% threshold for declaring a gain.** On average the pilot costs 8.54 correct answers relative to the density incumbent. Using all successes to learn where to change solver, then revising that ordering as failed votes arrive, gains 32.98 on the 758.08 pending requests. That is a net gain of 24.44 per deployment after the pilot, positive on 46 out of 48 assignments and ranging from −1 to 55. This method picks the prefix with the largest signed vote without requiring a positive lower limit. The flat simultaneous bound never issues a positive lower limit for these changes. Requiring one prevents all the pending gain, for a net loss of 8.54. A rule that fits on all the rejections and approvals at once has the highest mean net gain at 28.17. Its apparent improvement on the same failed votes is optimistic by 15.73 successes on average.

### Whole service, honest estimates and other rooms

Each comparison uses the same 48 assignments on these games, with a mean of 1,525.92 pilot attempts, including 1,177.23 successes. Active policy revisions are at intervals of 32 chosen requests from those without a released success, including deferrals. On each batch the learner commits to its choices on those requests before opening their marks. The control using the whole pilot can see all these marks before making choices. All agents only get one attempted policy per task. For coverage in any given rollout the nominal bound is a randomization statement over possible assignment histories. The realized outcomes come from cached runs in ALFWorld.

| Deployment after the same pilot | Pending vote | Pending gain | Net gain | Service | Transfer change vs density in points [95%] |
|---|---:|---:|---:|---:|---:|
| Density | 0 | 0 | −8.54 | 1,762.46 | 0 |
| Joint 7B | −11.81 | −8.54 | −17.08 | 1,753.92 | −2.85 [−8.14, 3.77] |
| Learn from all successes, maximize votes | 38.29 | 30.98 | +22.44 | 1,793.44 | +2.72 [−0.56, 7.11] |
| Learn from earlier failures only, maximize votes | 33.23 | 27.08 | +18.54 | 1,789.54 | +2.92 [−0.44, 7.26] |
| **Use both, revise order and maximize votes** | **39.77** | **32.98** | **+24.44** | **1,795.44** | **+3.52 [0.40, 7.66]** |
| Use both, revise order and switch at positive score | 31.90 | 34.31 | +25.77 | 1,796.77 | +3.59 [0.29, 7.88] |
| Use both, random order and switch at positive score | 31.71 | 34.17 | +25.62 | 1,796.62 | +3.59 [0.29, 7.88] |
| Use both, fit on entire pilot first | 52.44 | 36.71 | +28.17 | 1,799.17 | +3.59 [0.29, 7.88] |
| Fixed order with flat 5% check | 1.40 | 0.81 | −7.73 | 1,763.27 | +0.06 [−0.02, 0.16] |
| Revised order with flat 5% check | 0 | 0 | −8.54 | 1,762.46 | 0 |

The direct comparison chosen before drawing these assignments is the row in bold minus the fixed-order vote maximizer. Updating the order after batches gained **2.00** pending successes with standard deviation 7.29 and Monte Carlo standard error 1.05. The updating rule did better on 26 assignments, tied twice, and did worse on 20. Against fitting with the complete pilot it lost 3.73 on average. The mean oracle best prefix is worth 38.33 pending completions in the adaptive order versus 36.79 using just successes. Maximizing the votes made the estimates optimistic by 6.79 and 7.31. The fixed-sign policy with adaptive ordering, which does not maximize votes, has conditional mean error zero by the predictable comparison argument. The observed error was −2.42. The whole-pilot sign has no such property. It gained 36.71 actual completions compared to 34.31 for the predictable sign, a useful tradeoff against the optimism in the estimates. For these two signs the transfer rule is identical by design. They transfer their final predictor with all dispositions seen. Its transfer performance is about 76.15%, up from 72.56% under density alone.

Net pilot cost was estimated at 5.90 against density. The pilot lower limit averaged −44.15. The flat combined 95% lower limit for the adaptive vote maximizer was −78.44. That a rule helps on average is a different claim from having convincing support in a single trial. Even the fixed ordering passed only once at 5% and neither passed at 5% divided by 48.

The adaptive maximizer recovered 47.40 pending tasks at a cost of 14.42 previously correct ones. It used 17,373.62 primitive commands over the whole trial on average against 17,499 from density. The whole-pilot fit used 17,359.04. The transfer intervals resample 22 alternative rooms in 10,000 paired draws after averaging the 48 policies per task. They exclude variation in the training inventory and earlier agent selection and do not adjust for the number of methods reported. These same ALFWorld training scenes have informed development before. The official evaluation games remain reserved.

[Simulation](../logs/ed-check452-7812216.log) verified that replay gave identical plans. The [assignment interface](../src/bridge452.py) and [48 records](../logs/ed-roll452-7812219.log) were fixed before [replay and grade](../src/judge452.py) in [7812220](../logs/ed-judge452-7812220.log). [Receipt](../results/skills/native435/adaptive452/assessment.json). The two-agent pilot, learned rule, assignment probabilities and distributions of hits differ from the three-agent study. The comparison to 437 is across procedures. No single change has been isolated as the cause.
