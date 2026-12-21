# Which agent should explore the room?

[Task and split](435_native_pre.md) · [Joint update](436_native_policy.md) · [Routing and test](437_native_routing_pre.md) · [Simulation](../src/execute437.py) · [Individual assignments](../results/skills/native435/routing437/outcomes.csv) · [Policy means](../results/skills/native435/routing437/summary.csv) · [Fixed agents](../results/skills/native435/routing437/direct.csv).

**A simple memory is a strong incumbent.** The agent that first inspects locations where past searches saw many objects completed 77.54% of the trial rooms and 72.56% of the separate transfer tasks. The joint 7B procedure completed 76.36% and 69.72%. Learning which of these two to run improved the results on pending requests. On separate rooms, the direction still favors routing but a paired interval includes zero. Trying the original language model on a quarter of the tasks was expensive.

### Fixed agents

The original agent completed 283 of 534 bootstrap episodes. We exposed only 805 first views, from the successful episodes. They supplied 3,271 practice comparisons including 429 for the specific target. The new agent trains an adapter, uses a memory of those observations and writes 48 conditional adjustments to the relative priority of places to inspect. We tested all three agents on 2,284 tasks from 68 rooms and transferred to 667 tasks in 22 other rooms. The filtered ALFWorld training games, ten-command cap and fixed executor emphasize object search. Official splits are reserved. This is not a full ALFWorld benchmark score.

| Solver used from the start | Trial solved | Commands | Transfer solved | Commands |
|---|---:|---:|---:|---:|
| Original 7B | 1,243 | 18,874 | 337 | 5,608 |
| Joint 7B | 1,744 | 17,532 | 465 | 5,184 |
| Object density from past views | 1,771 | 17,499 | 484 | 5,261 |

### A routing rule learned from every pilot success

The reference here is the original 7B. Each trial randomized the three solver assignments and deferral with equal probability. The method learned to choose from the successes alone before seeing what failed or remained. The router uses only information available at the start of each search. It proposes either the updated agent or the memory control. Each method below keeps the same pilot service, 1,192.25 successes on 1,717.25 attempts on average, and has 566.75 requests still to serve. All values average twelve assignments to the same episodes. Gain and loss are changes from the original on pending requests. Service includes all 2,284 tasks.

| Deployment on pending requests | Helped | Hurt | Net | Service | Transfer % | Transfer difference from density in points [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 1,503.25 | 50.52 | −22.04 [−27.98, −15.91] |
| Joint | 147.08 | 24.33 | 122.75 | 1,626.00 | 69.72 | −2.85 [−8.15, 3.69] |
| Density | 148.08 | 18.08 | 130.00 | 1,633.25 | 72.56 | 0 |
| Switch when predicted better | 160.33 | 8.92 | 151.42 | 1,654.67 | 74.28 | +1.71 [−2.02, 6.47] |
| Always use proposed replacement | 164.17 | 11.33 | 152.83 | 1,656.08 | 74.69 | +2.12 [−1.60, 6.80] |
| Ranked, flat boundary | 161.17 | 9.25 | 151.92 | 1,655.17 | 74.35 | +1.79 [−1.93, 6.51] |
| **Ranked, sloped boundary** | **152.83** | **7.17** | **145.67** | **1,648.92** | **73.28** | **+0.71 [−3.02, 5.57]** |

Each deployment made at most one attempt per task. The grader spent 69,958 commands on 8,853 simulated counterfactual episodes across the trial and transfer sets. Under the primary sloped rule an actual trial would spend 17,782.25 commands on average, including 13,536.33 in the pilot. All 12 decisions passed the 5% test against the original and the sensitivity at 5% divided by twelve. Their one-sided lower predictions ranged from 70 to 108 extra successes. All 12 observed gains, from 111 to 163, were above their respective lower limits. The mean best attainable gain with hindsight over all prefixes was 154.17. The primary transfer comparison with the original is +22.75 points [17.95, 28.13]. Intervals resample the 22 rooms in 10,000 paired draws after averaging the assignments per question. Both study and analysis are conditional on the same bootstrap agent and game inventory.

### Why the decision criterion matters

Using density as reference, the two possible replacements are the original and the joint agent. The primary rule approved a prefix once in twelve trials at 5%, for a gain of 10 in that trial, and never at 5% divided by twelve. Always using the favored replacement lost 3.25 pending successes on average. Switching only at positive margins gained 21.42, with no confidence requirement. Maximizing the unpenalized vote gained 21.58 without the check and zero with it. The evidence for a switch on any given deployment can be weak even when average improvements are material.

The stronger fixed agent would solve 1,771 tasks from the start. Even the best prefix against the original with knowledge of all pending outcomes averages only 1,657.42 after this pilot. The gap is an opportunity cost incurred during learning. Against the original solver the same primary experiment gained 405.92 in total. A useful next design would start with density as incumbent, drop the original from the trial, and learn from both successes and earlier failures.

### Reproducibility

The [private runner](../src/execute437.py) checked all ten shards 7811916–7811925 after restoring the registered order by ID. See [the job record](../QUEUE.md) for the original failed ordering check. [Public releases](../logs/ed-release437-7812094.log) contain 1,155–1,216 approvals. The [orders](../logs/ed-trial437-7812095.log) were fixed before [the choices](../logs/ed-choose437-7812123.log). [Grading](../logs/ed-grade437-7812124.log) reproduced all assignment, ordering, vote, solver-equivalence and cost checks. [Receipt](../results/skills/native435/routing437/assessment.json).
