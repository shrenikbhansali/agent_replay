# Holding exposure fixed still leaves a 20.81-point difference in game completion

21 December 2026 · [Design](855_pre.md) · [Checks](855_checks.md) · [7B results](../results/program/859/A7/123/paired.csv) · [Subgroups](../results/program/859/A7/123/orientation.csv) · [Per-view results](../results/program/859/A7/123/means.csv) · [Effects](../results/program/859/A7/123/effects.csv) · [Scorer](../src/stats859.py)

**The same effect seen in tool calls survives through action and observation loops in ALFWorld.** Each rehearsal slot presents its goal twice in the same update, once with the current list of procedures and once with three retrieved examples. For one assignment both appear together. For the other they appear separately. Every optimizer step contains the same number of all four displays. This intervention changes *which goals* see each combination. We then test success under every display. A single generated command enters a fixed controller which interacts with the public text game for up to 50 actions. The agent chooses a procedure, object and destination. The controller handles subsequent navigation and interactions. The allowed command grammar remains available even without the displayed menu.

### Main result at 7B

| Histories compared | Match | Conflict | Difference (points) | Uniform deployment | Balanced rehearsal |
|---|---:|---:|---:|---:|---:|
| Carry separate weights through all five transitions | **73.01** | **52.20** | **20.81 [19.42, 22.25]** | 62.60 | **72.19** |
| Change only the last update from the same prior weights | 73.19 | 55.50 | 17.69 [16.52, 18.91] | 64.35 | 72.19 |

Matched and conflicting refer to whether the display at evaluation matched the pairing used to rehearse the skill in the current release. They are retrospective contrasts. They require knowing the correct skill, which the agent never sees. Uniform deployment averages all four views of each question without identifying a match. The last column uses the same uniform deployment but practices each association on half of the incoming and half of the earlier slots in every step. It requires no knowledge of request age at serving time. Its 9.59-point advantage over the full-history mean is specific to these two strongly structured histories. It does not imply superiority over ordinary random replay.

* In one trajectory each incoming skill sees the aids together and earlier skills see them separately. The second trajectory reverses this assignment. A skill's assignment changes when it becomes earlier. The same experiment from a common prior checkpoint controls for different earlier trajectories. The markers of each age group are used for training and scoring only.
* Incoming and earlier groups, release transitions within orders and the three curricula receive equal weight. There are 1,260 incoming and 3,780 earlier assessments from the same **504 games in 55 rooms**. The interval uses 10,000 paired room resamples, conditional on the fitted histories and curricula. Prior development games informed our design. No official results or independent game reserve are included.
* All three order-specific contrasts are positive, at 22.43, 19.57 and 20.42 points. The advantage averages **29.96, 29.22, 17.06, 18.61 and 9.18** points across the five successive transitions. It is substantial at the final transition but smaller. The number of skills, composition of replay and task mix also change.
* Earlier games give +21.73 points and arriving games +19.88. For goal triples absent from training at that release the differences remain +18.91 and +17.93. At 15 actions the aggregate difference is +16.77 [15.34, 18.38]. Correct procedure gives +31.45 [30.36, 32.75] and exact full command +24.12 [22.56, 25.78]. A task can fail even if the proposed command is correct.

### What hides the effect?

| Skill and history | Neither | Menu | Examples | Both |
|---|---:|---:|---:|---:|
| Incoming, together | 73.17 | 42.78 | 70.16 | 70.79 |
| Incoming, separate | 24.52 | 70.95 | 71.03 | 68.97 |
| Incoming, balanced | 70.08 | 68.65 | 70.95 | 69.68 |
| Earlier, together | 75.20 | 31.04 | 72.88 | 73.97 |
| Earlier, separate | 32.18 | 73.97 | 74.96 | 75.07 |
| Earlier, balanced | 74.96 | 73.87 | 74.99 | 74.34 |

Averaging over both menu states, balanced rehearsal improves on the two full histories by 16.51 [14.82, 18.27] points without examples on incoming games and 21.32 [19.48, 23.35] on earlier ones. With examples, the same contrasts are +0.08 [−0.78, 0.87] and +0.44 [−0.16, 1.04]. We have no precise equivalence test for aided performance.

In a [separate diagnostic](../results/program/877/A-7-123/effects.csv) at the last release, if displays were drawn independently and only successes kept, 55.50% of retained observations would exhibit the rehearsed association. The displacement from independent pairing under the successful frequencies within request is 6.62 [5.62, 7.85] points. That calculation weights earlier games by their actual prevalence. The contrast above gives equal weight to incoming and earlier groups.

[First 1B curriculum](../results/program/859/A1/1/paired.csv) gives 69.79% versus 46.73%, a 23.07 [20.79, 25.55] point difference. The one-transition difference is 21.98 [20.08, 23.97]. The three-order 1B, fixed-list order and command serialization studies are separate checks.

### Replication at 1B

[CPU 7860116](../logs/ed-full859A1123-7860116.log) verified the [three-order result](../results/program/859/A1/123/paired.csv) after all 15 histories passed game replay. The familiar pairing reaches **67.31%** completion and the opposite 45.41%, a difference of **21.90 [20.28, 23.62] points**. Changing only the most recent update yields 67.71% versus 47.78%, +19.93 [18.58, 21.36]. Uniformly averaging all four deployments gives 65.24% under B and 56.36% for X and Y. Across the three orders the differences are 23.07, 20.64 and 22.00 points. Every one of the 15 transition effects is positive, averaging 30.26, 28.57, 17.63, 21.73 and 11.33 across releases.

For earlier games the effect is +19.44 and for incoming games +24.37 points, compared to +15.59 and +22.48 where the goal triple was absent from teaching. Procedure choice changes by 35.94 [34.67, 37.36] points, complete commands by 25.58 [23.72, 27.55] and success by 15 actions by 17.84 [16.17, 19.73]. These are the same development games as the 7B study, under one initialization per size.

At the final release, retaining only successful games yields a 55.61% match frequency and an excess over independent re-pairing of 6.68 [5.48, 8.16] points. This [separate diagnostic](../results/program/877/A-1-123/effects.csv) again uses the actual traffic share of each age.
