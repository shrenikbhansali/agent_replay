# 1198 · Three paired Qwen seeds on the same successful tasks

[Plan](1198_pre.md) · [First comparison](1198_first.md) · [All 24 fits](../results/program/1198/qrepeat.json) · [Behavior under substituted recommendations](1206_first.md) · [No duplicated positions on WebShop](../results/program/1204/shopuni.json).

The OLMo 3 7B collector kept identical weights across both collections. Each of its matched successful histories was replayed with or without the recommendation. Every fresh Qwen3-8B student acted both ways on subsequent tasks. Only the student's seed varies across replications. Collection gains on the original incoming population were 37.50 pp on ALFWorld and 10.94 on WebShop. All estimates below concern subsequent development tasks.

### Gains and losses from using assisted experience

The effects are in points of task success for assisted minus solo collection. Positive values favor the assisted collector's record. The first two contrasts use the same replay display on both records. The third contrasts those effects. The last compares the records as their authors experienced them.

| Replay rule | ALFWorld solo | ALFWorld assisted | WebShop solo | WebShop assisted |
|---|---:|---:|---:|---:|
| Both visible | −11.01 [−19.07, −3.55] | +40.57 [25.96, 53.68] | −15.97 [−21.41, −10.53] | −7.12 [−12.44, −1.29] |
| Both hidden | +37.74 [23.16, 50.57] | −10.06 [−18.03, −2.69] | −4.25 [−7.69, −0.94] | −3.12 [−6.31, 0.00] |
| Hidden effect less visible effect | +48.74 [36.68, 60.12] | −50.63 [−62.54, −39.09] | +11.72 [6.46, 16.87] | +3.99 [−2.91, 10.52] |
| As experienced | −13.21 [−24.42, −2.78] | +1.89 [−5.75, 8.50] | −13.02 [−17.84, −8.31] | −6.51 [−10.13, −3.14] |

Visible replay gives a solo deficit on all three seeds, −16.51, −8.96 and −7.55 on ALFWorld, and −19.01, −16.67 and −12.24 on WebShop. The change when we hide advice is positive at all three seeds on each benchmark. Only the household game changes the ranking. Assisted deployment gives quite different results in the two domains. On WebShop neither displaying nor hiding advice lets this student surpass the solo collector's log.

### Counts, including every failed task

Each entry gives three numbers of completed tasks at paired seeds 1–3. The denominators are 212 household goals and 384 orders per seed per deployment.

| Collection | Replay | ALFWorld solo | ALFWorld assisted | WebShop solo | WebShop assisted |
|---|---|---:|---:|---:|---:|
| Assisted | Visible | 60, 64, 53 | 179, 196, 186 | 58, 67, 81 | 95, 97, 126 |
| Assisted | Hidden | 159, 169, 173 | 156, 171, 158 | 97, 105, 105 | 108, 119, 130 |
| Solo | Visible | 95, 83, 69 | 123, 103, 77 | 131, 131, 128 | 135, 131, 134 |
| Solo | Hidden | 111, 77, 73 | 192, 181, 176 | 112, 122, 122 | 116, 131, 146 |

### Two important limits

1. **WebShop depends on sampling.** The original ten positions per task give 930 lessons and 117 updates per policy. On the first seed, replacing these with 785 nonrepeated positions and 99 updates per policy gives 72 versus 70 solo wins with visible replay, a +0.52 pp difference [−3.72, 4.65]. Assisted deployment gives 103 versus 74, +7.55 [3.81, 11.43]. The same comparison on native rewards gives +.019 [−.025, .062] solo and +.097 [.056, .138] assisted. The solo log previously yielded 131 independent wins on this seed. Shortening and resampling its practice changes the answer. This comparison changes selected examples and update count jointly. It cannot attribute the effect to repetition by itself.
2. **Illegal actions matter.** The assisted-visible learner produces an average of 24.19 off-menu responses per ALFWorld episode when working alone, compared to 2.99 after hidden replay. Errors can accumulate in a single loop. The first-decision [substitution experiment](1206_first.md) produces legal actions in every household case, so that result is separable from late failures. Closed-loop performance with a stronger controller is a separate diagnostic.

Analysis 7934610 used 10,000 paired room or query-group draws crossed with paired seed draws. Intervals condition on one collector and three training seeds. A repeat with distinct student seeds does not constitute new independent data. The no-duplication sensitivity uses jobs 7933156 and 7933275 with analysis 7934609. Neither the prior development panels nor these checks establish the outcomes on published splits.
