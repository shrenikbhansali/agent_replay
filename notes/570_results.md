# When the agent supplies its own training examples

20 December 2026 • [Planned readout](570_pre.md) · [Learning protocol](560_pre.md) · [Independent verifier](../src/owncheck561.py) · [Aggregation](../src/online570.py) · [Frozen reference](571_pre.md)

**Updating after wins reduced first-attempt success against a strong frozen start on both models.** This observation is specific to these learning rules, a single interleaved history, the first training draw and the chosen warm start. Different policies earn different data. A difference between them estimates a whole system effect, including that feedback loop.

At the start of each block, the agent uses the state inherited from earlier games. We grade the first attempt on every one of its 400 requests and reproduce the trajectory independently on CPU. A successful experience can change the actor through practice, the memory through a new case and the controller through a refitted list of executable operations. F freezes all three throughout. U uses uniform sampling and G gives greater priority to training commands that the current model and deployed helpers would have difficulty producing. Only the learner's **own full successes** can supply fresh training commands. The warm initialization was trained with demonstrations. This is a study of self-training after that initialization.

## First attempts

Each domain gets one third of the weight. Each block contains 96 ALFWorld, 112 BabyAI and 192 WebShop games. The primary comparison uses blocks 2–6, equivalent to 480, 560 and 960 requests. The first 400 requests are shared at initialization and included in the all-block column. See [7B receipts](../results/program/570/olmo7/bank1/I/UG/warm/verified.json) and [1B receipts](../results/program/570/olmo1/bank1/I/UG/warm/verified.json) from CPU jobs 7848498 and 7848449.

| OLMo 2 Instruct | Policy | Block 1 | 2 | 3 | 4 | 5 | 6 | Blocks 2–6 | All |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B | F | 57.86 | 60.66 | 56.92 | 56.15 | 57.22 | 54.46 | 57.08 | 57.21 |
| 7B | U | 57.86 | 55.26 | 54.79 | 52.83 | 52.63 | 51.12 | 53.32 | 54.08 |
| 7B | G | 57.86 | 57.61 | 54.49 | 53.42 | 54.99 | 52.73 | 54.65 | 55.18 |
| 1B | F | 47.94 | 48.51 | 46.33 | 44.39 | 45.86 | 45.36 | 46.09 | 46.40 |
| 1B | U | 47.94 | 44.67 | 42.81 | 44.15 | 48.93 | 42.76 | 44.66 | 45.21 |
| 1B | G | 47.94 | 45.49 | 41.89 | 37.03 | 42.78 | 40.58 | 41.55 | 42.62 |

Paired differences below are percentage points. Brackets are descriptive 95% intervals from 10,000 resamples of the 54 rooms, 20 grid seeds and 191 shopping query groups in blocks 2–6. Using 28 levels instead of 20 seeds changes the 7B G minus U interval to [−0.04, +2.74] and the 1B interval to [−4.81, −1.52]. Neither procedure samples new training trajectories. [7B effects](../results/program/570/olmo7/bank1/I/UG/warm/effects.csv) · [1B effects](../results/program/570/olmo1/bank1/I/UG/warm/effects.csv)

| Model | Change | ALFWorld | BabyAI | WebShop | Equal-domain mean |
|---|---|---:|---:|---:|---:|
| 7B | U − F | −8.75 | −1.07 | −1.46 | −3.76 [−5.80, −1.79] |
| 7B | G − F | −5.62 | −0.54 | −1.15 | −2.44 [−4.28, −0.69] |
| 7B | G − U | +3.12 | +0.54 | +0.31 | +1.32 [−0.02, +2.74] |
| 1B | U − F | −5.42 | +1.96 | −0.83 | −1.43 [−3.16, +0.27] |
| 1B | G − F | −10.21 | −1.43 | −1.98 | −4.54 [−6.49, −2.54] |
| 1B | G − U | −4.79 | −3.39 | −1.15 | −3.11 [−4.74, −1.55] |

The main loss is in household games. At 7B, U solves 24 that F misses but loses 66 that F solves. G rescues 24 and loses 51. At 1B those counts are 43 and 69 under U and 34 and 83 under G. The raw number of illegal decisions is a poor guide. On the 1B household games G reduces invalid commands per request from 5.14 to 1.83 while increasing mean steps from 30.53 to 34.45 and losing 10.21 points.

## Cost and support

All four learners completed the six updates, including the final update after the last acquisition block. Each selected 576 old and 1,728 fresh command slots across the stream, then used two passes and 288 optimizer updates. No within-pool replacement was needed for these policies. Different stages can reuse data. Selection scoring includes both passes over candidate commands for all policies, even where a production version could omit one. Wall and audit seconds sum recorded stages, including the shared initialization for each arm. They exclude queueing. [7B ledger](../results/program/570/olmo7/bank1/I/UG/warm/ledger.csv) · [1B ledger](../results/program/570/olmo1/bank1/I/UG/warm/ledger.csv)

| Policy | Environment commands | Eligible | Calls | Prompt tokens | Generated | Training input | Training output | Scored padded positions | Wall s | CPU check s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B U | 21,614 | 6,703 | 11,939 | 8,453,345 | 75,280 | 2,539,316 | 34,058 | 12,860,058 | 3,322 | 1,043 |
| 7B G | 20,860 | 6,736 | 11,794 | 8,367,079 | 74,058 | 2,532,634 | 33,310 | 12,884,622 | 3,622 | 1,034 |
| 1B U | 27,234 | 5,502 | 14,840 | 11,018,077 | 104,762 | 2,743,482 | 35,172 | 11,948,398 | 1,482 | 1,096 |
| 1B G | 28,559 | 5,365 | 14,882 | 11,243,968 | 98,924 | 2,762,504 | 33,404 | 11,822,974 | 1,505 | 1,128 |

## Consequence

The sign of G minus U changes with model size. G fails the criterion of improving over freezing. The [supervised panels](564_results.md) used a common archive and separate probes, so contrasting their headline gain with the first attempts here would conflate **who generated the data** with **which requests are graded**. Use the same fresh probes for both histories. Compare changing only the weights or only the external state before attributing the loss to a particular component. Keep repeated tasks separate, even if the final policy improves on them. Absolute success uses a local interface and fresh training-source episodes. None of these numbers estimates full benchmark performance.

## Which update causes the loss at 7B?

[Five-policy receipt](../results/program/570/olmo7/bank1/I/UGKM/warm/verified.json) · [Same-block effects](../results/program/570/olmo7/bank1/I/UGKM/warm/effects.csv) · CPU job 7848867. All conditions below are independent adaptive paths after the same first block. K updates weights using uniform sampling and leaves the initially installed memory and rules unchanged. M updates memory and recalibrates rules while the initial weights stay frozen. K may compute fitted lists as a diagnostic, but never deploys them. U updates both.

| Active updates | ALFWorld % | BabyAI % | WebShop % | Mean % | Mean change from F, points |
|---|---:|---:|---:|---:|---:|
| None, F | 77.08 | 60.00 | 34.17 | 57.08 | — |
| Weights only, K | 72.71 | 59.82 | 33.96 | 55.50 | −1.59 [−3.26, −0.002] |
| External state only, M | 75.42 | 58.93 | 33.85 | 56.07 | −1.02 [−2.33, +0.26] |
| Both, U | 68.33 | 58.93 | 32.71 | 53.32 | −3.76 [−5.80, −1.79] |

Updating both with uniform replay underperforms changing only weights by 2.17 points [−3.73, −0.56] and changing only external state by 2.74 [−4.76, −0.90]. With G those differences are −0.85 [−2.24, +0.57] and −1.42 [−3.25, +0.28]. This makes freezing either component a serious baseline. The four-way difference U − K − M + F is −1.16 points as an exploratory point estimate on the observed paths. A difference between paths includes changes in the learning data. The same-state interventions in [565](565_results.md) answer a different question.

## Scale changes the comparison

[1B five-policy receipt](../results/program/570/olmo1/bank1/I/UGKM/warm/verified.json) · [Effects](../results/program/570/olmo1/bank1/I/UGKM/warm/effects.csv) · Job 7848916. For 1B, K has 46.04%, 56.25% and 33.75% success across home, grid and shop respectively. M reaches 40.00%, 55.00% and 32.19%. K averages **45.35%** against M **42.40%**, U 44.66%, G 41.55% and F 46.09%. Relative to F, K changes success by −0.74 points [−2.35, 0.82] and M by −3.70 [−5.55, −1.75]. Under M, the external memory supplies 10.74 actions per ALFWorld game on average, compared with 2.14 under K.

The observed-path interaction U − K − M + F is approximately +3.0 points at 1B and −1.16 at 7B. It would be premature to claim a general interaction between the two kinds of update from these divergent paths. No adaptive arm has earned a first-attempt improvement over freezing in this experiment. The [recurring evaluation](572_results.md) separately tests whether the final policies transfer to requests outside their own feedback stream.
