# Reliable access improves more than coverage

22 December 2026. [944 plan](944_pre.md) · [five-model report](../results/program/944/five.json) · [forecast verification](../results/program/946/five.json) · [paired heterogeneity](../results/program/949/sgd5.json). CPU 7879637–39. First history 94301 after balanced acquisition. All 730 calls in 320 development dialogues. Values in percentage points weight the five fixed fitted agents equally. Intervals resample dialogues and repeat the same draw across agents. Matching is within a model and history, without pooling the underlying proposals across agents.

Each four-attempt collector tries a request alone (D), with methods (F), with two retrieved demonstrations (R) and with both (L). Keep verified successes and train once. T assigns each unit of loss to the display that succeeded. I matches the two marginal aid counts separately per request and breaks their dependence. U spreads each request's same total verified credit uniformly over the four displays. In each treatment comparison, inputs, recovered answers, optimizer steps and membership agree. I and U can apply loss to a context in which the original model failed.

| Agent | Parent D | T D | I D | U D | U − T on D | U − T on L | U − T on all four | U − T on any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B |52.33|64.25|67.67|73.29|9.04|1.51|11.78|−0.82|
| Granite 3.3 8B |87.67|91.37|93.29|95.48|4.11|2.05|4.52|1.78|
| OLMo 2 7B |52.74|62.88|64.79|69.73|6.85|1.37|9.18|−0.14|
| OLMo 2 13B |58.49|64.79|68.22|76.44|11.64|1.23|13.29|0.96|
| OLMo 3 32B |65.48|76.30|78.08|81.51|5.21|0.68|7.95|−0.82|
| Equal model |63.34|71.92|74.41|79.29|7.37|1.37|9.34|0.19|

Compared with T, U adds **7.37** [6.05, 8.77] unaided points, **9.34** [8.02, 10.71] on the intersection and **0.19** [−0.41, 0.81] on the union. Its unaided gain is 8.66 [6.93, 10.39] on nonempty calls novel versus all preceding pools and 9.30 [7.60, 11.01] on multi-argument calls. The ten-service bootstrap for unaided U − T gives [4.32, 11.00]. I contributes +2.49 [1.68, 3.35] unaided and +2.85 [2.05, 3.66] on the intersection.

**The parent matters.** T itself adds 8.58 [7.21, 9.97] unaided and 2.27 [1.36, 3.19] to the union over the unchanged parent. On [APIGen](939_results.md) the same comparison also improves D (+5.32 pp) while the change to the union is smaller and less certain (+0.54 pp [−0.37, 1.58]). Do not claim that ordinary self-training generally degrades the model or that the agent only redistributes existing answers. A stable aggregate union across four greedy prompts can hide wins and losses on different requests. In these dialogue data the unaided U − T advantage is 26.49 pp in the subgroup the frozen parent could solve only with assistance, 11.31 pp in the subgroup where all four attempts failed, and −0.64 pp in the subgroup that was already correct unaided but failed under some other display. Subgroup membership is measured on the pre-update agent’s development answers, which were unavailable to the learner.

**A negative control for storytelling.** All ten [pre-computed](946_pre.md) model-by-comparison signs agree, but a constant positive forecast gives the same signs. Mean absolute error for the predicted U − T unaided effect is 1.79 pp, compared to 1.57 for the simpler proportion of requests recoverable only with assistance, 2.96 for a constant, and 1.69 for recoverable with both aids. For I − T the errors are 0.73 for the credit model, 0.64 for a mixed-success count, 0.68 for a constant. There is no strong basis to claim a distinctive quantitative law.

Next require replications, one attempted call, stripped-context training, simple display randomization, and changed interfaces. All five agents here were tested on the same menus, and three share model lineage beyond a single scale. These are exact invocation scores on the training partition of a public corpus. Do not equate them with end-to-end task success.
