# Can a decision rule trained on every success judge its own improvement?

[Protocol](423_referee_pre.md) · [Exact signed test](422_test.md) · [Learning code](../src/rule423.py) · [Estimates before grading](../results/skills/spider/learn348/pair423/audits/estimates.csv) · [Independent grade](../results/skills/spider/learn348/pair423/audits/actual.csv) · [Transfer](../results/skills/spider/learn348/pair423/audits/development.csv)

**Yes for this fixed history.** On the three 7B runs the failed submissions by themselves predict 103, 134 and 134 additional correct answers over voting on the requests the collector failed. The private check found 122, 144 and 144. Each lies within its 95% interval and every lower endpoint exceeds zero. The largest conditional one-sided p-value is 0.000012, also below 0.05 divided by three. The result holds with a 1B selector too. These are the original requests after fitting. They cannot actually be served again.

**No evidence here for a benefit from retrieving demonstrations over using the same trained selector with the direct prompt.** Transfer gains over a structural rule alone were also uncertain. The broader motivation for testing such a rule comes from [the separate generative tasks](445_overlap.md). [Study 448](448_inside_pre.md) applies the idea during an actual change to how the agent solves the task.

### What was randomized?

On 5,747 SQL requests, six old 7B programs proposed queries. Executing them locally gave 277 cases with no eligible answer, 1,865 singletons and 3,605 with at least two different row multisets. We submitted the sole option if present or a fair draw between the top two on pairs. The collector received one bit per actual submission. Three assignment histories use fresh coins on the same requests. Each gave the learner every accepted program and withheld the identity of the option on every failed pair. The identities are the only source of new evidence used for this test.

At each model size train a rank-eight adapter on the successful programs, store the same examples and use their leave-database-out retrieval for scoring the two proposals. Also train on each of two separate database folds to build features for the held-out successes. Learn logistic preferences from these successes. The primary selector uses public execution and alignment features plus likelihoods of the programs with and without retrieval. Weight training uses only the direct prompt. All 52 selectors in each run committed to their decisions before the identities of failed proposals opened.

### Failed requests where the agent would change its mind

Count +1 if the rejected program is the answer chosen by voting and −1 if it is the learned policy's answer. Only disagreements enter. Both can be wrong. In that case the vote for changing the procedure is a fair random sign. If just one solves the request, the sign is exactly the gain. The signed sum and interval were committed in [job 7811836](../logs/ed-credit423-7811836.log) and checked by [job 7811843](../logs/ed-grade423-7811843.log).

| Size | Draw | Learned from | Disagreements on failures | Prediction [95% interval] | Actual improved | Actual harmed | Net correct | Gain on transfer |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 7B | 4231 | 2,165 | 585 | 103 [57, 145] | 162 | 40 | 122 | 56 |
| 7B | 4232 | 2,169 | 606 | 134 [89, 175] | 189 | 45 | 144 | 50 |
| 7B | 4233 | 2,184 | 554 | 134 [91, 173] | 170 | 26 | 144 | 59 |
| 1B | 4231 | 2,165 | 582 | 96 [50, 138] | 156 | 41 | 115 | 54 |
| 1B | 4232 | 2,169 | 602 | 98 [52, 141] | 177 | 52 | 125 | 51 |
| 1B | 4233 | 2,184 | 551 | 147 [105, 185] | 173 | 33 | 140 | 60 |

The all-request gain includes the effect on known successes. At 7B these offsets are +220, +203 and +196. Including them gives an estimated mean gain of 5.74 points on the whole historical queue and an exact mean gain of 5.97 points. Reweighting just the approved decisions as if the agent had been fixed in advance gives +7.18, while using the decisions trained on the opposite database fold gives +4.98. A lookup rule that simply memorizes all approvals would appear to gain 9.48 by the first calculation. Its true historical gain is 4.74, exclusively on the approvals, with zero benefit elsewhere. These diagnostics target different quantities from transfer and from real service.

### Transfer to 28 other databases

Report percentage points on 1,244 development questions with the three runs averaged per request. The intervals resample databases, conditional on these fitted models. All panels reuse 7B candidates. Plurality gets 45.98%, the structural rule 49.76%, the primary rules at both sizes 50.40% and perfect selection from the pair 55.63%. The data have seen repeated development use. Only the comparison against plurality on 7B failed records was primary.

| Contrast | 7B | 1B |
|---|---|---|
| Primary minus plurality | +4.42 [2.62, 6.53] | +4.42 [2.41, 6.76] |
| Structural alone minus plurality | +3.78 [1.83, 6.02] | +3.78 [1.83, 6.02] |
| Primary minus structural alone | +0.64 [−0.24, 1.56] | +0.64 [−0.43, 1.89] |
| Primary minus same scores with frozen model | +0.86 [0.42, 1.29] | +0.78 [0.03, 1.70] |
| Primary minus only direct model scores with structural features | 0.00 [−0.58, 0.48] | −0.19 [−0.55, 0.11] |
| Practice with demonstrations minus primary | −0.19 [−0.73, 0.40] | +0.05 [−0.27, 0.44] |

### Costs

Collecting these records by a fair draw led to 2,165, 2,169 and 2,184 successes against 2,761 from voting throughout. This is an immediate loss of **596, 592 and 577 successes**. The later replay score is hypothetical. The experiment gives no evidence of a net gain over a continuously running incumbent. This is an important limitation and the reason for the [net service target](443_service.md).

[Program](../src/resource423.py) · [Verified cost table](../results/skills/spider/learn348/pair423/usage.csv) · [Job 7811871](../logs/ed-resource423-7811871.log). A D-trained selector uses an average of 544.3 update steps including two fold models and the full model, 2.21 million input and 0.27 million target tokens. Practice with demonstrations uses 3.54 million input tokens. Direct and retrieved readout each score about 11,245 programs across the three models, totaling 3.20 and 4.97 million tokens respectively. The extra unrelated demonstration control scores another 5.13 million. All 18 GPU jobs for the three training regimes and two sizes combined report 4.215 hours inside the model programs. This includes the extra readouts and excludes the earlier generation, CPU executions, scheduling and startup.

[Submitted GPU and CPU sequence](../QUEUE.md). Public fits completed as 7811263, 7811292 and 7811380–7811383. All file receipts were checked before revealing failures and again before opening untried answers.
