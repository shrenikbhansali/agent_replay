# Does training change how much different memories help?

December 19, 2026 EST · [Design written before generation](439_shared_memory_pre.md) · [Pooled 7B](../results/skills/spider/learn348/refresh363/reps373/sharing439/pooled_7/scores.csv) · [Pooled 1B](../results/skills/spider/learn348/refresh363/reps373/sharing439/pooled_1/scores.csv) · [Verification](../src/pool439.py) · [Exploratory extension](../src/cross458.py)

![Submitted answer accuracy and coverage under different memory assignments](458_comparison.png)

## Changing which calls go together

OLMo-2 Instruct trained on the same 2,271 approved SQL programs in the same order either directly (D) or with three solved examples in the input (M). For each of 1,244 Spider development questions, we used three disjoint sets of three examples each. Each set supplies one greedy and two sampled attempts, yielding a grid of nine candidates. A deployed agent uses three. The experiment generated the full grid to measure the alternatives. Repeated draws reuse the questions.

Shared chooses a row uniformly. Split uses a different row for each column, averaging all six permutations. Every slot has exactly the same distribution of answers, correctness, token cost and validity under both assignments, on each question for a fixed model and draw. This concerns expected token cost. Loading, retrieval, caching and latency can still differ. Coverage counts a question when at least one attempt is correct. We separately evaluate ordered-result plurality and a learned selector fitted per assignment on 1,436 earlier verdicts. A change in the latter includes selector adaptation.

### The clean comparison

Values are percentages or percentage-point differences over three paired runs. The interaction is the gain from splitting after M training minus the gain from splitting after D training. Intervals here resample 28 databases jointly, holding runs fixed. [7B estimates](../results/skills/spider/learn348/refresh363/reps373/sharing439/pooled_7/all.csv) · [1B estimates](../results/skills/spider/learn348/refresh363/reps373/sharing439/pooled_1/all.csv)

| Model and example pool | Coverage gain D | Coverage gain M | Submission gain D | Submission gain M | Submission interaction and marginal 95% interval |
|---|---:|---:|---:|---:|---:|
| 7B retrieved | 5.27 | 1.12 | 3.92 | 0.55 | −3.37 [−4.04, −2.71] |
| 7B random | 4.95 | 1.10 | 3.57 | 0.87 | −2.70 [−3.45, −1.99] |
| 1B retrieved | 2.55 | 1.01 | 2.07 | 0.75 | −1.32 [−1.99, −0.66] |
| 1B random | 2.07 | 0.80 | 1.68 | 0.59 | −1.09 [−1.64, −0.55] |

At 7B with retrieval the submission interaction was −3.60, −2.81 and −3.68 across the three draws. A [simultaneous sign multiplier interval](../results/skills/spider/learn348/refresh363/reps373/sharing439/pooled_7/simultaneous.csv) across the twelve specified 7B contrasts gives [−4.28, −2.46]. The fixed vote interaction is −2.83. Coverage changes by −4.15 [−4.90, −3.42], with 0.79 points recovered through a relative reduction in missed opportunities. Selection cannot explain the coverage difference.

The **effect of training with examples** is +2.32 [0.36, 4.06] for shared and −1.05 [−3.27, 0.88] for split at 7B. The latter interval crosses zero. The same training improves the average individual call by 0.60 points in either case. At 1B training helps both ways, by 4.62 and 3.30. The reproducible observation is attenuation. A universal sign reversal would overstate the result.

### What produced the earlier comparison?

For the path specified in the [design](439_shared_memory_pre.md), each entry below is the submission effect of M training minus D training. From left to right we replace greedy decoding for the last two calls, average assignments, switch to shared examples, then always choose the first set. The decomposition depends on this path.

| Model and pool | Greedy split | Fixed split with sampling | Random split | Random shared | First set shared |
|---|---:|---:|---:|---:|---:|
| 7B retrieved | −2.87 | −1.10 | −1.05 | +2.32 | +3.35 |
| 7B random | −2.38 | +0.19 | +0.28 | +2.98 | +3.56 |
| 1B retrieved | +0.38 | +2.87 | +3.30 | +4.62 | +4.31 |
| 1B random | +1.34 | +5.25 | +4.30 | +5.39 | +4.64 |

For 7B retrieval, the shared versus split step accounts for 3.37 of the earlier 6.22 points. Independent row draws with replacement give coverage of 58.24% for D and 58.43% for M, between the shared and split values in each case. The similarity for random examples weakens explanations that require matching related skills.

## Study 458. Do changes to weights and retrieval substitute for one another?

This analysis was designed after seeing 439. It reuses the full panels without generating or fitting anything. Independently of memory assignment, assign an adapter to call one and a second adapter to calls two and three. Average the six ordered pairs of distinct optimizer draws. Either choose DD or MM with equal probability, or choose DM or MD with equal probability. Every condition now has **the same marginal answer distribution per question and per slot**, including the distribution over trained models. Agreement is computed from ordered execution fingerprints and ties go to the first eligible call. The script reproduces the historical fixed votes on unmixed panels.

| 7B retrieved | Correct per call | Coverage | Correct by vote | Any executable |
|---|---:|---:|---:|---:|
| Same training, shared examples | 46.43 | 56.56 | 51.81 | 89.39 |
| Same training, split examples | 46.43 | 59.56 | 53.49 | 91.72 |
| Mixed training, shared examples | 46.43 | 60.06 | 53.69 | 92.12 |
| Mixed training, split examples | 46.43 | 61.37 | 54.20 | 92.83 |

Mixing training contexts adds 3.50 coverage points under sharing and 1.80 under splitting. The difference is **−1.70 [−2.06, −1.37]**. The corresponding interaction for voting is −1.17 [−1.53, −0.83]. Both interventions together still give the highest coverage among these four matched conditions. The effects overlap. A simple greedy D agent using disjoint triples already gets 54.31% by vote and 55.39% with its selector. This factorial control establishes no win over the best fixed agent.

| Pool | Coverage interaction | Vote interaction |
|---|---:|---:|
| [7B retrieved](../results/skills/spider/learn348/refresh363/reps373/sharing439/cross458/7_near.csv) | −1.70 | −1.17 |
| [7B random](../results/skills/spider/learn348/refresh363/reps373/sharing439/cross458/7_rand.csv) | −1.68 | −0.92 |
| [1B retrieved](../results/skills/spider/learn348/refresh363/reps373/sharing439/cross458/1_near.csv) | −1.02 | −0.89 |
| [1B random](../results/skills/spider/learn348/refresh363/reps373/sharing439/cross458/1_rand.csv) | −0.66 | −0.52 |

### What if every query executes?

Keep the original denominator, giving zero weight to observations outside each subset. The subset is constant across compared assignments within each draw or pair. It depends on potential executions, so it cannot estimate the effect of forcing validity with constrained decoding.

* In the one-adapter 7B comparison, at least one program runs in every panel for 70.26% of question–draw pairs. These contribute −2.10 of −4.15 coverage points. All 18 underlying outputs execute in 37.94% of pairs. They contribute −0.78 [−1.30, −0.41] to coverage and −0.40 to voting.
* In the two-adapter comparison, the all-executable subset is 37.81%. It contributes −0.38 [−0.57, −0.23] to coverage and −0.15 to voting. The interaction in whether any proposal executes is itself −1.62 points. Subtracting that from the coverage interaction would give a misleading attribution because those outcomes can co-occur.

These are exploratory, marginal intervals. The unit of resampling remains the database. The analysis cannot distinguish shared syntax errors from shared interpretations, demonstrate a change in reasoning mechanisms, or show that independent generations will reproduce the same result. Confirm with new tasks, separate model families and streams, controlled validity and semantic error annotations.

[Study 439 job 7B](../logs/ed-pool4397-7841800.log) · [1B](../logs/ed-pool4391-7841801.log) · [Study 458 job](../logs/ed-cross458-7841832.log) · [Plot source](../src/figure458.py)
