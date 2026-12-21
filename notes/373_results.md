# A weight update can improve individual attempts and reduce coverage

[Discovery](368_results.md) · [Independent runs](373_overlap_pre.md) · [Policies](374_select_pre.md) · [Averages](../src/repsummary.py) · [Per seed](../results/skills/spider/learn348/refresh363/reps373/summary/perseed.csv) · [1B](../results/skills/spider/learn348/refresh363/reps373/summary/effects_1.csv) · [7B](../results/skills/spider/learn348/refresh363/reps373/summary/effects_7.csv) · [Simultaneous sensitivity](385_joint_pre.md) · [Bands](../results/skills/spider/learn348/refresh363/reps373/joint385/effects.csv) · [Sampling control](380_results.md)

**The clearest repeatable result concerns which tasks the agent covers.** Give the same solver three different ways to draft an answer. Train its weights on the same approved programs. Adding retrieved demonstrations to the training inputs increased success for an average call, while the set of tasks reached by any call shrank. The deployment effect after selecting an answer was negative in all six point estimates, with intervals that include zero. The effect depends on which calls make up the agent. Random examples at training produced a similar change. A broad claim that relevant examples harm agents, or that every individual procedure reliably improves, would be unjustified.

### Replication

Direct D, three retrieved examples M and three random examples X use the same typed schema. The X control also comes from approved solutions on other databases. G omits types and uses another direct prompt. The same architecture, target token sequences, 2,271 prior approvals and 144 optimizer steps are used in each run. Training with examples adds input tokens. Every agent runs the same specified deployment calls once using greedy decoding, and fits a set selector to the same old attempts and judgments on a separate 1,436-question probe. The agents did not see the development reference solutions during training. This repeated development comparison uses 1,244 questions on 28 other databases.

All numbers below exclude the pilot seed 3631. Differences are M training minus D training with the same assignment of calls at deployment. At one call choose a procedure uniformly, at two choose two distinct procedures uniformly, and at three report the union. At two and three this counts tasks with any correct proposal. **Chosen** is the actually selected answer with all three calls. Only the one-call and chosen measures are directly serviceable without an external oracle.

| Size | Seed | One call | Two covered | Three covered | Chosen |
|---|---:|---:|---:|---:|---:|
| 1B | 3731 | +2.55 | −0.56 | −2.49 | −1.53 |
| 1B | 3732 | +1.34 | −1.69 | −3.30 | −1.93 |
| 1B | 3733 | +2.01 | −0.08 | −1.29 | −1.13 |
| 7B | 3731 | +2.20 | −1.07 | −2.81 | −1.61 |
| 7B | 3732 | +1.13 | −2.25 | −3.70 | −2.57 |
| 7B | 3733 | +2.04 | −1.18 | −3.05 | −1.45 |

We averaged the three seeds within each question before drawing paired bootstrap samples of the databases 10,000 times. Intervals in the following table are pointwise 95% percentile intervals. Effects are points, with counts per hundred questions for duplicated successes, valid programs and different answers. Point estimates for three calls are compared with the mean of three individual accuracies. The procedures are sampled without replacement.

| Quantity | 1B change | 7B change |
|---|---:|---:|
| Direct D | −3.51 [−5.13, −2.01] | +0.05 [−1.27, 1.24] |
| Retrieval M | +4.56 [2.51, 7.22] | +1.96 [−0.39, 4.25] |
| Random X | +4.85 [2.70, 7.46] | +3.35 [1.37, 5.50] |
| One call | +1.97 [0.61, 3.65] | +1.79 [0.39, 3.20] |
| Two covered | −0.78 [−2.48, 1.19] | −1.50 [−3.02, −0.04] |
| Three covered | −2.36 [−4.44, −0.06] | −3.19 [−4.90, −1.53] |
| Duplicated successes | +8.25 [4.95, 12.16] | +8.55 [5.38, 12.03] |
| Misses after selection | −0.83 [−2.22, 0.50] | −1.31 [−2.46, −0.30] |
| Chosen | −1.53 [−3.22, 0.33] | −1.88 [−3.90, 0.13] |
| Valid programs | +24.06 [18.41, 29.52] | +15.17 [11.33, 18.59] |
| Distinct valid results | +2.28 [−2.05, 6.11] | −9.00 [−13.26, −4.79] |

At 7B the one-call rate changes from 46.36% to 48.15%, coverage from 60.18% to 56.99%, and submitted accuracy from 55.25% to 53.38%. In every hundred requests the three procedures jointly produce 5.36 extra correct attempts and 8.55 extra successes on tasks that another procedure also solved. We gain coverage on 4.45 requests and lose it on 7.64. The learned selector misses 1.31 fewer of the opportunities that remain, partially compensating for the loss. This decomposition counts outcomes and does not diagnose a specific change inside the model. [Transitions](../results/skills/spider/learn348/refresh363/reps373/summary/transitions.csv).

### Which claims survive broader checks?

The pilot led us to prespecify the 7B three-procedure comparison. After seeing all six results we added joint uncertainty estimates informed by [paired pass@k inference](https://arxiv.org/abs/2609.22547). The sampling unit is a database. Questions get equal weight across the whole panel. [This code](../src/curve385.py) draws 100,000 shared normal multipliers for the 28 centered cluster contributions, using a finite-sample factor √(28/27). Each family's 95% critical value is the empirical quantile of the maximum absolute standardized perturbation. With just 28 clusters, treat the bands as approximate.

- The simultaneous intervals over all three call budgets at 7B are **[+0.17, +3.40]**, [−3.22, +0.22] and **[−5.13, −1.25]**. Sign multipliers give [+0.20, +3.37] and [−5.09, −1.29] at the endpoints. For the originally named three primary outcomes of one-call, three-call coverage and chosen answers, the bands are [+0.15, +3.42], [−5.15, −1.23] and [−4.22, +0.47].
- The 1B curve alone has bands of [+0.24, +3.69] at one and [−4.81, +0.09] at three. With a common band over both sizes, the 7B gain at one also crosses zero narrowly [−0.02, +3.59]. With all 16 size, training and outcome measurements including X controls, the 7B one-call effect spans [−0.19, +3.76], coverage [−5.56, −0.82] and chosen [−4.71, +0.96]. Do not infer an architecture-wide or selector-independent reversal.
- Leaving out any one database, the 7B one-call effect ranges from +1.45 to +2.09 and coverage from −3.65 to −2.83. Joint resampling of three seeds and databases gives pointwise intervals of [+0.19, +3.37] and [−5.14, −1.37] for those two outcomes. Three seeds give limited information about training variability.

### Negative controls

At 7B, random X training versus D gives +1.49 [0.31, 2.74] for one, −3.00 [−4.64, −1.37] for three and −1.85 [−3.66, −0.06] for chosen. M versus X gives +0.30 [−0.32, +0.90], −0.19 [−0.94, +0.57] and −0.03 [−0.66, +0.61]. At 1B X training gives a larger average gain (+3.04) and a less decisive drop in coverage (−1.69). The results are consistent with a major role for exposure to the prompt format. There is no evidence that relevance of training examples is necessary.

At 7B, requiring a nonempty result gives +1.68 [0.29, 3.11] and −3.03 [−4.85, −1.25]. The D M pair loses 1.85 points of coverage while its average increases by 1.00, with the latter interval containing zero. Swapping X for G leaves only −0.38 [−2.23, +1.35] coverage change at 7B and −1.58 [−3.52, +0.44] at 1B. Adding G to all three gives −1.69 [−3.81, +0.42] and −1.88 [−3.92, +0.25]. The strongest evidence is therefore conditional on the chosen harness. [Repeating the memory prompt](380_results.md) can even reverse the sign.

