# Measuring whether to keep an update while collecting experience

[Design](416_shared_pre.md) · [Theorem](415_design.md) · [Public calculation](../src/measure416.py) · [Private calculation](../src/outcome416.py) · [7B table](../results/skills/spider/learn348/refresh363/reps373/design416/summary_7/means.csv) · [1B table](../results/skills/spider/learn348/refresh363/reps373/design416/summary_1/means.csv)

**What we could learn from a single answer.** The [390 study](390_results.md) compares four agents on the same requests. How much better is M training than D training with three different prompts, less the same gain with repeated retrieval? At 7B the average across all three optimization draws is −5.23 percentage points. A collector that observes a single grade on each of the 1,244 requests could estimate this contrast without bias with 0.82 points of root mean squared measurement error in the observed worlds. Worst case over arbitrary assignments of reference answers to public equivalence classes is 0.87. This is the precision of a randomized experiment on fixed proposals. It does not include learning or database sampling uncertainty. The 7B estimate in 390 uses two new draws to exclude the discovery seed. For this different question we include the discovery draw.

The collector executes the public proposals of all four agents, sharing the identical calls, for up to ten LLM calls per question. It knows how to generate all agents' choices from earlier feedback. It also knows which outputs execute, and whether their ordered rows or multisets agree. Before accessing any new grade it can infer that the interaction is identically zero on **67.50%** of the questions at 7B, because the coefficients on the distinct valid answers cancel. It can determine the entire contrast from at most one deterministic grade on **77.49%**. At 1B the corresponding figures are 58.68% and 80.23%. The rest require randomization for unbiasedness. With only one judged submission per request, measuring the interaction therefore does not require giving up records of every common success.

### Cost at 7B

Each line preserves exactly the joint distribution of the two learning records in [the protocol](416_shared_pre.md), including the dependence between practice for the weights and demonstrations for memory. In these trials the expected frequencies are 4.09% and 0.67%. Conditional on the random outcome the estimator may be correlated with those records. We checked all feasible feedback patterns before looking up the observed one. Measurements give the expected submission percentage, expected departure from the incumbent and conditional root mean squared errors in percentage points. Average the conditional variances across the three runs before taking square roots. There is no gain from counting the questions multiple times.

| Selection of the one answer | Estimator | Submitted | Departures | Observed error | Worst error |
|---|---|---:|---:|---:|---:|
| Uniform among executable agents | Inverse probability | 56.68 | 11.31 | 1.285 | 2.424 |
| Same | Center each at 1/2 | 56.68 | 11.31 | 1.399 | 1.739 |
| Same | Optimal offset | 56.68 | 11.31 | 1.142 | 1.320 |
| Uniform distinct results | Optimal offset | 55.55 | 14.10 | 0.936 | 0.984 |
| Absolute coefficient | Inverse probability | 55.31 | 14.27 | 1.129 | 1.571 |
| Absolute coefficient | Center each at 1/2 | 55.31 | 14.27 | 1.065 | 1.484 |
| Absolute coefficient | Optimal offset | 55.31 | 14.27 | **0.818** | 0.877 |
| Joint optimum | Optimal offset | 55.31 | 14.28 | 0.823 | **0.868** |
| Require 75% incumbent per request and optimize | Optimal offset | 56.46 | 6.57 | 1.411 | 1.601 |

The incumbent uses D training with DMX, with the first executable choice among the other three agents as a fallback. This fallback matters. D training with DMX alone achieves 55.25% here and the incumbent after fallback 57.40%. The protected design gains a correct answer on 1.41% of requests and loses one on 2.35% relative to this stronger incumbent. It gives up about 0.94 points net while measuring the interaction. The optimized design without the protection loses 2.09 points net. Plain uniform agent assignment retains better immediate accuracy than the unprotected optimum. The comparison changes service and cannot support a claim of lower error at equal service.

### How much does preserving learning cost?

Worst error of the optimum without a write requirement is 0.853 at 7B and 0.846 at 1B. Requiring both stores raises these to 0.868 and 0.862. Protecting the incumbent as well raises them to 1.601 and 1.558. For this archive design, the strict service guarantee is much more costly in precision than preserving learning. The frequencies are small. Denser or more selective archives could cost substantially more.

The simultaneous measurement of training, procedure and interaction uses three orthogonal contrasts with equal scale. At 7B with learning preserved, worst root total squared error is 0.966 points and the interaction alone has worst error 1.040, using its original scale. The corresponding 1B numbers are 0.976 and 1.107. Optimizing jointly commits to a different distribution than optimizing the interaction alone. In particular an action can be important for the effect of changing training overall even when it cancels from the interaction.

**What the experiment rules out.** The value of optimizing the action probabilities beyond allocating by the magnitude of disagreement is very small here. The latter paired with the correct offsets actually has slightly smaller observed error at both 7B and 1B. A substantial part of the advantage comes from merging executable answers, canceling coefficients and choosing offsets. It would be misleading to market a conic solver as the practical contribution. The theorem supplies a lower bound and an accuracy guarantee for the simple design. These are counterfactual measurements on existing development outcomes. No next agent has trained on these particular randomized writes yet. The high cost of proposing all four answers and the surprising gain from fallback motivate a study of an agent that learns to request just the useful calls.
