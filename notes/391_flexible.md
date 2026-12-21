# The price of extra demonstrations when the two learners may coordinate freely

December 17, 11:32 UTC. [Adaptive simulation](387_frontier.md) · [Two collection rules](389_rare_pre.md). The earlier result prescribed the full joint distribution of the practice records, demonstrations and controller evidence. Could an agent use a cleverer dependence between its stores to achieve the same goals with less exploration? Here the opponent can choose the dependence, change which demonstrations are kept, and change the order of every operation. The only memory requirement is an expected number of certified rescues. We obtain a sharp tradeoff.

### Model

Fix T questions and k≥2 classes per question, one the incumbent. Each question has no winner or exactly one winner. The learner sees a binary outcome for the one class it submits. Each of these worlds is possible, regardless of the others. We can include publicly fixed metadata, and the learner may exploit it. For now assume a common k. C denotes the number of covered questions, E the number where a class other than the incumbent wins. The latter are **rescues**. We require the goals below to hold for every world, without announcing C and E. Maxima or averages on one stratum will be taken only after imposing the requirements on every world.

1. Produce a list W of approved programs for training, with the marginal law of the first B offers in a uniform random order of covered questions independently offered with probability α≤1/k. Write μ(C) for its expected size.
2. Keep at most M distinct rescue records, each bearing the winning answer. No particular order, joint law or distribution over their identities is required. Let K count the rescues in W and define N(C,E) = E[min(K,M)]. Its distribution follows from goal 1 by a hypergeometric draw conditional on |W|. Write F(E) = E[min(M,Binomial(E,α))] and Δ(C,E) = F(E)−N(C,E) as in [386](386_rescue.md).
3. For a chosen ρ in [0,1] require that the expected number of rescues in memory on each world is at least N(C,E) + ρ Δ(C,E). The two endpoints are the average numbers obtainable by restricting demonstrations to the practice set or drawing them from all independently offered successes. We do not require any action distribution, grading order or training algorithm. If a separate specification also requires the coupled harness log in [383](383_skip.md), the same bounds apply.

Define u(C,e) = μ(C)/C + ρ Δ(C,e)/e for 1≤e≤C. Ignore any term with zero prefactor before evaluating u.

### Theorem

For every (C,E), the smallest possible worst-case **expected number of correct incumbent answers sacrificed** on that stratum, over agents valid on all worlds, equals

    (C−E)(k−1) u(C,E+1).

This also equals the smallest **uniform average** over choices of the covered questions, rescues and winning alternatives within the stratum. The same agent attains every bound, simultaneously on every stratum. It attains the minimum worst-case and uniform-average **number of deviations from the incumbent** too. This number equals

    (k−1) [ (C−E) u(C,E+1) + E u(C,E) + (T−C) u(C+1,E+1) ].

Averaged over a uniform stratum, at least E u(C,E) submissions must recover a correct answer where the incumbent fails. Our agent achieves this lower bound as well. No implication of maximum net accuracy is intended. A learner who anticipates that the incumbent is wrong can *want* to deviate more. Cost here quantifies deviations the learning goal itself forces.

### Why any coordination must pay

Fix a world with C covered questions, e≥1 rescues. The number of distinct rescue records in the union of both stores is at least

    K + |memory| − min(K,M).

Thus its expectation is at least e μ(C)/C + ρ Δ(C,e) = e u(C,e). This uses no assumption about the dependence of the lists, the selection of rescues, the conditioning on |W| of the second list or even the order of submissions. It uses only the marginal practice law, the memory capacity and the minimum expected memory count.

Consider a particular rescue t with winner j. The probability of retaining that record somewhere is at most the probability of querying j at t. To prove this, compare with the world having no winner at t and couple the random tapes. Until the single answer at t the executions have identical observations, regardless of the order among other questions. Unless j is submitted, all grades are identical. Retaining this record in the second world is forbidden. Moreover, the distribution of the action at t is unchanged when t's true class is replaced by the incumbent. Hence retaining a winning alternative in one world forces at least that same probability of a costly error in its neighbor.

Choose a world uniformly from (C,E), one of its C−E incumbent successes uniformly, and one of k−1 alternatives uniformly. Change only this answer so that this alternative is correct. The new world is uniform on (C,E+1), and the marked question is uniform among its E+1 rescues. Each marked world has exactly one preimage. The average inclusion probability there is at least u(C,E+1). Multiply by (C−E)(k−1) to obtain the average loss bound. A maximum is at least the average.

For the deviation bound, also mark one of the E existing rescues and a uniform alternative. Switching the winner to that alternative leaves the marked world uniform among (C,E) and a marked rescue, allowing the original winning answer too. For uncovered questions, marking and replacing the winner produces a uniform world in (C+1,E+1) with a uniform marked rescue. These disjoint counts give the two other terms. A query on the actual rescue winner directly recovers the task, so the union bound on distinct records above gives the lower bound on recoveries.

### One online algorithm attains the entire tradeoff

At the start of a block flip a coin with success probability ρ. Use separate memory on success and nested memory otherwise. In either case use one common priority order and one common offer per covered task, with the [one-judgment construction](383_skip.md) and with all unnecessary alternative submissions redirected to the incumbent. This coin can be independent of the subsequent choices.

In the separate branch, the memory contains exactly min(K,M) of the rescues in W. Both lists use the same priority and offers, so if more than M such rescues were approved in W the first M are stored. If fewer were approved, they all appear. The nested branch has the same overlap. This maximizes overlap even against completely arbitrary coordinated selection. By exchangeability each rescue has probability u(C,e) of being stored somewhere. The equality argument of [387](387_frontier.md) now gives this exact submission probability in the corresponding counterfactual world for each alternative. This works for each fixed world without knowing C or E. Substitution proves that all the uniform bounds are tight on every stratum, implying the worst-case result.

### Consequences and limits

- For ρ=1 this also proves optimality under the stronger requirement of the two exact marginal laws with **any** allowed dependence. It even accommodates the full original joint law, because this particular implementation attains it. For ρ=0 the weighted cost collapses to the practice-only price.
- If every incumbent is right, a single additional memory slot anywhere outside the practice set can change the minimax cost from (k−1)μ(T) to (k−1)αT. No actual rescue exists in this world. The cost arises from a neighboring world with a single hidden rescue.
- For every C,E with E<C the increase in lost correct answers over the nested rule is (k−1)(C−E)ρ Δ(C,E+1)/(E+1). The additional expected number of demonstrations on the actual world is ρ Δ(C,E). The neighboring counts are essential.
- The individual, per-action lower bound of 387 uses a fixed joint law. Under the weaker goals here, an asymmetric algorithm could favor one question at the expense of another. Our optimality statements are stratum averages and maxima. Variable menu sizes in the real SQL agent require the per-instance formula for a specified law. A fixed block also differs from a distribution of downstream scores after multiple generations.
- One can weaken the practice law to preserving the two numerical moments E[K] and E[min(K,M)] on every world. Conversely, merely specifying E[|W|] does not force either moment. The archive can become entirely different if allowed to skew toward rescue records.

Related techniques include [positive coordination of survey samples](https://www.sciencedirect.com/science/article/pii/S0378375809000512), [reservoir sampling with predicates](https://arxiv.org/abs/2404.03194) and [replay of nonstationary policies](https://proceedings.mlr.press/r10/dudik12a.html). The key distinction to investigate is the neighbor argument converting an expected future memory requirement into loss of a correct answer on a different underlying task set. No priority claim.
## Verification

[Adaptive linear program](../src/flexcheck.py), [job 7808539](../logs/ed-flex391-7808539.log). Independent sequence-form optimization over every adaptive order, submitted class and ordered practice list for each terminal history. It imposes the exact marginal practice law and only a minimum expected rescue count for memory, permitting any coupling. With no restriction on which rescues are retained, picking up to M observed rescues maximizes count at every terminal history. The resulting inequality is necessary and sufficient for feasibility of the memory constraint. Uniform stratum objectives for loss, deviation and recovery matched the predictions to 2.29 × 10⁻¹⁴ across 270 nonzero-objective linear programs including k=3, T=3, and ρ=0, .4 and 1. The program omits any harness-law requirement. This verifies a relaxation, as required for the converse.
