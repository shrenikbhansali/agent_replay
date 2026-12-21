# 297 | A perfect record can end practice too early

17 Dec 01:51 UTC. In the first two development trials, the strongest price for reducing re-evaluation made neural weight updates almost irrelevant on the archive. At λ=.2, ρ=.5 only 0.12% of the earlier action scores were strictly necessary for reproducing the final multimedia refit. On Hugging Face the corresponding number was 0.06%. Including 192 calibration prompts, actual simulated acquisition used 2.21% and 1.89%. Here we explain why this can happen even if the model could improve on future tasks and how to require learning that is less specific to the archive.

### Extreme incentive

Take approved comparisons as in 293. Use a fixed β>0, raw returns t in (−1,1), bounded increment βt, and a differentiable squared hinge with positive comparison weights. Let A be portable contrasts from the learned program and F the contrasts supplied by the episodic read. At a given x=(w,v) the cheap gaps are D x = Aw+Fv. Consider an agent minimizing

    R(x) + H(Dx,t) + λ C(Dx),

with a nonnegative coercive strongly convex regularizer, H the half sum of weighted squared violations [r−D_a x−β(t_i−t_j)]₊, r>0, and C the 294 log-sum-exp price on *teaching*, including ρ=r. Nothing about task success away from this archive is assumed.

If there is a direction y with Dy>0 entrywise, **beyond a finite λ₀, the optimizer is completely independent of every neural return**. In particular, all the neural score derivatives at the archive optimum are exactly zero. The same holds with a second differentiable loss α H(Aw,t) at any fixed α≥0 for the *live* part only. With a second loss the optimizer and total derivative may still depend on the model.

Proof. Along s y as s grows, C can be made arbitrarily small, because every adverse argument tends to minus infinity. Let c>0 be a lower bound on C if even one gap D_a x is at most r+2β. This exists by the positive per-endpoint weight and κ. Choose a fixed s with C(s Dy)<c/2. At s y the non-price terms are uniformly bounded in t by a constant K, including any fixed second loss. Once λ>2K/c no optimum can have a gap below the threshold. All live comparisons are therefore robust to every allowed return. With α=0 their gradients vanish and the minimum solves just R+λC, independent of t. This conclusion applies to worst-case universal teaching. A finite λ at which the separation starts may be much larger than practical weights. For varying β_i(x), the result also holds if there is a feasible ray with all widths bounded along it and all gaps tending to infinity, and the price covers the true widths. With the jittered RKHS from 294 there is a version of y assigning +1 to every approved action and −1 to each other one at the archived examples. Jitter by itself can make the necessary norm enormous. This is a statement about training replay. It does not guarantee a reduction in calls on new tasks.

### Rehearsing a deployment without the old episode

Give each verified lesson a second evaluation in a possible successor state. Use the same weights, candidate descriptions and program, suppress the key-specific memory response. Use the same call once for both evaluations. In our architecture the model prompt is independent of the existence of a memory. This would fail for an agent concatenating each retrieved example into its model input. Fit

    R(x) + H(Dx,t) + α H(Aw,t) + λ C(Dx).

The inexpensive state can solve every approval. The successor rehearses only with rules that port and the neural model. The two losses contribute to shared program edits and neural gradients. Just the live loss and charge contribute to episodic records. If the agent has several anticipated environments, stacking their positive-weight rows (including any repeated rows with the same sign convention) gives the same analysis. The artificial absence of a store is an intervention on what a later *task* can use. It does not delete anything from the agent.

Call a nonempty set of rows a conflict if they support p≥0, p≠0 with Aᵀp=0. Such a dependency is exactly the obstruction to a positive margin with unbounded rule coefficients on those rows by Gordan's theorem. The vectors can sum different skill comparisons. This generalizes the priority cycles of 277. For any such p normalized to sum one,

    ∑ p_a [r−A_a w−β(t_i−t_j)]₊ ≥ r−2β.

In particular if r≥2β at least one of its rows is strictly active for **every** joint fit, regardless of the price or the learned neural parameters. Strictness at equality uses open intervals. Squared violations have p-weighted mean at least (r−2β)² when r≥2β. Since endpoints have consistent accepted or rejected roles, there is no cancellation in the corresponding neural score derivatives, even when the live terms are added. For r<2β a strong model might correctly remove every remaining violation, a desirable outcome. Under a uniform condition the method cannot force useful generalization. An unavoidable gradient may be a bad lesson or a prompt the network cannot fit. These are score derivatives, and the Jacobian of a particular network can still send them to zero.

### The exact compulsory cost

For a fixed verified target and free portable coefficients, let Q be a subset of the action occurrences to be revealed. Put a=(i,j) inside Q when **both** i and j belong. Then the smallest positive additive cost for any choice of the program to compute the whole transfer lesson for all completions is

    min_Q  cost(Q)   subject to every conflict containing an inside comparison.

This holds for any r>0. For r≥2β this minimum is also an exact lower bound on realized verification for every program and every return. In fact the minimum achievable over programs is the same for each fixed return. Thus the cost of keeping rehearsal available under a missing external component is a combinatorial property of the *portable program language* at high price. Removing all external scores is the special case A=0 and requires every incident action. A rich enough editable language has no conflicts.

Proof. All comparisons with at least one unqueried endpoint must be robust, by perturbing that single return if any could have positive slack. Thus for all completions the uncovered rows must satisfy A_a w≥r+2β. There exists such a w iff all the uncovered A_a w can be made strictly positive, by rescaling. This is equivalent to the stated condition by Gordan's alternative. For an actual realized certificate, an uncovered row must at least have A_a w+β(t_i−t_j)≥r, hence A_a w>0 at r≥2β. This proves the lower bound and a universal optimizer attains it. Shared occurrences across multiple successor states count only once. The same count lower-bounds any procedure recovering the re-optimized profile and its gradients, by 293. For unrestricted free coefficients and enough episodic capacity to cover the live rows, it is tight for minimizing fixed-program queries. There is no claim that a particular regularized optimizer attains it.

Special cases. Give every conflicting item two elementary scores. A unique pair of occurrences per comparison and priority differences on a common action inventory recover minimum feedback arc set with edge weights equal to the cost of both scores. More general queried endpoints can serve many comparisons. Any collection of conflicts disjoint in action occurrences gives a lower bound by summing the cheapest internal edge cost in each. At the other extreme a training archive may have every row of A zero, for instance for a harness which cannot distinguish two tools having identical metadata. The live replay fits arbitrary labels using records and the portable lesson needs all scores. Distinguish a need to query from the marginal use of the result for generalization.

### Theory-to-experiment tests

1. Compare strong cost, lower cost, two views at equal call and training budgets, separately fitted memory, a reference teacher without external channels, and no gradient. A no-gradient policy has an especially strong claim where cost is high. Test matched model scores and isolated changes to the store. Report where the paid rehearsal rule matches uniform training.
2. Measure exact conflicts (at least single zero rows and two-row antipodes), lower bounds, and the sharp cost on small archives by enumeration. Compare the saturation curve for gradient support against model skill. Inspect salience and frequency, e.g. high-coverage actions can dominate the claimed effect.
3. Evaluate fresh tool combinations, diminished memory, all-catalogue plans, *new tool inventories* and executable tasks. Look at full agent accuracy, model-alone accuracy, code-only, code and model without records, and an independently trained memory. Avoid selecting the headline by the benchmark that improves.
4. Check against branch dropout, privileged information, intervention and curriculum design, sparse optimization, robust ERM, memory ablation during practice, selective recomputation and query theory. Existing results include Gordan's alternative, structured SVMs, feedback arc set and active feature selection. The candidate scientific result is the mechanism connecting perfect local replay to the need for model practice under transfer. Avoid broad novelty claims for any individual mathematical ingredient.

