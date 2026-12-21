# Varying numbers of choices and unequal costs

December 17, 11:39 UTC. Extension to [391](391_flexible.md) motivated by the SQL agent, where many requests have zero or one valid result. [Dai, Hu and Yi, Theorem 3.3](https://arxiv.org/abs/2404.03194) use the closely related idea that a predicate must be checked often enough to permit a required sample inclusion. Here we combine the inclusion argument with a constraint on the union of two records and a weighted comparison *between* worlds.

### Setup

Keep all the goals in 391, including the exact practice marginal, the lower bound on the expected number of rescues in memory and the requirement to meet them on every world. Each request t has its own public menu of m_t≥1 classes. Omit requests with empty menus, which cannot cause any loss. Set α≤1/max m_t. For each alternative j to the incumbent, assign an arbitrary nonnegative cost c_tj for submitting it when the incumbent would have passed. Let d_t = Σ_j c_tj. Unit costs give d_t=m_t−1. Costs are fixed independently of the unknown grades. Keep B≥0 and M≥1.

### A sharp minimax result with heterogeneous menus

For any nonempty fixed set S of covered requests, let C=|S|. Among algorithms valid on all worlds, the smallest worst-case expected loss for worlds with this set of covered requests is

    [ (1−ρ) μ(C)/C + ρ α ] Σ_{t∈S} d_t.

**Proof.** In the world where every task in S is solved by its incumbent, flip any one of those successes to alternative j. This neighboring world has exactly one rescue. Its required memory count is at least (1−ρ) μ(C)/C + ρ α because a single rescue enters the nested list whenever the practice list includes it, and it enters the separate list with probability α. That count is just the retention probability of the sole rescue. The action at t must be the same in distribution in the two worlds. Sum the resulting loss lower bounds weighted by c_tj.

For the upper bound, the mixture in 391 submits each alternative on each incumbent success with probability μ(C)/C in its nested branch and with probability at most α in its separate branch. The latter probability is α in the all-incumbent world because there is no other offered rescue. Substitution gives the result. The same algorithm attains equality for every S and every choice of costs.

For the completely unrestricted worst case, sort the d_t in descending order, D_1≥…≥D_T. Then maximize the display over integers C from 1 to T after replacing the sum with the prefix sum Σ_{i≤C}D_i. If all menus have a common width and unit costs, C=T is optimal. With heterogeneous menus this need not be true. Adding a question with a single answer can reduce the probability of having to explore the others, since that question might fill the practice set. Empty coverage incurs no loss.

### No uniform improvement even if the coupling is left free

Fix a set S of C covered questions. A world on S assigns either its incumbent or one alternative to every t∈S as the correct answer. Let Ω_e contain those assignments with exactly e rescues. Assume positive costs on every existing alternative for the next statement. Put

    w(y) = product over rescues t of c_{t,y_t},
    Z_e = Σ_{y∈Ω_e} w(y) = coefficient of x^e in ∏_{t∈S} (1+d_t x).

For Z_e>0, the smallest achievable weighted mean loss on Ω_e with weights w(y)/Z_e is

    (e+1) Z_{e+1}/Z_e × u(C,e+1),

with value zero if Z_{e+1}=0. As in 391, u(C,e) = μ(C)/C + ρ Δ(C,e)/e. Unit costs give the **uniform average over labeled worlds**. Unequal costs here define a mathematical averaging measure. We make no claim that this is a realistic prior over queries.

**Proof.** Expand the unnormalized mean as a sum over y, an incumbent success t, and an alternative j. Each term is the probability of submitting j on t in that world, times w(y)c_tj. Replace the true answer at t with j, forming z. The same action probability applies, and w(y)c_tj=w(z). The map is a bijection to pairs consisting of a world z in Ω_{e+1} and any one of its e+1 rescues. Each such probability is at least the inclusion probability of that rescue somewhere in the learning records. By 391, the sum over rescues in each z is at least (e+1)u(C,e+1). Divide the weighted sum by Z_e. In the shared-order construction, every bound holds with equality.

This equality has a consequence independent of the artificial prior. Each world has positive weight on exactly one such slice. Thus no learner meeting these same two marginal goals can weakly reduce expected lost correct answers on every possible world and improve strictly on even one. The same assertion holds for the vector of individual alternative submission probabilities when the incumbent is correct, using unit loss. In particular, after changing the feasible couplings, we still obtain Pareto efficiency. The result does not assert pointwise minimization for each world simultaneously against that larger class. For a fixed joint law, [387](387_frontier.md) gives the stronger pointwise result.

The minimax formula presumes the choice of a correct class at one question imposes no logical restrictions on another. SQL questions with related meanings, extra supervision or public deductions can violate this rich set of worlds. This is a result about an explicit feedback interface. Given a fixed realized block, the price computations measure the behavior of the proposed algorithm irrespective of such restrictions.
## Check

[Test](../src/menucheck.py) · [Output](../logs/ed-menu393-7808596.log). Another 120 finite decision-tree linear programs evaluated heterogeneous menus. Tests include mandatory one-class requests, noninteger action-specific costs, fixed-covered-set averages, unrestricted minimax loss and three strength settings. All matched to 4.00 × 10⁻¹⁵.
