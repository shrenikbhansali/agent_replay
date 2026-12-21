# Can the agent tell when its procedures have stopped covering different tasks?

17 December at 10:25 UTC. [Initial reversal](368_results.md) · [Exact cost of an audit](367_retests_pre.md) · [Linear feasibility](320_change.md). The initial pilot motivated this question. No results yet from the replication seeds. What follows is a separate problem with a different information budget. An exact audit can require several answers on a particular input. Here we ask for an **unbiased estimate of a change** using a single chosen answer, retaining the one-bit collection protocol. The price is sampling variation. The application concerns the observable performance of an agent that learns, rather than identification of its internal representation.

## One fresh task and no answer key

The agent runs any fixed number of candidate procedures locally before the task judgment. The procedures can use the original or updated weights, retrieve different examples and invoke other public procedures. All procedure outputs and actions have to be fixed before the verdict, conditional on the history and current input. When evaluating a stateful learner, this identifies a conditional change on the *same past*. It cannot recover what the learner would have become after an entirely different training trajectory.

Apply [367](367_retests_pre.md)'s rule. Ignore unexecutable programs, which cannot pass, and group exact ordered results. Label these classes j = 1,...,m. Let B denote a bag containing several of these orderings, d_B its size. One possible world is the zero vector. A singleton e_j is possible for every ordered result. The remaining possible reward vectors under the information model are 1_B for every bag with d_B ≥ 2. Treat all these as possible even when the natural-language request or domain logic could reveal more. One can submit one current result in this panel and must take that answer as the task outcome. There is no artificial group test, retry, synthetic reference query or stochastic execution simulator.

For example, compare a committee A after learning with B before learning on this input. Let V(A) equal 1 if at least one of its calls works. The deployable selector's reward S(A) is just the reward at its chosen index. The difference V(A) − S(A) identifies a missed opportunity. We want to tell whether the agent is producing fewer useful *alternatives* or simply selecting less effectively. A and B can share outputs. Fix any real-valued functional F on the possible reward vectors, including a coverage change, a change in missed opportunities or an interaction of two such changes.

## Theorem 1. A one-judgment observability test and a two-judgment recovery rule

Write f0 = F(0), c_j = F(e_j) − f0 and

    ρ_B = F(1_B) − f0 − Σ[j in B] c_j .

An estimate conditional on these publicly observed proposals can be unbiased under **every** reference with a single binary test if and only if each ρ_B = 0 and each class with c_j ≠ 0 can be queried with positive probability. In particular the logging strategy may have holes in support.

Given one query, condition on its index j. The expected returned estimate depends on one binary response and has form a_j + b_j y_j. The expectation over the query distribution p has form a + Σ p_j b_j y_j. The zero pattern fixes a, and each possible singleton forces p_j b_j = c_j. The remaining constraints are precisely those above. Conversely f0 + c_J y_J / p_J works. Terms with zero coefficient can be omitted. These equalities also apply to vector-valued functionals coordinate by coordinate.

When we design the logger and a nonzero residual exists, **two** queries always suffice for unbiasedness. Choose any two distinct classes j(B), h(B) inside each ambiguous bag. On the set of possible patterns we have the exact identity

    F(y) = f0 + Σ c_j y_j + Σ ρ_B y_{j(B)} y_{h(B)}.

Only the whole-bag reward in a particular bag can activate its product. Sample one nonzero term with any positive probability on each such term. Test its one or two factors, stopping after any zero. Add the value of the sampled term divided by its selection probability to the intercept. A single query cannot suffice in this case by the preceding necessity argument. This says nothing about low variance. A nonconstant unbiased estimate that uses one query can still differ substantially from the unknown target on each trial.

For the change in coverage F=V(A)−V(B) let a_Q and b_Q be the counts of distinct ordered answers in bag Q contributed by the two committees. An ordered class enters with +1 or −1 if it belongs to only one committee, or zero otherwise. Then

    ρ_Q = max(b_Q − 1, 0) − max(a_Q − 1, 0).

Thus a coverage comparison can be observable when neither absolute coverage is. Only *different excess order counts* in a bag prevent unbiased estimation under full support. Even when many procedures repeat an identical ordered result this particular obstacle is absent. Duplicates within an equivalence class consume model calls but do not require extra feedback to evaluate coverage. Changes in selection misses have the same residual because the selected individual rewards are linear. The result applies to any linear combination of coverages and individual rewards, including a difference of two interactions. For one fixed selector and no other objective, the optimal immediate choice can clearly be to run just that selector.

## Theorem 2. Minimum possible worst-case conditional bias with at most one judgment

Assume we can design the logger or use any fixed distribution with full support on the available ordered classes. Allow arbitrary finite real-valued estimates. For each ambiguous bag form z_Q = −ρ_Q/(d_Q−1) and w_Q=(d_Q+1)/(d_Q−1). Add a dummy index with z_0=0, w_0=1. The smallest achievable conditional bias in absolute value in the worst reference is

    e* = max over pairs i,j  |z_i − z_j| / (w_i + w_j).

In particular, for the coverage of a whole panel this is (d−1)/(2d) when d is the largest number of distinct orderings in a bag, zero for d ≤ 1. For a contrast it can be essential to compare two nonzero residuals rather than inspecting them in isolation.

**Proof.** Under full support the mean function of a one-query estimate can be any affine function as shown above. Suppose its errors on the zero and singleton hypotheses are u_0 and u_j. The error under the whole-bag hypothesis is Σ[j in Q] u_j − (d_Q−1)u_0 − ρ_Q. To put all errors between −e and e one must have |u_0| ≤ e and

    |(d_Q−1)u_0 + ρ_Q| ≤ (d_Q+1)e

for every Q. Conversely the bags are disjoint, so assigning u_j=((d_Q−1)u_0+ρ_Q)/(d_Q+1) to all members of Q works. For classes outside every ambiguous bag use u_j=0. The error constraints have become intervals of radius w_i e around z_i. Their intersection is nonempty exactly when each pair overlaps. Minimizing e gives the stated expression. Take any point in that intersection for u_0 and return the estimator with intercept f0+u_0 and coefficients c_j+u_j−u_0. This deals with a fresh task. When all evidence from a historical approval is retained, the remaining hypothesis set can require fewer measurements.

## What the theorem permits experimentally

A deterministic logger can certify many old labels under 367. It generally fails the support requirement for a one-sample unbiased estimator of a change. A later collector can deliberately randomize among contested answers. A logger prioritizing a target difference can avoid spending probability on a class shared by every version if the contrast cancels it. This does have an immediate service cost when the answer likely to be best is shared. It is essential to measure it. For the empirical recovery tests we will simulate alternative collectors, preserving the original task-level feedback constraint on each history. Gather no extra verifications to train the recorded agents.

## Prior work

The row-space argument is the binary-feedback form of observability in [partial monitoring](https://arxiv.org/abs/1907.05772). [Contextual partial monitoring](https://arxiv.org/abs/2610.19804) treats broader stochastic settings. [Slate evaluation](https://arxiv.org/abs/1605.04812) explicitly uses structural restrictions on rewards, and [control variates for slates](https://arxiv.org/abs/2106.07914) offer close precedent. [Pass@K policy optimization](https://arxiv.org/abs/2505.15201), [coordinated pass@K](https://arxiv.org/abs/2605.27000) and [prompt interference](https://arxiv.org/abs/2602.21189) concern how training changes the attainable number of solutions. [DivSkill-SQL](https://arxiv.org/abs/2605.21792) optimizes residual skills for coverage. Its approach is especially close if translated into a training objective. Here the target is the change across procedures induced by a weight and memory update, and which of these changes can be learned from one judged answer despite overlapping answer criteria. The exact cancellation, tight conditional bias and how to exploit them are the parts that merit further assessment. No claim of originality for inverse probability weighting, partial monitoring, general polynomial representations or coverage objectives. Related [logging papers](../logs/read_cl133.txt), [coverage papers](../logs/read_cl135.txt), [slates and baselines](../logs/read_cl136.txt).
