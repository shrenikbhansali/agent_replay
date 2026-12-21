# Two indistinguishable learning curves

December 17 at 10:28 UTC. [One-bit result](375_onejudgment.md) · [Recoverable interactions](367_retests_pre.md)

## The archive may never reveal whether a new agent covers more tasks

Four candidate programs are divided between two agents. One agent proposes two orderings of a bag A. Another agent proposes two orderings of a different bag B. Consider tasks with these same public relationships and unspecified references. Imagine two possible populations of those tasks.

1. With probability 1/3 all of A wins. With probability 1/3 only B's first answer wins. Otherwise only B's second answer wins.
2. Reverse the roles of the two agents.

Every answer passes with probability 1/3 in both populations. Yet the first agent covers 1/3 versus 2/3 in one population, and 2/3 versus 1/3 in the other. Any learner restricted to one answer per task sees identically distributed histories, including the outcomes on which its subsequent adaptations depend. Guessing which agent covers more has at least 1/2 error in one of the two populations. These populations are hypotheses in the abstract observation model. A language model may have extra knowledge about order sensitivity from the question. This obstruction is about identification from what the feedback protocol guarantees.

## The single-task bias bound adds, even for adaptive collection

Consider T tasks with fixed public proposals and a fixed requested scalar functional F_t on each. Allow a randomized algorithm to choose the next task and the test to run after seeing every preceding answer, under the one-answer limit for each task. Its final estimate of the sum may be any function of the whole transcript. No common linearity or taskwise estimator is required. The sharp minimum, over such algorithms, of the maximum absolute bias of the sum over all choices of the T references equals the sum of the individual optima e*_t in 375. For an average divide by T. This is a bound on bias, with no variance control. In the underlying statistical model there is no constraint tying the reference hypotheses across tasks.

**Proof.** For one task write δ_v for a point mass on reward pattern v. For every bag Q of size d≥2 form the signed measure

    g_Q = δ_0 + (δ_{1_Q} − Σ[j in Q] δ_{e_j})/(d−1).

It has total mass zero and integrates each coordinate of the observed rewards to zero. Integrating F yields ρ_Q/(d−1) = −z_Q. Give the dummy index g_0=0. For two different indices i,j attaining a positive maximum in 375, the sum of absolute masses of g_i−g_j is exactly w_i+w_j. When neither is the dummy, their zero masses cancel and the remaining supports are disjoint. When one is the dummy the uncancelled unit at zero gives the extra w_0=1. The positive and negative parts therefore have equal mass (w_i+w_j)/2. Normalize each part to a probability measure. The two distributions give identical probabilities of acceptance for every allowed test. Their mean F values differ by 2e*. Swap their names where necessary to make the difference positive. When e*=0 a shared point mass suffices.

Take the product, independently over tasks, of all the higher-mean distributions and the product of all the lower-mean distributions. The two resulting laws have identical transcript distributions. Conditional on any previous transcript, a fresh task index's answer has the same probability in both, for every action and hence for the chosen adaptive next test. The expected estimate must coincide. The target means differ by twice the sum of the e*_t, giving the lower bound in one of the two populations, hence for at least one fixed sequence of references. The sum of the estimators in 375 attains the bound.

This extends to a fixed linear combination using absolute task weights in the sum. It does not assume that the input distribution has identical tasks. It does require the public menus and quantity being estimated to be fixed across the two worlds. It is not a general lower bound for a meta-learner that can create arbitrary new diagnostic actions or observe side information about the grade.

## Proposed use in learning

An agent can monitor a change in its externally checkable outcome S, its attainable coverage V, and the gap V − S. Changes in this gap and changes in coverage have the same ambiguity from repeated orderings, since S is linear in the observed answers. A heterogeneous set of procedures can improve V while making selection harder. Conversely a weight update can improve each individual success rate yet cause the portfolio to solve fewer distinct requests, as in the exploratory 368 example. A collector interested in a **relative** shift should not need an oracle reply on each program to detect it. The next test is whether the single-bit ambiguity is large or small on these outputs, and what precision an agent could attain on a real stream.

### Audit protocol

Use the three D, M, X procedures at both D and M training, including the chosen set rule, in the sealed 368 run. Compare M and X training to D, and M to X. Analyze each contrast by itself, using only the six available actions for that contrast. Fixed evaluations only, conditioning on both policy files. Treat each task as fresh for the collection exercise, including the 1,436 tasks whose old judgments were used to train the set rules. The latter are diagnostics because of that reuse. Report the independent development comparisons separately. The real 1,436-task log is deterministic and has different support. **No claim that the estimates can be obtained retrospectively from that log.** For each case determine the identifiable fraction, average exact minimum worst-case bias from 375, required support, and worst-case inverse-probability variance as well as mean and standard error of different simulated one-bit policies under the realized grades. Preserve full scores as a private validation of estimates with all possible sampling outcomes integrated out. Account for the change in submitted success relative to each deployed agent. Separate uncertainty from random logging on these particular problems from uncertainty about new tasks.
