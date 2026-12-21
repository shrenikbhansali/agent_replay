# The cost of updating the whole agent from one commitment

Dec 17, 06:09 UTC. Working theorem and method. The measurement problem in [325](325_budget.md) suggests a more consequential target. If I had access to outcomes for the other possible actions, what would I change in my weights, program and memory? Can my one permitted attempt be chosen to approximate that update?

### A changing agent

At a public state i let y_i be the vector of unknown action utilities. Write

    s_i = b_i + A_i u,       u = (w, r, v).

An action can be the complete sequence of decisions ending in a commitment. A_i includes the feature immediately before the model's output weights, values of clauses in an editable rule library, and features of a kernel for reading episodes. The entries of w change the model's output weights. The coefficients r change the program. The vector v may live in an RKHS, in which case signed reads can be implemented by storing and comparing episodes. The representation of A_i can depend on the earlier history but is fixed within the present update.

Publicly choose a positive semidefinite matrix L_i with L_i 1=0. For example the covariance diag(p_i)−p_i p_iᵀ, where p_i is the distribution of terminal actions across proposed edits. A score's quadratic form is the variance of that score across versions, equivalently half the expected squared gap between two independent versions. For a product of switches, if F_i is the one-hot choice table and D contains a normalized basis of contrast coefficients, take L_i=F_iᵀD DᵀF_i. This emphasizes exactly the interactions of interest. Public impossible actions can be excluded before assigning a quota or have their known reward incorporated analytically. Add a light uniform term so all feasible actions remain in play, if necessary. The all-versions and mixed objectives must be evaluated separately.

Given a history that determines u₀ and a strictly positive penalty R, the full-information update minimizes

    J_y(u) = ½ ||u−u₀||²_R + ½ Σ_i ||b_i + A_i u − y_i||²_Li.

Call it u*. This is a controlled model of the next update. It includes a partial LM update, a change to the scoring procedure, and a change to how the agent uses its memory from the same rewards. It is possible to use both views with and without episode retrieval as in 307. If the same y labels several exposures, stack them with a replication map B_i. Below use A_iᵀL_i B_i in place of A_iᵀL_i and require L_i B_i 1=0.

## Exact price of one commitment

Let H=R+ΣA_iᵀL_i A_i. For each action a use its prospective response under a refit

    c_ia = H^{−1/2} A_iᵀ L_i e_a,       s_ia=||c_ia||,       z_i=Σ_a s_ia.

One controller computes the lottery in 325, selects a subset with h_i=min(1,z_i/τ) and commits once on a selected request with probability s_ia/z_i. Keep the resulting (i,a,y,π) in memory. With π=h_i s_ia/z_i form the new right-hand side by replacing y_i by ½1+e_a(y_ia−½)/π on a selected request and ½1 elsewhere. The actual solve can omit the ½1 everywhere. Every public context contributes to the common H, including those where we did not verify an answer.

**Theorem.** The least possible worst-case expected excess loss E[J_y(û)−J_y(u*)] over all queries and updates with E[û|y]=u* for every table, one commitment per request and a hard quota B, is

    ⅛ Σ_i z_i²/h_i.

Zero rows contribute zero. The statement concerns the stated full-information training target. It does not guarantee best decisions on future tasks. Proof. Completing the square gives exactly ½||H^{1/2}(û−u*)||². Subtract the known terms of H^{1/2}u* to get the contrast estimation problem 325. Its coefficients sum to zero within each request. The 325 theorem proves both directions even for arbitrary adaptive sampling rules, including the randomized choice of the next request. Only the span of measured features enters, even for a Hilbert-space learner.

Two consequences. First, the design must account for what *other* components can learn. With a family of direct-sum, unit-cost features and no interaction penalty, adding a new family can only increase the leverage for each action in the joint loss. Indeed A H^{-1} Aᵀ as a quadratic form on any response direction is the supremum of a linear functional minus the penalized prediction norm. The original optimizer remains feasible with the new coordinates zero. Equivalently, after whitening R, writing T=L^{1/2}A and K=TTᵀ, the fitted score map in the whitened coordinates is I−(I+K)^{-1}. Adding features adds a PSD matrix to K. This does not imply that every *relative probability* increases. A previously low-leverage request can gain priority, and the effect saturates for repeated features. Second, for an anticipated test contrast operator C the same proof gives the optimal unbiased design for E||C(û−u*)||² by replacing the columns by C H^{-1} A_iᵀL_i e_a. This formulation permits different combinations of the three parts at training and deployment. The design must use public, fixed validation features or a declared anticipated target. No held-out outcome or future request is needed to target the training norm.

### Sequential extension

At update t condition on the past and choose a fresh set of requests, features and losses. Keep a common parameter space. Let H_t=H_{t−1}+Σ_{i∈t} A_iᵀL_i A_i. Maintain an unnormalized moment with the previously estimated contributions plus the current terms. Let δ_t be the error made estimating the new right-hand side. Then E[δ_t|past, current table]=0. Holding the realized history fixed, define u*_t using all counterfactual rewards on the *same* chosen features and requests. The error relative to that comparator has right-hand side e_t=e_{t−1}+δ_t. Hence

    E||e_t||²_{H_t^{-1}}
      = E||e_{t−1}||²_{H_{t−1}^{-1}}
        − E||e_{t−1}||²_{H_{t−1}^{-1}−H_t^{-1}}
        + E||δ_t||²_{H_t^{-1}}.

All expectations condition on any fixed initial state. The subtracted term is nonnegative. The last term is bounded by the current minimax value times two, computed with H_t. Summing gives a finite bound without assuming that future tasks or candidate edits are independent of earlier selections. The result covers an agent that changes where it wants to measure mistakes and applies previously fixed features to its retained moments. It does not compare to the trajectory an omniscient learner would have generated. It does not permit casually reusing missing labels after changing the old features. In the separate case where all future features and stage budgets are known in advance and fixed, use the final H for every lottery. The 325 lower bound with one row cap per task and one quota per disjoint stage proves terminal optimality under that protocol too.

### Computation

Let S_i be a thin factor with S_iᵀS_i=L_i. Stack the factors diagonally, whiten A by R, put K=S A R^{-1} Aᵀ Sᵀ and Q=(I+K)^{-1}. Then every s² comes from the diagonal of Sᵀ(I−Q)S. Only within-request blocks of Q are needed. An update uses dual coefficients d=Sᵀ Q S(ŷ−b−Au₀). Write u=u₀+R^{-1}Aᵀ d. The last block is a signed entry on each observed key, including observations that never received a direct reward. For two contrasts on the previous and new state, the direct response and the response after re-solving the remaining two systems can therefore be tested exactly. A positive ridge resolves nonidentifiability between representations.

### What is new enough to test?

Statistical leverage, experimental design and the ridge identities are established. Our hypothesis concerns the availability of just one real commitment for all the edits a learner makes after acting, with a sharp target for how close the next **joint** agent can be to full supervision. We need direct comparisons to independent, greedy, uniformly random and ordinary uncertainty sampling. For practical importance, show better next-task reliability or lower training cost for a matched accuracy. A theorem on the least variance of a surrogate minimizer alone cannot establish that.

