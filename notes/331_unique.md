# When at most one plan can pass, the price of a check changes

Dec 17, 06:24 UTC. Motivated by TaskBench. A failed graph check does not tell the agent how to correct the wiring. But a valid match implies all its alternatives would have failed. Can one use this *before* checking the plan when deciding what to check, and *after* when changing the agent?

## Exact result for a full stream of single attempts

Consider K distinct candidate plans for a request. One or zero plans can pass. The unknown vector y on the slate is therefore in {0,e₁,…,e_K}. The zero state covers the case that the correct answer is outside the slate. The target is a known offset plus C y, where column c_a describes the update **if this plan passes** relative to no pass. Any response defined separately for each possible outcome has this form. There is no zero-sum requirement. For a stream of requests take the sum of their contributions. The vectors may contain millions of affected weights. Set G=CᵀC and d_a=G_aa. Allow at most one query per request and unbiasedness for every such table. Minimize worst-case total mean squared error.

Discard inactive columns. If there is only one active column, check it and recover the target exactly. Otherwise, write Δ≤={λ≥0,Σλ≤1}. For a single request define

    F(p,λ) = Σ_a d_a λ_a(1−λ_a)/p_a − dᵀλ + λᵀGλ.

**Claim.** With one check on each request, the exact minimax risk is the sum of the following numbers, even if checks can be adaptive over requests and decoding is arbitrary:

    min_{p∈Δ} max_{λ∈Δ≤} F(p,λ)
     = max_{λ∈Δ≤} (Σ_a √[d_a λ_a(1−λ_a)])² − dᵀλ + λᵀGλ.

At a saddle point, draw the action with law p_a ∝ √[d_a λ_a(1−λ_a)], and write to the next agent the vector

    Cλ + c_a(y_a−λ_a)/p_a.

Thus checking a plan and then learning only if it passes can throw away signal, even when the full update changes only on a pass. The subtracted prediction is chosen to equalize the error across the most difficult outcomes. It need not predict empirical frequencies. Unlike the rectangular bound, the best center for an action can depend on the *angles* between the candidate updates.

### Proof

Choose independent latent answers with probabilities λ on the proposed plans, allocating probability 1−Σλ to no pass. Let I_ia indicate the adaptive decision to check option a on task i, and p_ia its unconditional probability over latent answers and the experiment. The variables U_ia=I_ia(y_ia−λ_ia) are mean zero and orthogonal with variances p_ia λ_ia(1−λ_ia). This follows by the same conditioning as in [325](325_budget.md). For an unbiased rule T,

    Cov(T,U_ia) = λ_ia(1−λ_ia)c_ia.

Indeed, on paths selecting a the distribution can depend on its binary answer alone once the other tasks are fixed. Compare e_a and no pass. Paths where another option is selected or this task is skipped see identical inputs under the comparison. Hence the difference of the two expected restricted outputs is c_ia. All other possible latent answers give the same distribution on those selected paths as no pass. This argument permits using a no-pass table of zero prior probability, since unbiasedness is required there.

Projection and the total variance identity imply

    E||T−E[T|y]||² = tr Var(T) − tr Var(Σ_i C_i y_i)
                       ≥ Σ_i F(p_i,λ_i).

This proves a lower bound after minimizing over feasible probabilities and maximizing over priors. Fixed λ gives the square-root allocation by Cauchy–Schwarz. For fixed p the function is concave in λ since G ⪯ diag(d/p) by weighted Cauchy–Schwarz. The dependence on p is convex. A maximizing λ exists by compactness of Δ≤. If at least two nonzero columns are present, the maximum is positive by using two small positive masses. At the maximizing prior each active column has 0<λ_a<1. Otherwise moving a small mass to a missing active column increases the squared sum by order square-root of the move, and the smooth terms change only linearly. This establishes interior p on active actions. Differentiate the minimized objective at that λ using its unique response p. Its first-order maximum condition is exactly that of F at fixed p. This gives the saddle point.

Under that fixed experiment the displayed write is unbiased. For any specific answer y, put U=diag(d/p)−G ⪰0. Conditional mean squared error is exactly (y−λ)ᵀU(y−λ). At y=0 this is λᵀUλ. At y=e_a it increases by U_aa−2(Uλ)_a, precisely the a-th coordinate of the gradient of F in λ. At the saddle point the maximum increase among 0 and all those coordinates equals their average under the least favorable prior. This follows from the first-order condition on Δ≤. Hence worst-case risk equals F. Use independent draws across requests so their errors add. This also gives an inexpensive deterministic certificate for approximate saddles, namely

    gap = max(0,max_a g_a)−λᵀg,      g=diag(U)−2Uλ

when p exactly minimizes F at the chosen λ. This is a worst-case MSE gap, computable without any outcomes.

### Scale

For equal-length columns ||c_a||=s with Σ c_a=0, the symmetric saddle p=1/K, λ_a=min(1/K,(K−1)/(2K)) is exact for K≥2. The risk for K≥3 is (K−2)s², compared with K²s²/4 if one allows arbitrary responses. For K=2 the unique risk is s²/4 versus s² for arbitrary responses. With K≥3 the positive-only write has worst-case (K−1)s², already within s² of the unique optimum in this example. A midpoint intended for rectangular responses, even with a uniform optimum there, pays K²s²/4 on the no-pass state. Thus the loss can scale quadratically instead of linearly in the number of proposed changes. Full supervision remains an expensive different experiment.

### Limits and extensions

For an expected budget B with independent skips allow Σp_i≤1 per request and Σ_i,a p_ia≤B, put c_a(y_a−λ_a)/p_a equal to zero on a skip, and always include Cλ. The same sum of F yields the saddle game, with capped row sums by [325](325_budget.md) for a fixed prior. The risk formula includes the skips. For a hard quota smaller than the number of requests, negatively coupled skips can change the cross terms. The adaptive lower bound remains, whereas the matching upper bound above is claimed only for independent sampling under an expected quota or enough checks for all rows. No result here applies directly to WebShop where several proposals might be accepted.

For a measured learner take C_i=H^{-1/2} A_iᵀ L_i, then divide risk by two as in [328](328_learner.md). The within-row Gram is L_i−S_iᵀQ_ii S_i. No large readout-space vectors need be stored to compute the sampling probabilities. Curvature, proposal generation and coefficients must precede the check. Re-estimating the features using those checks requires a new analysis.

