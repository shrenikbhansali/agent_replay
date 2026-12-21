# The whole review curve at a nonvanishing budget fraction

This extends 29–32 and 39 to B/n→α∈(0,1). It is relevant to the 2%, 5%, 10% and 25% experiments. The first-grade noise now contributes at leading order. The estimator in 16–28 has a role in attaining the sharp value. Compare the fixed-law part carefully with the classical semiparametric literature on missing data, adaptive design and two-phase sampling.

## One-type value

Fix ν on finite states, m=Aν, a scalar f and rates q_ℓ∈[0,1]. Let ρ=Aᵀq. Use ν inner products and the operator

    (Tz)(s) = ρ(s)z(s) + Σ_ℓ A(ℓ|s)(1−q_ℓ) E_ν[z|ℓ].

On support of ν this is self adjoint with 0≤T≤I. The quadratic form is the per-case Fisher information for a tilt with score z of the full state law, after observing the first symbol and seeing the state with probability q_ℓ. The constant vector is an eigenvector of eigenvalue one. Define

    V(ν,q;f) = sup_z { 2 E_ν[fz] − ⟨z,Tz⟩ − E_ν[f²] }
              = inf_{h,v} Σ_s ν_s { Σ_ℓ A_ℓs(1−q_ℓ) h_ℓ² + ρ_s v_s² − f_s² }

where Σ_ℓ A_ℓs(1−q_ℓ) h_ℓ + ρ_s v_s = f_s on support of ν. The extended value can be infinite at singular q. For 0<q<1 solve Tz=f on the support. Set v=z and h=E_ν[z|ℓ]. This is the minimum reference variance subject to unbiasedness for every state in the support, by quadratic duality or Cauchy–Schwarz. Extend h arbitrarily to absent symbols and v to absent states by the displayed equality. Feasibility on all states is then automatic. In the interior the second expression equals

    inf_b Σ_s ν_s [ Σ_ℓ A_ℓs b_ℓ²/(1−q_ℓ) + (f_s−(Aᵀb)_s)²/ρ_s − f_s² ],

where b=(1−q)h. It is jointly convex in the design variables (q,b) before minimization and linear in ν. V is convex in q and concave in ν. At boundary q use the supremum definition; the expressions agree on the support by the finite-dimensional variational identity, with the usual zero perspectives. The centered dual

    V = ⟨f,(I−T)f⟩ + sup_u [2⟨u,(I−T)f⟩−⟨u,Tu⟩]

follows on writing z=f+u. We can force E_ν u=0 at no cost. This form explains the distinction from efficiency for a population mean in an iid experiment. The first term is the residual uncertainty in the *finite-corpus target itself* even if the population law is known.

## Sharp values

With the notation of 39 and c(q,m)=Σ_t w_t m_t·q_t≤α, define

    G_α(ν)² = inf_q max_j Σ_t w_t V(ν_t,q_t;f_tj),
    C_α(m)² = sup_{ν:Aν=m} G_α(ν)²,
    Q_α(m)² = inf_q max_j sup_{ν:Aν=m} Σ_t w_t V(ν_t,q_t;f_tj).

The limits of √n times root minimax risk on the local neighborhoods are C_α(m) for fully adaptive and two-wave, Q_α(m) for a single batch. For the global problems take the separate suprema over feasible m. As in 39 a single pilot of o(n) labels suffices, and pointwise sharpness uses neighborhoods of a law that shrink more slowly than the Fisher perturbations. One may restrict all infima to 0<q<1 with strict slack in cost without changing them: mix with a constant rate α/2, use convexity in q and finiteness of the constant-rate bound uniformly over all laws. For a scalar score Sion again gives C_α(m)=Q_α(m). For k scores Q_α(m)²≤k C_α(m)² by averaging any k competing laws in the batch dual, concavity and nonnegativity of V. A one-dimensional null space need not suffice for equality when α>0, because which additive parts have high first-stage variance can now depend on the unobserved joint law. Test this.

## Lower proof for arbitrary adaptive schemes

Fix m and a tuple of latent laws ν in its fibers. For each type perturb the probabilities additively in a fixed orthonormal basis of the zero-sum subspace of the state simplex. Use independent cosine-squared priors on a small box around zero. In interior cases use half-width n^(-1/3) for the n^(-1/4) neighborhoods of 39; for a general ε_n use any o(ε_n) half-width that is ω(n^(-1/2)). At the boundary first replace each ν_t by (1−δ_n)ν_t+δ_n Uniform_t where δ_n=o(ε_n) is much larger than the half-width. Then all laws in the prior have positive masses. With probability 1−o(1/n) the empirical expected first-symbol frequencies lie in the local neighborhood. The same works for the local oracle experiment if restrictions are on the laws themselves. Clip estimates for trimming as before.

Include the random seed in the transcript and write q̄_tℓ for a subsequential limit of the expected fraction of rows whose log is ℓ in type t that were queried, meaning E[#queried at tℓ]/(n_t m_tℓ), for m_tℓ>0. It belongs to [0,1]. Put zero at absent logs. All possible limits obey c≤α. For each coordinate test a fixed perturbation direction a_t=ν_t u_t in that simplex tangent space, with E_{ν_t}u_t=0. These directions can be chosen after taking the subsequence because the prior did not depend on them. Write p_t for the current perturbed law, so its directional score is u'_t=a_t/p_t (zero at ν_t=0). This is bounded uniformly over priors and approaches u_t on every original positive state. Let S be the full scalar directional score of prior and transcript. The initial increments are E_{p_t}[u'_t|ℓ] for all observed logs. Each distinct reveal contributes u'_t(s)−E_{p_t}[u'_t|ℓ]. It is conditionally centered, even at an adaptively chosen case. Orthogonality of martingale differences, vanishing probabilities of absent symbols, uniform continuity on the original positive logs and o(n) prior information imply

    E S²/n → Σ_t w_t ⟨u_t,T_(ν_t,q̄_t) u_t⟩.

Let τ be the actual empirical score for a coordinate, η its posterior conditional mean given parameters and transcript. The states of unrevealed cases remain independent given these data, tilted by their own first logs only. Thus n E Var(τ|parameters,transcript) converges to

    Σ_t w_t Σ_ℓ m_tℓ (1−q̄_tℓ) Var_ν(f_t|ℓ) = Σ_t w_t ⟨f_t,(I−T) f_t⟩.

By prior integration by parts, E[(estimate−η) S]=E[∂_a η]. A revealed state is fixed in the transcript and the derivative of an unseen conditional mean is Cov_p(f_t,u'_t|ℓ). Thus this expression tends to Σ_t w_t ⟨u_t,(I−T) f_t⟩. Applying the inequality

    n E(estimate−η)² ≥ 2 E[(estimate−η) S] − E S²/n

and adding the conditional target variance yields the centered dual above for all directions. Supremize over directions, then maximize the coordinate at the common q̄ and lower bound by G_α². The ν tuple was arbitrary.

For the batch case the expected counts are *identical for all ν in each fiber*. Both the uniform smoothing δ_n and all additive perturbations have the same effect on the first-symbol distribution regardless of the hidden law. Hence the subsequence for q̄ can be taken once and the bound applies to every ν and every coordinate. This gives the larger Q_α² upon optimizing. This argument needs an identical law of the observable perturbations, not merely identical unperturbed logs. Clipping and compact subsequences of asymptotically optimal algorithms justify the liminf.

## Upper proof with a hard cap

For interior q choose a separate h_tj,v_tj per coordinate satisfying the pointwise equality for every state of the type. For a known law use the optimal inverse. For the batch minimax at fixed m, q, choose h,v robust over the fiber: apply Sion on the linear-in-ν, convex-in-h perspective criterion to exchange inf_b and sup_ν. Variables are independent across t,j, so the max does not require sharing the h,v values across scores. The joint primal is a cone program with the cost constraint, separate dual log potentials for the state-law fibers and the quadratic perspective constraints. Strict slack and a finite cover of laws (oracle/design) or m (batch) suffice as in 39.

For a fixed design and coordinate write G(s,ℓ)=(1−q_ℓ)h_ℓ+q_ℓ v_s. After observing all logs, on each type-symbol stratum of size M use b=ceil(q_ℓ M) distinct uniform random indices, independently over strata. Add its estimated total

    M h_ℓ + q_ℓ M / b ⋅ Σ_selected (v_s−h_ℓ),

using zero for an empty stratum. If total requested exceeds the budget, switch to uniform sampling from the whole pool and estimate the sum of G by the ordinary sample total estimator. The event has exponentially small probability by slack in cost for any finite list of bounded designs at their intended laws. It is always possible to use the fallback without conditional bias. The conditional expected total is the sum of G in both cases. Its unconditional expectation is exactly the target total.

For a regular stratum put x_i=v_(s_i)−h_ℓ. Conditional variance of the second-stage total is (q M)²(1/b−1/M) S²_x, where S² uses M−1. Since b≥qM, this is at most q(1−q) Σ x_i² + O(1) uniformly over M and state sequences for bounded x. For M≤1 the variance is zero. Add the first-stage variance Var(G|s_i) across cases. By the mixture variance identity their sum, including expected second-stage bounds, is at most Σ_i E[(score−f_i)²|s_i]+O(1) for the original Bernoulli rule with h on nonreviews and v on reviews. This proves the desired 1/n leading upper. Costs are pathwise bounded after fallback.

For a pilot depending only on paid true states, sample o(n) random indices independently of first logs, use a finite-cover design and spend at most B minus the pilot size, drawing the main sample with possible pilot overlaps. For m localization in the batch strategy use a simple random subset of o(n) first logs for design, with inverse reweighting of the complement by type as in 39. Its variance contribution is O(discarded/n²), negligible. First-stage averages in the remaining group still have independent logs conditional on the planner. For both estimators rare planning mistakes preserve unbiasedness and cost by construction. The expected squared error on a wrong selection is O(1/n), by the same bound on the regular part plus O(1/n) even for the fallback, so a vanishing error probability suffices. If the selection can be far from the intended law with probability exp(−c√n), even bounded error suffices. This yields two waves and a single batch with exact finite design unbiasedness.

## Relation to sparse reviews

With q=α z and b=(1−q)h in the variational formula, α V has leading term E_ν[(f−Aᵀb)²/ρ_z] with lower bound that expression minus α E_ν f². Any fixed positive design with c(z,m)=1 gives the matching upper after α→0, by using the same b and small enough α. Thus α times the squared proportional constants tends to the respective squared sparse constants. Compactness and the finite-cover argument give the upper uniformly when taking outer suprema. This is consistent with, but alone does not prove, the joint sparse limit for arbitrary B=o(n).

## Next tests

Derive low-dimensional closed forms or independent conic primal/dual verification of the formula, including strict counterexamples at binary grades. Check 2%, 5%, 10% and 25% on 42. A larger computational experiment should compare a practical margin-trained design that approximates the robust optimal q,h with simpler rare and equal-weight estimators. This could replace the simple pilot in the paper if it is useful, retaining all failures. No blanket finite optimality claim.
2026-12-15T05:29:26+00:00
