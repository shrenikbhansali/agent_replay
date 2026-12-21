# Exact asymptotic value of the first batch

Strengthens 30. General repeated finite types, not only the matching lower-bound family. Information design viewpoint with a robust convex program. This resolves the frequent objection that a competing one-batch sampler can exploit the actual first answers to choose its entire audit set.

## Formula

Use the notation of 30 and limiting w_t>0. For distributions ν_t on type states set m_t=A_t ν_t, and let M be the compact set of such observable vectors. Fix a possible m. Choose strictly positive intensities z_{tℓ} on first symbols. Define

    c(z,m) = Σ_t w_t m_tᵀ z_t,      ρ_t(s) = (A_tᵀ z_t)(s),
    r_tj(s)=f_tj(s)−(A_tᵀh_tj)(s).

The candidate exact leading constant squared for a single batch, after all first labels and with arbitrary estimation, is

    Q² = sup_{m∈M} inf_{z>0, c(z,m)=1} max_j
        Σ_t w_t max_{ν_t:A_tν_t=m_t} min_{h_tj} Σ_s ν_t(s) r_tj(s)²/ρ_t(s).

In particular √B R_batch → Q; C≤Q≤D. Equivalent robust formulation moves the h minimizations before the ν maximizations by convex minimax on the compact fibers (unbounded h set allowed by using compactness on the max side). Use inf when needed. The h vectors for different scores and types are independent decision variables. Scaling z removes its normalization if the criterion is multiplied by c. For fixed m, LP duality over the fiber introduces a_{tj} on observed symbols. Minimize R over z>0,h,a subject to

    c(z,m)=1,   Σ_t w_t m_tᵀ a_tj ≤ R   for all j,
    A_tᵀa_tj≥0,    r_tj(s)² ≤ (A_tᵀa_tj)(s) (A_tᵀz_t)(s)   for all s,t,j.

These are rotated second-order cones. For strict feasibility of numerical calculations impose z≥ε or mix rates toward 1. Avoid treating a finite estimate at a fitted m as a certificate for all possible m.

## Upper

For fixed (z,h), after logs, draw B i.i.d. indices with probabilities proportional to z_{t(i),Lᵢ}, independently of truth given logs. Count distinct labels only. Use

    T_j = mean_i h_tj(Lᵢ) + ĉ/B Σ_draws r_tj(sᵢ) / ρ_t(sᵢ),
    ĉ   = mean_i z_{t(i),Lᵢ}.

Crucial detail: the denominator is the *state's average intensity*, not the realized symbol's. The conditional mean error given logs is the empirical average of

    h_tj(Lᵢ) − Aᵀh_tj(sᵢ) + [z_{t(i),Lᵢ}/ρ_t(sᵢ)−1] r_tj(sᵢ).

For fixed z,h, this is a sum of independent terms centered conditional on the full state vector. Its mean square is O(1/n), so this method is exactly design unbiased. The conditional variance given logs is at most 1/B times

    ĉ × mean_i [z_{t(i),Lᵢ} r_tj(sᵢ)² / ρ_t(sᵢ)²].

Uniformly over state vectors, its factor multiplying 1/B differs in mean absolute error by o(1) from c(z,m) Σ_t w_t E_νₜ[ r_tj²/ρ_t ] for the empirical state laws ν_t and their induced m_t. Use bounded variables, Cauchy–Schwarz and convergent w_t. The two concentration assertions remain true for the **maximum deviations over any fixed finite set of designs** since the sum of their individual error bounds still vanishes (or remains O(1/n) for the mean square). Selecting one such design using all logs can introduce a small bias. Do not claim exact unbiasedness for this data-dependent version.

For every feasible m, choose finite positive (z,h) within η of its infimum. That design has criterion at most Q²+2η across every fiber in an open neighborhood of m: otherwise take a contradicting sequence of state laws and pass to a compact converging subsequence; its limit is in the original fiber. Use finitely many of these neighborhoods to cover M. With a Lebesgue number for this cover, project empirical type-symbol frequencies to the nearest feasible vector, and choose a covering design whose open set contains the resulting small ball intersected with M. With probability 1−o(1) uniformly in the corpus the true m is inside that neighborhood. On the exceptional event use boundedness of the finite design list. This yields limsup B times risk squared ≤ Q²+2η. Then send η to zero. The result is for unrestricted minimax risk; a cross-fitted implementation can restore exact unbiasedness by selecting intensities and h for each row from other first labels only. Test this.

## Lower

Fix m. Take priors with independent states within each type, common law ν_t of that type in its m_t fiber. Logs are i.i.d. per type with the same law under all these priors. Give a batch estimator all B distinct reveals by padding if needed. For any sequence of designs take a subsequence with expected fractions α_tℓ of the B selections in each type and logged symbol converging. These proportions are identical across all the fibers, all coordinates, and any alternatives leaving m fixed. Pass to a further subsequence of approximate optimal procedures as necessary to bound the liminf. Write z̄_tℓ=α_tℓ/(w_t m_tℓ) when the denominator is positive and zero otherwise. Then c(z̄,m)=1 and ρ̄_t=Aᵀz̄_t may have zeros.

Fix j and any ν in the fiber. For any ε>0 let h_t be the weighted projection minimizing Σ_s ν_t r_tj²/(ρ̄_t+ε). Set v_t(s)=r_tj(s)/(ρ̄_t(s)+ε). First-order conditions give A_t(ν_t v_t)=0 (componentwise product). Consider the scalar submodel ν_t(s)(1+θ v_t(s)). It is normalized, positive on the same support for sufficiently small |θ| and leaves every logged distribution unchanged. Write

    J = Σ_t w_t E_ν[f_tj v_t] = Σ_t w_t E_ν[(ρ̄_t+ε) v_t²].

At θ=0 the expected per-query Fisher information in the batch is asymptotically Σ_t w_t E_ν[ρ̄_t v_t²] ≤ J. Indeed condition on all first logs and the selected set. These are θ-independent. Scores from distinct queried states are independent and centered with variance E_ν[v_t² | ℓ] at θ=0. For |θ|‖v‖∞≤δ<1 their variances are at most this quantity divided by 1−δ. Use a fixed smooth prior supported on this interval with finite Fisher information. The prior van Trees lower bound on estimating the prior *population* mean has numerator (J+o(1))² (the derivative using actual w_t) and denominator ≤ B(J+o(1))/(1−δ)+O(1). The fixed-corpus target differs from that mean by O(1/√n) in L², negligible compared to 1/√B. Equivalently use 29 directly on the conditional target, losing O(B/n) in the derivative. Let δ→0 at fixed ε, giving liminf B times risk squared ≥ J. For J=0 the inequality is trivial. All constructions condition on a particular batch strategy through its expected fractions but never on observed outcomes of a given realized experiment.

Take the max over j and sup over the fibers. The normalized z=(z̄+ε)/(1+ε) is strictly positive and feasible. Hence the resulting worst J is at least the local optimal value at m divided by 1+ε. Let ε→0 and take sup over m. This proves the formula, including zero-mass observed symbols. The same argument simplifies the lower bound for the shift family of 30. There, the uniform marginals, uniform signed shifts and conditional nature remove all benefits of conditioning even at a fixed coordinate known at estimation time.

## Useful interpretation

Adaptive designs can use a common state distribution ν across all objectives in the asymptotic worst case. A one-batch adversary may choose different distributions ν_j for each objective, provided all imply the same observable m. A log-independent plan misses even this consistency requirement across objectives and can be more conservative. This produces a hierarchy with a sharp quantitative gap and a concrete convex planner. Verify the proof and compare prior work on active testing, least favorable priors, infinite programming and optimal data fusion.
2026-12-15T04:41:19+00:00
