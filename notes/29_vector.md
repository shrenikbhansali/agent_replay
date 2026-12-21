# One audit for a whole table

## Statement

Same finite-channel experiment and worst-case arbitrary randomized adaptive audits as 20. Let fᵢ take values in Euclidean space Rᵏ. Risk R is the minimax root mean squared Euclidean error of the vector average, e.g. Frobenius error of a transition table. Define

    δᵢ = min_h max_ω ‖fᵢ(ω) − E[hᵢ(L) | ω]‖₂,
    d  = mean δᵢ,
    H² = n⁻² Σ max_ω E[ ‖hᵢ(L)−E[hᵢ(L)|ω]‖² | ω ],
    M  = max_i min_c max_ω ‖fᵢ(ω)−c‖₂.

Use any primal optimizers for H. Choose attaining vector duals Yᵢ(ω), zero for zero radii, with

    Σ_ω Aᵢ(ℓ|ω)Yᵢ(ω)=0 for every log symbol,
    Σ_ω ‖Yᵢ(ω)‖₂=1 for positive radius,
    Σ_ω Yᵢ(ω)⋅fᵢ(ω)=δᵢ .

These follow by distance duality on the finite sup-of-Euclidean-norm space, whose dual is sum-of-Euclidean-norms. Let s≤k be the dimension of the span of all nonzero Yᵢ vectors. If d>0,

    (d − BM/n)₊ / (√B + πs)  ≤ R ≤ √[d²/(1+√B)² + H²].

At B=0 a scalar directional lower bound or an exact Bayes radius may be stronger. For increasing B with B=o(n), s=o(√B), d nonvanishing and bounded M, H=O(1/√n), the sharp constant is again d. No amplification by separate budgets for each cell. R is total Euclidean error. Do not claim a high probability simultaneous guarantee, a distributional confidence set or fixed-B equivalence. Scalar 26 gives the much stronger finite bound at k=1.

## Proof

Upper as in 20, since E‖W−E W‖²=E‖W‖²−‖E W‖² and ‖W‖≤d. The finite-population correction for equal nonzero δ also applies. H may be reduced by discarding first-stage noise on purchased states.

Lower uses an s-dimensional family of perturbations in the invisible subspace, and Bayesian integration by parts on the transcript. Let U:Rˢ→Rᵏ be an isometry onto the dual span. On each positive row choose

    pᵢ(ω)=‖Yᵢ(ω)‖,      uᵢ(ω)=UᵀYᵢ(ω)/pᵢ(ω) whenever pᵢ(ω)>0.

Then ‖uᵢ‖=1 there. Zero-radius rows get a point mass and u=0. Under the distribution pᵢ the conditional expectation of uᵢ given any occurring log ℓ is zero by the dual equation. For θ∈Rˢ, ‖θ‖≤ε<1 draw independent latent states with probabilities

    pᵢ(ω|θ)=pᵢ(ω)(1+uᵢ(ω)ᵀθ).

This is normalized and all logs remain independent with exactly the same law across θ. Given a log, an unobserved state follows the original conditional law tilted by the same factor. Include the auditor's independent random seed in transcript T. Every deliberately requested new state contributes the score uᵢ/(1+uᵢᵀθ) to the transcript likelihood derivative. A repeated or stopped query contributes zero. The increments have conditional mean zero. Their conditional squared norm has expectation at most 1/(1−ε²) because under the untilted conditional law E u=0 and

    1/(1+x) ≤ (1−x)/(1−ε²)      for |x|≤ε.

This remains true after adaptive choice of the index. Thus the trace of likelihood information is at most B/(1−ε²), not B times the number of cells.

Take θ coordinates independent with density a⁻¹ cos²(πt/(2a)) on [−a,a], a=ε/√s. The joint score S=∇ log p(θ,T) has

    E ‖S‖² ≤ π²s²/ε² + B/(1−ε²).

The terms are orthogonal because the likelihood score is centered given θ. For any finite-risk vector estimate g(T), write ν(θ,T)=E[Uᵀτ|θ,T]. Integration by parts coordinate by coordinate gives

    E[(Uᵀg(T)−Uᵀτ)·S] = E[div_θ ν(θ,T)].

Indeed condition on (θ,T), then integrate the joint density derivative, using the prior zero on all cube faces. Transcript constraints and random seeds do not depend explicitly on θ. This derivative uses the *unrevealed mean target conditional on the transcript*, a necessary step for a finite-population target. Finite state spaces, fixed positive tilt and a finite budget justify differentiation, or condition on the random seed first. For revealed cases the value is fixed in T. For unobserved cases the conditional law given θ,T is the original tilted distribution conditional on their own log. The divergence is exactly

    n⁻¹ Σ_unobserved bᵢ(Lᵢ),
    bᵢ(ℓ)=E_p[ fᵢ(ω)·U uᵢ(ω) | ℓ ].

Here E bᵢ=δᵢ by duality and |bᵢ|≤M by conditional mean zero and centering at any enclosing-ball center. Its expected sum is therefore ≥d−BM/n. The upper-tail trim from 26 also works. By Cauchy-Schwarz and contraction of orthogonal projection, worst-case risk is at least this positive part divided by √E‖S‖². Minimize the information upper bound by ε²=πs/(√B+πs) for B>0, or take the limit for B=0. This proves the claim even for biased adaptive procedures. Larger alphabets are allowed. Uniform control of H must be checked rather than inferred.

## Closed forms and the adaptive reuse of labels

For a complete a×b categorical transition table with f(u,v)=eᵤ⊗eᵥ, the residual is

    (eᵤ−1/a)⊗(eᵥ−1/b).

The rest is additive. Every residual vector has norm √((1−1/a)(1−1/b)) and the sum within every row and column is zero. Normalizing the residual by ab times its norm supplies a dual certificate. This exact vector radius differs from adding up the separately optimized scalar worst-case risks. The active dimension is (a−1)(b−1). For a binary table it is one. Summing entrywise confidence radii ignores their correlations. Equal-width sampling includes the finite population correction. Analyze zero-radius forests, square and six-cycle. For the matrix of indicators on one cycle of length L the residual is the signed alternating vector divided by L with norm 1/√L. Compare with per-cell radius 1/L.

For K₂,₂ let Sᵢ be the parity of the unknown grade pair written as ±1. For each score r, the nonadditive residual is cᵢᵣ Sᵢ where cᵢᵣ is one quarter of its signed alternating sum. The same dual sign realizes all directions. This gives a sharp result for R_max, the largest per-score root MSE (the maximum is outside expectation), for an arbitrary finite set of planned scores. For any weights λ in the probability simplex use vector scores sqrt(λ) times their coordinates. The vector lower bound applies, with

    C = max_{λ∈simplex} (1/n) Σ_i √(Σ_r λᵣ cᵢᵣ²)
      = min_{p∈simplex} max_r √[Σ_i cᵢᵣ²/(n² pᵢ)].

The equality follows by convex minimax or by a supporting hyperplane at the maximizing λ. Any coordinate i with a nonzero c must have strictly positive norm at the optimum, else moving infinitesimal weight there yields a √t gain against O(t) loss. The common audit distribution is pᵢ proportional to that norm. Query one sample of B indices and estimate every score by inverse weighting its signed residual with the same indices. Each residual estimate has variance at most C²/B, plus each additive first-term variance. For bounded case scores, H, and effective rank as above, C nonvanishing, this is sharp. Exact at leading order for arbitrary non-adaptive menus, even when a competing sampler can use earlier audited data. Taking more metrics does not necessarily cost more. When all readers predict two binary actions, joint accuracy always has |c|=1/4, so any number of such metrics can share the same uniform rate for *largest marginal expected error*. This does not bound E max or guarantee a correct winner after selection. Differences of joint accuracies only pay on disagreements about whether to switch, where |c|=1/2. The per-direction change-success numerator uses 1/4. Equivalent for all rows with one-dimensional null space via common sign dual, provided the scalar minimizers exist. Do not extend the simultaneous max law to arbitrary multicycle supports without more work.

## Verification and comparison plan

New result as of this entry. Check vector primal and dual numerically, spherical information and transcript derivative by exact enumeration of an adaptive rule, and equality of the common sample allocation vs an independent convex program. Run complete 3×3 severity tables on the two WMT23 NLLB decoders, ternary preference protocol pairs, 5×5 helpfulness/correctness ratings and binary changes. Include the cost and variance of SRS without first grades, conditional categorical residuals, and the proposed projection at common hard budgets. Estimate menus of binary comparisons on the direct readers, partial-label readers, paired and mixed, including all pairwise contrasts. Products of multiple estimates are outside the theorem. Compare costs to independent uniform and separate audits. Worst-case d is not expected empirical error. Compare literature on minimax randomized integration, active inference and multisample missing data. No independence across system comparisons.
2026-12-15T04:36:31+00:00
