# Stronger finite result for label budgets

This improves 20 by removing the subtractive lower-bound error, using the classical finite-population minimax shrinkage rule. Check against hypergeometric estimation (Trybuła 1985 and earlier papers). The contribution sought is the reduction after an arbitrary first observation and adaptive, capped reveals.

## Parameters

Use the definitions of 20. Let m be the number of active cases with strictly positive distance δᵢ. Let F bound the score ranges. Choose 0 ≤ B < m, define

    r(m,B) = √(m−B) / [√(m−B)+√(B(m−1))].

At B=0 set r=1. Set r=0 at B=m. Then

    r(m,B)/(1−B/m) ⋅ [d−BF/(2n)]₊  ≤  R_B
               ≤  √[ d²/(1+√B)² + n⁻² Σ (1−pᵢ)^B κᵢ² ],

with pᵢ=δᵢ/(nd), κᵢ² the largest conditional first-score variance. When B≥m the lower bound is zero. When d=0 use all pᵢ=0. Zero budget has upper bound √(d²+H²). For equal positive radii, replace 1/(1+√B) by r(m,B), and (1−pᵢ)^B by 1−B/m on the active set. Cap B by m in this alternative, and use leftover budget to remove additional first-score variance by verifying inactive cases. A more precise lower bound, below, applies with uneven score ranges. For bounded F, κ, d bounded away from 0 and B=o(n), both sides have leading term d/(1+√B) including its constant. If B increases and H=O(1/√n), relative errors are O(B/n) apart from negligible constants. There is no general claim of relative tightness when d is small.

## Upper

The with-replacement proof of 20 goes through with first-score variance reduced. On every verified unit substitute Aᵢᵀ hᵢ(ωᵢ) for hᵢ(Lᵢ). Conditional on sampled indices and fixed truth, the remaining first-score error is centered and orthogonal to the correction. Unit i is missed with probability (1−pᵢ)^B. If the nonzero δᵢ all equal δ, instead sample B distinct units uniformly among m. For B>0 multiply their mean residual by m/n. This is unbiased for the full mean residual μ. Its variance is at most (m−B)/(B(m−1)) ⋅ (d²−μ²). Shrink toward zero by γ=1−r(m,B) to cancel the coefficient of μ². The worst-case correction risk is at most r²d². For B=m the residual is exact. Inactive cases are any units where δᵢ=0. These can still have κᵢ>0. Spending on those changes finite risk.

## Lower, including adaptive selection

Take independent signs with common unknown mean θ, and conditional states from the maximizing dual distributions Pᵢ⁺,Pᵢ⁻. Fix inactive units to known constants. All first symbols are independent of all signs. With ℓ the first symbol at i, set

    kᵢ(ℓ) = ( E₊[fᵢ | ℓ] − E₋[fᵢ | ℓ] )/2 .

Its unconditional mean is δᵢ and kᵢ≤F/2. Give the sign as well as the state whenever an active row is audited. Pad any strategy to B distinct active reveals by this more informative experiment. Conditional on θ the revealed signs in chronological order are i.i.d., independently of the logs. All extra randomness of the states and strategy is θ-independent given the logs and observed signs. On the remaining set U of m−B active rows, the posterior of θ depends only on these B signs, and given θ and the transcript the unrevealed signs are still independent with mean θ.

By total variance, discarding nonnegative variance within sign-state mixtures and applying Cauchy to the remaining diagonal terms, posterior variance of the target is at least

    (Σ_U kᵢ/n)² { Var(θ|S) + E[1−θ²|S]/(m−B) }.

For fixed logs define G=(Σ_all kᵢ−sum of B largest kᵢ)/n. The squared coefficient is at least [G]₊² for any selection. This lower term depends only on logs, independent of S. Jensen lower bounds its expectation by [d−BF/(2n)]₊². A tighter replacement is [d−T]₊² where

    T = min_t { B t + Σᵢ E[(kᵢ−t)₊] } / n .

Indeed the top-B sum is the pointwise minimum over t of this expression without the expectation. The expectation of a minimum is no larger than the minimum of expectations. Compute T by filling B units of the largest k values weighted by their symbol probabilities. Negative k can be included in T. Use the positive part only after subtracting T. Can further replace [d−T]₊ by the analogous lower bound with all k signs reversed, taking the better certificate when relevant. For B=0 and any strictly positive radii the positive sign certificate already gives d.

To evaluate the expectation in braces choose the least favorable prior for estimating the mean of m signs from B observations without replacement. The sample sign mean times γ=1−r(m,B) has constant risk r² for every fixed sign vector. For 0<B<m−1, draw t=(1+θ)/2 from Beta(a/2,a/2), then i.i.d. signs conditional on t, with

    a = m B (1−γ)/(mγ−B).

The posterior mean of the population sign mean is exactly γ times the sample sign mean. It has Bayes risk r² by the constant risk identity. Its expected posterior variance is also (1−B/m)² times the expectation in braces. The expectation in braces therefore equals r²/(1−B/m)². For B=m−1 use θ=0, and for B=0 use a uniform prior on θ=±1. This proves the finite lower bound. The argument works with repeated requests and arbitrary randomized biased choices. A full proof should spell out that lower bounds remain valid after granting more information.

## Exact special cases and a prediction

If all active distances are equal, H=0 and kᵢ=δ on the dual experiments, the two sides match at every budget. These include a binary change indicator with arbitrary full support (a cycle with opposite signs), plus any known additive term that is constant on a state's observation support. For an indicator of a single cell on K₂,₂, k=1/2 on its two incident endpoints and zero on the other two. The crude lower bound then has coefficient 1/4−B/(2n), before correction by the finite factor. Additive accuracy differences have d=0. A binary comparison of two joint cell successes has radius zero unless the two predicted change bits differ, in which case it is 1/2. A difference of changed-success numerators has radius 1/4 exactly when the predicted change bits differ. Prediction before the hard-budget experiment is that on OLMo 1B route tasks the prices of rankings are substantially smaller than the price of a single reader's numerator (at least a factor four). Ranking may already be solvable much more simply by querying only ambiguous first answers.

## Planned checks

Test rational finite n and every budget against exact risk, enumerate unequal radii and compare small oracles, dual trimming and with-replacement vs without-replacement designs, verify the hard cap and retained unique counts. Use case-specific graph computations and matched simple baselines, e.g. uniform query of fixed size and conditional ambiguity sampling. The worst-case procedure may perform poorly on skewed real data. Do not read minimax results as an average-case dominance claim.
2026-12-15T04:24:52+00:00

First finite suite in 7758988 incorrectly tested equalizer risk at B=0. With no observations the procedure estimates the midpoint. It is exact at balance, and attains worst-case risk at extremes. Test now checks every B=0 risk directly and worst-case equality over all counts. B>0 retains the per-count equalizer check. There is no change to the estimator or bound.
