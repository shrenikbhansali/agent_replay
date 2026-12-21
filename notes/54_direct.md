# Could a simpler binary estimator account for the gains?

Post hoc. The regression scores of every group in 47, 51, 52 and 53 are already visible. The positive-fraction design beats each individual orientation on equally weighted RMS in 52 but only wins 12/24 cells against fixed_3 (2%). On 53 fixed_3 actually wins all six (2%). This suggests a stronger rival that picks between the two direct orientations. No claim of method superiority if these match it. Use 65,536 replicated first logs exactly as in the corresponding experiments, fully paired for design contrasts. Primary 2%, also 10%, 5% and 25% when available. Focus on the regression coordinate alone.

* Direct rare. Pick the less prevalent of X=0 and Y=1 from the opposite fold. They are the only two symbols consistent with a regression. Estimate the fraction of this symbol on its side times the conditional chance of a regression among reviews. The first-stage variance at scale n is t(1−t) for either orientation when t is the true regression rate. The residual variance is t(h−t)(1/α−2/h)_+ where h is that symbol's prevalence. Thus direct rare is optimal among the two direct orientations at any feasible population. Also show same-sample selection as a biased sensitivity calculation.
* All single. Choose the best single orientation using the worst variance over the compatible line segment including the first-stage term, or the variance at independence, using the opposite fold. At a tie take first index. No numerical optimization. Smoothed margin estimates as in 51 without grid rounding.
* Two direct. Optimize the mixture between the two direct orientations for a product working law and for the worst compatible law. Opposite fold uses the 99×99 grid and rounding in 51. The one-dimensional analytic solution below gives a cheap control, also of interest if numerically close to the full optimum.
* No split. An all-logs Neyman allocation for the two eligible symbols, under product conditional variances with half counts. Combine the two estimated totals with actual symbol counts and denominator n. This is unbiased conditional on the first log. Use all available cases in the two symbols up to budget and enforce one draw per nonempty eligible symbol. Also show equal fractions and equal counts, capped. The existing individual eligibility and cross-fitted Neyman controls in 51 remain.

## Analytic comparison

Let x=P(X=0), y=P(Y=1), t=P(X=0,Y=1). For a weight w on direct X0 and 1−w on direct Y1, the assignment error d is (2w−1)f up to a constant. Put c²=t(x−t), e²=t(y−t). At fixed t minimize

    (2w−1)² t(1−t) + w² c²(1/a−2/x) + (1−w)² e²(1/b−2/y)

over 0≤w≤1, a+b≤α, a≤x/2, b≤y/2. For fixed w sample proportional to wc and (1−w)e capped at capacity. Without active caps the objective is quadratic with unconstrained minimizer

    w = [2t(1−t)−e(c−e)/α−2e²/y] / [2t²(1/x+1/y−2)+(c−e)²/α].

For either saturated side use the fixed allocation formula w=(2t(1−t)+D_y)/(4t(1−t)+D_x+D_y) where D_x=c²(1/a−2/x), similarly for D_y. At both caps w=1/2. Use bisection on the derivative of the concave value in t to get worst-case optimal scores. Use an interior inset of width 1e−10 of the coupling interval for endpoint cases and check gradient and computed maxima. For a degeneracy at a corner the limit of the optimizing designs need not be exactly optimal as rates go to zero. Check via primal/dual gap and report any failures. Implement as a baseline for regression alone. No joint claims.
2026-12-15T06:44:03+00:00
