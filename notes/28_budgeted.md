# Fixed-budget, post-log design

Parent 27. Keep the original estimands, including observed F numerator, joint criterion and probability of a recorded regression. Prospective design with independent randomized first labels distinguishes the two inequalities below.

## Conditional benchmark

After fixing the first observation on each row, the feasible states are the product of the columns that could have generated the observed symbol. Suppose m rows have nonzero score width w, the same on each such row. A procedure required to handle every compatible assignment, conditional on the observed log, has exact minimax RMSE

    w m/(2n) r(m,min(m,B)).

Subtract row midpoints and draw a simple random sample without replacement of ambiguous rows, using the finite shrinkage factor. The lower bound follows by restricting each interval to its attainable endpoints and using the sign prior of 26. With unequal widths this common-width statement does not apply. Exact recovery without error requires querying every ambiguous row even adaptively, since an unqueried compatible outcome can be changed without changing the transcript. This is stronger than a guarantee over the logging design. A nested policy on a path can cost zero second answers in expectation-unbiased estimation but many for a conditional guarantee.

## Estimators

Use any surrogates g(e,j), defined before observing the logs, with the mean across the two possible endpoints j of each true edge e exactly f(e). Their first-label variance is a genuine cost. Given a realized log j estimate their sum using the conditional means a(j) under a positive reference plus sampled residuals g(e,j)−a(j). This remains unbiased over logging and auditing whenever the estimate of g is unbiased conditional on all logs. For ordinary AIPW take g=f. To transfer the inverse from 20 to capped auditing take

    g(e,j)=(1−q_j)a(j)+q_j z(e),   a(j)=Eμ[z|j],   T(q)z=f .

The design rates q optimize the provisional score. After seeing first labels, a fresh fixed-size design with the appropriate *actual* inclusion weights is mandatory. Under these rates the conditional residual standard deviations are q_j sdμ(z|j). To transfer a hard minimax projection let g=f+h(j)−Aᵀh(e). The latter has constant value on every symbol for additive scores.

## Optimizing the preliminary rates

With budget p under the working law, minimize reference variance v(q)=⟨f,T(q)⁻¹f⟩μ−⟨f,f⟩μ averaged over rows with full support. The inverse denotes the restriction to feasible edges. The objective is convex by its supremum representation in the variational quadratic problem. The derivative with respect to q_j is −w_j Varμ(z|j) for the chosen row, where w_j is the reference mass of observing j, including 1/(2n). This gives a computable optimality gap by a linear fractional knapsack. For stability impose a small positive floor while fitting. Compute a gap to the unrestricted budget using the full linear oracle.

At the current q use the minimizing g above. For fixed g, reoptimizing the rates has the capped Neyman solution q'_j ∝ sdμ(g|j). This majorizes the true function v(q') and is tight at q. Thus the value never increases. The argument uses the conditional variance decomposition into Var(g | edge) plus the residual second moment times 1/q'−1 (averaged over j). All logging costs and input distributions are fixed. No need to claim convergence rates. Check monotonicity, actual optimality gaps and whether the more complex step matters.

## Protocol

Compare conditional methods (ambiguity sample, conditional AIPW with uniform eligible or stratified allocation by standard deviation and by conditional mean) and prospective methods (projected residual, fixed inverse, jointly optimized inverse). Eligible candidates are partitioned into at most six equal-count strata ordered by the given quantity. Keep each stratum's allocation positive, then repeatedly buy the largest next reduction in variance under the working law. Within each stratum choose uniformly without replacement. Skip any groups already settled. All methods have a common hard cap floor(.02 n) and higher rates reported separately. On real cohorts evaluate independent first-label realizations with exact conditional variances for all second queries, and exact first-stage variance. Include Monte Carlo error and at least one realized and reproducible capped decision. Report the realized cost distribution. Do not drop inferior controls or change the preplanned prior on seeing an outcome. Reserve the terms minimax, optimal and unbiased for their stated scopes. Use 20-minute CPU allocations.
2026-12-15T04:30:16+00:00
