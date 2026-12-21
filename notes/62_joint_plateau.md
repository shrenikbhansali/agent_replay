# Balanced routing is optimal for two targets and inefficient for one

Extension after 60–61. This first draft is a conjectured theorem to check against independent numerical designs and the literature. No new model or data selection here. A natural correction to previous emphasis on the ambiguity of fixed first logs is to ask whether evaluators should *create* fair logs if they choose who sees which case.

Same error class as 60. Let T=#01, U=#10, D=#11. R=nε→∞. Risk V is the maximum of the expected MSE per coordinate against worst fixed populations, using fractions. Consider (i) scalar T, (ii) two metrics T,U, (iii) churn T+U or all four T,U,T+U,T−U. Besides iid first assignment allow a fully adaptive system to choose a side for every new case, to interleave reviews of previously queried cases in any order with those first assignments and even to choose the order of cases, always one first grade per case and at most B upgrades. Fixed side means Y first with probability p, independently of other cases. Adaptive but predetermined choosing all Y is allowed. No other observed covariates under either experiment. All conclusions also hold if grouping the reviews into one batch chosen after the first log.

If k=B/R→0 and B→∞ then BV/ε² tends to 1/4, 1/4, 1 respectively, under adaptive assignment and fair first assignment, also for scalar at any fixed p>0. Checkerboard lower from 60 applies to *any* policy since first grades always have zero information. The gradient of churn is twice as large. The upper uses the estimators specified below and the vanishing log variance.

If k→k0>0 finite, write k for this limit, then nV/ε tends to:
1. Scalar, fixed p in (0,1]. With A=(1−p)/p and J=(1/k−1/p)_+, maximize A u + J u(1−u) over u in [0,1]. This equals A from k=p/(2−p) onward (1/3 for p=.5), and (A+J)^2/(4J) below. Here u=lim T/R=lim U/R. Under adaptive assignment take p=1, e.g. for k<1 the constant is (1/k−1)/4 and for k≥1 it vanishes. Thus fair is suboptimal for scalar.
2. T,U jointly. Even with adaptive first assignment the optimal rate is attained at p=.5, uniform split of secondary budget between logged X1 and Y1. Let q=min(k,1), L=(1−q)/q. Then
       V2 = max_{0≤u≤1} [ L u(1−u)+u/(q+(1−q)u) ].
   This equals one from k=(√5−1)/2 onward and is strictly larger below. When q<1, differentiate to get L(1−2u)+q/(q+(1−q)u)^2 strictly decreasing, nonnegative at u=1 iff q≥L. Then u*=1. Otherwise solve for u* in (.5,1).
3. Churn alone, including all four. Same balanced design is optimal against adaptive first assignment. With L as in (2),
       V4 = max_{0≤u≤1} [ 2u + 4L u(1−u) ].
   Equals two for k≥2/3, strictly greater below.
If k→∞,α=B/n→[0,1], then nV/ε tends to (1−p−α)_+/(p+α) in scalar fixed p, zero in adaptive scalar, (1−α)/(1+α) in joint T,U, twice the latter for churn/all four. A zero limit only says smaller order. Estimators do not require true marginals, but can use the band center ε. Pointwise in u never implies oracle access to actual empirical counts.

## Upper bounds

For scalar sample uniformly at most B within logged Y errors (M), use M/(np) times the fraction T among them. Use zero at M=0. Conditional estimator mean T_Y/(np) contributes scaled limit A u. Review conditional variance gives J u(1−u), by concentration of M/R→p and simple random sample variance. For p=1 no log noise. These terms also work at k→0 after multiplying by k. A simple domination uses m≤2R. All asymptotic arguments hold along every subsequence where T/R→u, yielding worst-case bounds by compactness.

For balanced rotation let M_X,M_Y be the two logged error counts and C_X,C_Y estimates of the *counts* of double errors in those strata, i.e. each M times the observed fraction of 11 in a uniform floor(B/2)-capped sample. Use zero for an empty stratum. Independently randomize the two samples. Estimate
    T/n by 2[M_Y−w C_Y−(1−w) C_X]/n,
    U/n by 2[M_X−w C_X−(1−w) C_Y]/n.
These rules are exactly unbiased for every fixed table. For fixed w, the scaled log variance n/ε for either estimate is u+4(1−u)(1−w)^2 in the limit. The review variance tends to 2L u(1−u)[w²+(1−w)²]. Each is from exact finite count formulas (see 61). Put w=(1+1/(1+L u*))/2 using the maximizer u* in (2), with the finite n planning k=B/R. This equals the minimizing w at u*. For any given w the expression is concave in u. The first derivative condition for u* is shared at that w, so the saddle point attains V2. At k→0 use w→.5. For churn and all four take w=1. At this weight the two directional errors have zero covariance, even at finite n. Both sum and difference have the claimed variance and the component errors are no larger. At k→0 the term 4kL u(1−u) gives the claimed limit.

For α>0 first consume each rare stratum relevant to the objective, with size O(R)=o(B). Use the rest for a uniform sample from X0 for T or split equally between X0 for T and Y0 for U, separately capped. For scalar choose the weighted combination of all observed 01 cases in Y1 and the estimated count in X0. Divide each by np and n(1−p) respectively to get frequency estimates. Give the latter weight w=r/(p+r) with r=min(α,1−p). For p=1 use the exact count alone. The limiting log variance is u[(1−p)−w]^2/[p(1−p)], review variance u w²[1/r−1/(1−p)]. Their sum gives (1−p−α)_+/(p+α) times u. At α→0 ignore the common side in the high-k case. In the balanced two-metric or four-metric case use p=.5 and r=α/2 for both coordinates and again add for sum or difference because covariance is zero. Where the common stratum has size below the intended draw count take all. At a positive draw fraction the sample variance term is uniformly bounded at the target scale using T≤2R and the stratum size in the numerator. For finite n where rare strata exceed B use a uniform full-score sample instead, since the large n rule is only applied once B>4R for α>0.

## Lower bounds including the choice of first side

Use the van Trees identity in 60 with a common prior for both target coordinates, and arbitrary uniform-order policies. For fixed 0<u<1 take probabilities ε(u,u,1−u) on 01,10,11 and the rest on 00. Multiply each of the three masses separately by 1+θ_j, adjusting 00 to sum to one. Use iid smooth cosine-square priors of width R^(−1/3). For any linear target f=(f1,f2,f3) on the rare cells and zero on 00, choose the prior direction h=v−f on the rare cells, centering its full data score on 00 as in 60. The conditional increments still factor because unobserved first grades have independent priors conditional on θ, and missing grades have independent conditional laws even after any transcript. The *actual* empirical target is used, as in 60. A policy may react to first grades and prior reviews but may not inspect a case before picking its first side. The equations for V in 60 sum the initial score information over all first assignments and the remaining score information over subsequent reviews. Complete-state contributions have the same expectation regardless of side.

Let p be the subsequential expected fraction receiving Y first. Let r,s denote subsequential expected numbers of reviews in Y1,X1 divided by R. Limits use the *same* prior for all target coordinates. Then r≤p, s≤1−p, r+s≤k. For fixed p,u and v=(a,b,d) the review and log energy ⟨v,Tv⟩/ε tends to
   K(v) = p (ua+(1−u)d)^2 +(1−p)(ub+(1−u)d)^2
           + u(1−u)[r(a−d)^2+s(b−d)^2].
Only rare reviews enter since B/n→0. This identity also follows by summing expected conditional variances over adapted steps with a uniform o(1) perturbation on rare states and O(ε) on the common state. Thus the scaled lower bound for each score is at least
   max_v 2 Σ_j π_j f_j v_j − Σ_j π_j f_j² − K(v),   π=(u,u,1−u).
Use sup when singular. No further dependence on policy. The band truncation uses the same moment and concentration argument from 60. For a fixed fair log p=.5 is mandatory.

For scalar fixed p put q=min(1,k/p), a=[u+(1−u)/q]/p, d=u(1−1/q)/p, b=−(1−u)d/u. Initial means are u/p and zero. The Y review has difference 1/(pq) and the X review (1−q)/(pq). Their total energy is maximized at r=pq, s=0 (an s term vanishes when q=1). This gives K≤u a and the claimed lower bound. For fully flexible p set q=min(1,k), a=b=u+(1−u)/q, d=u(1−1/q); K≤u a for all choices, proving the p=1 value. This also works for p=1 fixed.

For two targets take the maximum of their two lower bounds, convex in (p,r,s) and symmetric under exchanging p with 1−p and r with s. For churn the scalar lower bound has the same symmetry. Thus the value is minimized at p=.5, r=s=q/2 with q=min(k,1), by monotonicity. For T at this symmetric design choose
   (a+b)/2=u+(1−u)/q,   (a−b)/2=1/(q+(1−q)u),   d=u(1−1/q).
This solves the normal equations K(v,·)=π f· and so K(v)=u a. The lower bound u(a−1) equals the expression in (2). For churn choose a=b=2[u+(1−u)/q], d=2u(1−1/q). The resulting 2u(a−1) proves (3). Take sup over u, by continuity at the endpoints.

When k→∞ use u=1 and a prior restricted to the two rare cells 01,10 only. Now K=(p+l)a²+(1−p+j)b² where l,j are the limiting numbers of common X0,Y0 reviews divided by n, l+j≤α, l≤1−p, j≤p. Choose a=1/(p+min(α,1−p)), b=0 for fixed scalar T. For the symmetric bounds minimize once more at p=.5,l=j=α/2, giving the two values claimed. At α=1 only nonnegativity is needed.
2026-12-15T07:35:19+00:00
