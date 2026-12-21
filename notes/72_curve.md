# Simultaneous adaptation to all error caps with one ordering

Parents 66, 68, 71. This is a newly derived procedure after the 64 physical data were validated but before any 69 X queries. Keep the 69 primary plan and 64 physical estimates. CPU check before new prospective measurements. All prior test panels now development for the new method. No external circulation. The old quota and two-phase estimators are essential prior work. The potential contribution here is a risk-optimal *schedule* of how many failures to verify without a calibration sample or knowing the cap.

## Motivation

The dense constant has an optimal verification rate r(m) strictly between zero and one at positive error prevalence m. It can be expensive to inspect every positive. Yet at vanishing prevalence with n*m not necessarily larger than log n one may need to guard against missing even one regression. An advance reserve at the wrong prevalence or a fixed pilot can pay that price. A way out is a nonlinear reservation schedule, integrating over uniformly chosen old-model checks. It is even possible without fitting anything. Analyze M=n (at least k+1). For any nondecreasing integer function j(c) with j(0)=0 and 1<=j(c)<=c, use a random ordering, keep the longest prefix with
   K + k j(C) <= n,
where C is the number of Y errors in those K cases. Sample j(C) of those errors uniformly and verify all k predecessors. Estimate T_i/n by (C/K) times the fraction of reviewed rows where X_i was correct, zero for C=0. The repeated Y requests must never be issued on credit. One can take the largest batch b satisfying K+b+k j(C+b)<=n. If none fits and at least one call remains, try a single Y, admitting it if affordable, otherwise drop and end. For a maximum increment bounded by d0 this uses O(k d0 log n) waves. All predecessors go last.

A prefix has uniform order conditional on the admitted unordered set, regardless of the composition. The first K true T values averaged (a latent statistic) are unbiased by exchangeability since K>=floor(n/(k+1)). The subsampling step preserves this. Conditional on K,C the j(C) checked cases are a simple random sample from all m*n errors, by symmetry on the Y errors. The exact risk and confidence sets as in 69 apply with C retained in the multiplier C/K, j(C) used as the conditional hypergeometric draw size. For r=n-K-k j(C)>0, the terminal probability multiplier is (n m-C)/(n-K) only if K+1+k j(C+1)>n. For r=0 or a census the multiplier is one. Coverage of m from K uses the largest possible c at K or K+1. This does not rely on asymptotic coverage or equal-accuracy old models.

## The curve at M=n

Take the optimum of 71 at e=m, gamma=1 and h=k m. Write r(m)=z/a, a=1/(1+k m r). For m>.5 just extend by r(.5). The deterministic locus of expected positive fraction and verification fraction is
    y = m/(1+k m r(m)),   d = m r(m)/(1+k m r(m)).
Use j(c)=ceil(n d(c/n)), extending by d(y)=r(.5)y above the value corresponding to m=.5 and d(0)=0. Then j(0)=0, j(c) in [1,c] and is nondecreasing. To verify the monotonicity, let t=m r, l=k t and D=1+l-r. The stationary equation is
    A=k m(1-m) r^2 = D/(D+2).
At fixed m the two sides cross with left minus right increasing through zero. For example d log A/dr=2/r and d log RHS/dr=2(D-1)/(r D(D+2)), which is smaller. At fixed t the left decreases with m and the right increases. Thus t and d=t/(1+k t) increase smoothly. At fixed y, r=(1/y-1/m)/k. Derivatives of log left and right with respect to log m at a root are
    (1-2m)/(1-m) + 2/l,    2(1+l-r/l)/(D(D+2)).
For m<=.5 the left derivative is higher by D>=l. Thus y increases smoothly too (at fixed m increasing y decreases r). At zero the equation gives 1-r = k m+O(m^2), e.g. implicit differentiation near r=1. Hence d(y)=y-k y^2+O(y^3), and d is Lipschitz on the full interval for fixed k. It is convenient to find j(c) by integer bisection using r=j/c, m=c/max(n-k j,2c) and the sign of A(D+2)-D, without a lookup table.

## Candidate result

This one algorithm for each fixed k and M=n attains the optimal minimax limit for every fixed cap 0<e<=.5 in 71 AND every e->0 with n e->infinity in 68. The proof does not assume the estimates can achieve a pointwise minimax bound for the overlap, which is unknown. In particular a quota that verifies all positives may beat it on low-overlap tables, and can be preferable if a safe finite comparison with random profiles is requested.

For fixed m>0, C/K->m in probability from the uniform permutation (e.g. variance of the admitted mean is at most the variance of the first floor(n/(k+1)) observations). K/n bounded below, an increment of j is bounded, so the residual is bounded. This forces K/n to the unique a with a+k d(a m)=1, and j(C)/C->r(m). The variance of the full latent mean is exactly E[(1/K-1/n) S_T^2(admitted)] as in 66. For a convergent sequence of tables with conditional regression fraction v among Y errors, the contribution of this term times n tends to (1/a-1)m v(1-m v). Conditional additional variance is
   (C/K)^2 (1/j(C)-1/C) S_T^2(admitted positives)
with zero for C=0,1. Conditional on K,C the expected sample variance on positives equals n m/(n m-1) v(1-v). Therefore n times the second term tends to (1/r-1)m v(1-v)/a. All terms here are bounded after scaling by n because j(C)>=const C. Their sum is P_m(a,a r,v). This is at most the worst risk at m, which is nondecreasing in m by nesting the model classes (or by the program). Compactness along sequences gives the upper for any fixed cap; include m->0 by the bounds below.

For m->0, j(C)<=C gives K>=n-k n m by comparison with 66. The first variance times n is bounded by (1+o(1)) k m^2 v from convex domination. By upward rounding, C-j(C)<=(k+o(1)) C^2/n uniformly for C<=n m, so the scaled second term is at most (k+o(1)) m^2 v(1-v) n m/(n m-1). For bounded counts the extra variance vanishes exactly eventually. Since v+v(1-v)<=1 this proves n V<= (k+o(1))e^2 at any vanishing cap with n e->infinity, as required. The bound allows the actual m to be much smaller than e. No tuning to a lower bound on m, number of pilot observations or proliferation of model switches is needed.

## Check plan

Attempt to refute the analysis before promoting the procedure. Enumerate all small joint populations and exact design risks, compare independent rounding implementations and monotonicity over k, verify the rare and dense envelopes numerically, measure estimates with finite coverage against both 66 and the full grid of alternatives in 64/69. Preserve failed attempts. Include arbitrary correlation across predecessor errors. The strongest risk challenge will likely be highly positively correlated releases, for which the actual regression fraction v may be small and nearly every submitted X call is useful. Specify any new physical experiment in a separate note after checking this. Search survey sampling and statistics sources on sequential stopping and functional costs, multi-phase verification and effective sample size. No claim about priority of generic subset symmetry, stopping, inverse probability or conditional estimation.
2026-12-15T08:31:26+00:00
