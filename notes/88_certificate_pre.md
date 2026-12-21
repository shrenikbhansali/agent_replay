# Integer certificate at a realistic panel size

Parent 87. New analytical result to test before using in the draft. No data selection within the n=50,000 W=2 complete information game. This is the natural block size and price in 69 (one 13B or 7B release with two predecessors). The theorem takes a worst case **over every bit table**, not over those reviews. Use integer arithmetic for these guarantees and separate all empirical data results. No GPU needed. Short CPU jobs as in 87. Exact algorithms and inputs below are frozen before running. Preserve any failures.

Forecast D2/W >33 and D4/W <=2 at n=50,000 W=2. The D2 proof is 87, x0=1/171, alpha=6, lambda=1/28. Check the inequality exactly. The D4 upper should have an explicit certificate independent of numerical minimax solves and Monte Carlo. Also verify the elementary sequential lower from the algebra of 85. Later compare the actual algorithm as a replay on 69. This is also a prospective distinction between a decision rule and our assumptions on grades. Even if the bound holds it is about worst cases, so on 69 I still expect quota to beat this algorithm by at least 3% actual design RMSE.

## Four-wave rule

n=50,000 W=2 N=25,000 p=6250. Every rule uses the 85 common uniform order, 3 Y waves and 1 old wave, omitting empties. First p Y give H. At H<=250 let L be the least power of two >= 2n (W(H+.5)/p)^(.75). Equivalently compare fourth powers after clearing denominators. Query Y up to n−L, giving c hits total. Set rho=N L²/n². For this branch reserve
    h = W min(floor(L/(2W)), c+1+floor(c L/(n−L))+floor(sqrt(rho c)/8)).
This uses a square root instead of the log term of 85. It has the same vanishing sparse guarantee. At H>250 let L=n−p, c=H and h=W ceil(N b/(p+b)) for b=min(p,WH). Ask Y on the next L−h, or s rows. Select j=min(C,J) of all C observed Y errors uniformly to check on every old model, J=h/W. Return the weighted estimate of 85 with values 1 or L/s times old success, expanded by C/j. For both branches h>=W and L/s<=3. The cap holds pathwise. Test against direct callbacks.

## Variance certificate

For fixed m>=1 hits, t regressions, u=t/m, v=t(t−1)/(m(m−1)), the conditional count variance per target after averaging over identities, Y choices and X samples given H,c is
  P (u−v) + Q v,
where
   P=(h/s)Z+E[(C−J)_+(c+(L/s)²a)]/J,
   Q=(h/s)Z (L−Z)/(L−1)+E[(C−J)_+ c a/(C−1)] (h/s)²/J.
Here Z=m−c, a the random number of hits in the s suffix observations, C=c+a. Treat the second terms as zero on C<=J. For m=1 take v=t, so P is not used in that case. These are exact identities from the two-stage variance and the two-point sampling probabilities in 85. Squared error over ordered fixed tables equals conditional variance because each stage's expansion is unbiased given the full measured and hidden prefix. No averaging of bias is needed.

Drop c/(C−1) when a>0 for the last term, since <=1. Let e/(2L) bound E (C−J)_+ and b'/(2L²) bound E[(C−J)_+ a]. Set delta=(c−J)L+s Z. By the second moment bound on E|C−J| and by C<=m,
    e=min(2 L (m−J)_+,delta+ceil_sqrt(delta²+4 Z s h)).
By Cov(A,hinge(A))<=Var(A) (take an independent copy), Var(a)<=Z s h/L², and a<=Z, take
    b'=min(e Z L, e s Z+2 Z s h).
Then the X terms in P are bounded by [c e/(2L)+b'/(2s²)]/J and in Q by h² b'/(2 L² s² J). Round all risk terms after scaling by N/m² **up** to multiples 2^-24. On a branch with h maybe comparable to L, numerator and denominator products still fit in 128 bits for this n. Use nonnegative checked arithmetic. 

The finite sum over H,c is faster collapsed by L. For any L and c write
   Pr(C_prefix=c, choose this L) = HG(n,m,n−L)[c] × Pr(H in band(L) | HG(n−L,c,p)).
This is a disjoint partition of trajectories. Precompute the second factor at every c with support in the first p positions. On the dense branch c=H. Each unnormalized hypergeometric mass vector starts at its mode with mass 2^68. Propagate outwards, using decreasing successive probability ratios computed as rational numbers <=1 and floor the result. Stop each direction at zero. The lower masses are valid; at distance j the rounding deficit is at most j, including the omitted tail. Normalize by (sum + n(n+1)) as an upper bound for the true sum of masses, rounding all probabilities down to multiples 2^-48. The missing probability costs <=9 N times the deficit, because estimates and truths lie in [0,3m]. Maximize the resulting quadratic over integers t=0..m for every m=1..n. m=0 has zero loss. This covers any number of predecessors with sum of prices 2. No assumption of within-row conditional independence.

For a finite unrestricted sequential lower bound, take iid Y with np=M and old error probability q on hits independently; all other X zero. Write K=D/W. By 85, K>=
    M²/(M²+M+1) (1−p)(1−3q) /
        [1+(1−p)(1−2q) W p / (q(1−q))].
Indeed the missing hit bound gives E S>=W np−W D E R²/(n q(1−q)), while D E R²/n >= p(1−p)[(1−2q) E S−k q np]. E R²<=M²+M+1. Compare rational numbers, integer M and q=1/(2M) for M close to the cube root of N.
2026-12-15T10:13:46Z
