# A finite bound for every auditor and a four-round construction

Building on 77, 81 and 85–86. Before finite numerical checks. The observation game is the same. Normalization here is R=max(1,m,#X_i), and all lower examples have R=max(1,m). N=n/W may be noninteger. No hardware costs in these lemmas. Independent of model data and untouched by which 82 calls have been revealed. The finite construction is deliberately different from the one attaining all the sharp limits. This is a test of scale and necessity, not a method search for the applications.

## Two batches

For each seed let x be the fraction of Y left after batch one, z the fraction after batch two on the empty path. Take an isolated uniform Y error and a fair X bit there on one coordinate. As in 77, for an empty-path count estimate a the average error conditional on the seed is at least z(1−a)²/2+(x−2z)_+/4. Project a into [0,1] for the lower bound, or condition on the alternative and clip the reported scalar. Minimize in z at x/2. Give the empty table weight lambda. Minimizing also in a, the resulting lower bound on D2/n is the average over seeds of
   f(x) = lambda(1−lambda)x/(4 lambda+(1−lambda)x).
Empty realization and isolated hit both R=1. This lower bound on E f(x) is also valid with x=S_{b−1}/n for any b (empty path).

The all-Y-error prior from 77 with parameter alpha>0 gains a pointwise lower bound for each seed. Let c=2 alpha+1. Mix coordinates with weights w_i/W, so E q_i<=N x for the count q_i of queried X_i. At posterior mean u_i put h_i=u_i(1−u_i). Conditional on the transcript the posterior variance of the unknown count is
  (n+2 alpha)(n−q_i) h_i/(c+q_i).
For a fixed seed, E h_i >= E theta_i(1−theta_i) = alpha/(2c), by total variance. Thus E h_i/(c+q_i) ≥ (E sqrt(h_i))²/(c+Nx) ≥ (alpha/c)²/(c+Nx), by Cauchy and sqrt(h_i)>=2 h_i. Expanding (n−q_i)/(c+q_i)=(n+c)/(c+q_i)−1 and using h_i<=1/4, we have
   D2/n >= E g(x),    g(x)=(alpha/c)^2/(c+Nx)−1/(4n).
If g(x)<0 the conditional claim is trivial; otherwise discard the two prefactors >=1 only on the positive part.

If 4 N lambda >= c(1−lambda), then g composed with f^(-1) is convex on [0,f(1)] by direct differentiation of the linear fractional expression. Thus for every such pair
  D2/n >= min_{x in [0,1]} max{f(x),g(x)}.
Any point x0 already gives the lower bound min{f(x0),g(x0)} by monotonicity. Taking x0=1/sqrt(N), alpha=N^.25/2, lambda=sqrt(x0)/(2+sqrt(x0)), recovers the sharp lower constant W sqrt(N)/4. For finite numbers set alpha to a rounded version and balance the two bounds numerically. Supply rational witnesses with the inequality verified by integer arithmetic. This proof permits arbitrary randomization, biased estimates, interleaving and old-first calls and it does not require the Good set in the b=2 proof.

## Four batches

A small-constant nonasymptotic upper. Claim D4<=16 W whenever N>=2. Use 86 below N=16. Otherwise set p=floor(n/2) and M=n−p. In the following protocol a hit always means a Y error. Random uniform order. Ask Y on first p cases, producing H hits.
   Jmax=floor(N/6), Jmin=floor(sqrt(N)/2),
   J=min(Jmax,max(Jmin,4(H+1))), L=3WJ.
Here 2<=Jmin<=Jmax, L<=M. Ask Y up to n−L, producing c hits total. Set h=W min(J,c+1), ask the next L−h Y, then verify j=min(C,h/W) of all C seen hits, uniformly. Expand with L/(L−h) for late positions and C/j for verification as in 85. This is exactly unbiased, a hard budget, a single model switch, and L/(L−h)<=3/2.

Fix m>=1 and any t. Let Z=m−c. Conditional variance of the expanded Y component is at most h Z/(L−h), by the exact binary formula (if there is a regression among these Z, the finite-population factor is at most one). Since h Z<=W m Z, E[Z/L | pilot]=(m−H)/M, the contribution to D4/W is <=3/2. For the X component use the variance of a population in [0,3/2], with denominator C rather than C−1, at most 9/16. The scaled contribution from C>j is bounded by 9/16 times the expectation of
  G = N (C/m)² (C−j)/(j(C−1)).
On C<=j take G=0. Separate four disjoint events and estimate their contributions to E G.

1. j=J=Jmax. G<=N/Jmax < 6(1+1/Jmax)<=9. If Jmax>=5 this is <=36/5.
2. j=J<Jmax. Then J>=4(H+1) and m>J, so m>=5, Jmax>=5 and H<=m/4−1. For J>=4, N/J<4(J+1)^2/J<=(25/4)J. Using monotonicity of (C−J)/(C−1),
   G<=25 J(m−J)/(4(m−1))<=125 m/64.
But H is the count of pilot members among m hits sampled without replacement; mp/n>=m/2−.5. By Hoeffding the event probability is at most exp(−2(m/4+.5)²/m)<=exp(−m/8−.5). Hence its contribution to E G is <=125*8/(64 e^1.5)<3.49.
3. j=c+1<J, J<=4(H+1). For m>=2, C²/(C−1)<=m²/(m−1), since C>=2. And C−j<=(Z−1)_+<=Z(m−1)/m. Thus G<=N Z/[m(H+1)]. Conditional on H, E Z=3 W J(m−H)/M, which gives contribution <=12 n E(m−H)/(M m)=12.
4. j=c+1<J, J>4(H+1). Necessarily J=Jmin. Use (Z−1)_+<=Z(Z−1)/2 in the previous calculation. Given H, E Z(Z−1)<=(m−H)(m−H−1)(3 W Jmin/M)² on this value of J. Also
   E[(m−H)(m−H−1)/(H+1)] <= m M(M−1)/(n(p+1)).
To see it, condition on two ordered hits beyond the pilot. The remaining count H' has population n−2, m−2 marked hits and draw size p. Using the marked-items-as-draws parametrization and a binomial coefficient shift, E[1/(H'+1)] <=(n−1)/((m−1)(p+1)). Multiplying by the pair probability and m(m−1) gives the claim. Since p+1>=n/2, obtain E G on this event <= (9 Jmin²/N) m/(m−1) <= (9/4) m/(m−1).

For m=1 there is no verification loss. For m<=4 or Jmax<5, event 2 is impossible and sum <=9+12+4.5. Otherwise the sum is <=7.2+3.49+12+2.8125. In both cases 3/2+(9/16) times the sum <16. Constants are generous. The point of the construction is to give a finite separation with no unknown order terms.

## Checks and forecasts

Implement and verify the new upper on the small budget grid (86), independent ordered cases and count integration. Provide at least one unambiguous finite separation, N=25,000 and n=50,000, D2/W>25 by rational arithmetic vs D4/W<=16 for every table. Contrast with the asymptotically optimal rule on grid 84, record the largest values and do not promote observed grid maxima to minimax. Also check the rational lower bound against the independent Bellman problems. CPU ≤8 slots, ≤30 minutes each. No new GPU work.
2026-12-15T10:11:03Z
