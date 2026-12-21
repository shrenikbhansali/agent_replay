# What if we can skip some cases? A different price of the second round

Written before the new sentiment runs. Motivation: the previous experiments start from a randomized log. For a new benchmark the authors may instead be able to rerun whichever predictions they like. Their primary objective can be directional or joint. Counting total model calls and allowing a procedure to leave *both* grades blank on some examples changes the optimal design. This is an alternative central paper thesis to the large-k game. Keep all results private. The earlier asymptotics and support separation address a different experiment. Screening, verification sampling, finite-population double sampling and two-level control variates are old. Check nearby work before claiming any of these rates. No exclusivity claim on the design ideas themselves.

## Setup and candidate result

Binary endpoints fixed. Any single call to model X or Y on a chosen case reveals that grade. At most n+B such calls on every path, where 0≤B≤n. Repeats can be deduplicated. Unqueried cases are still part of the target. No grades are initially known. A single batch commits all calls before any grade, two batches can use the first results, and sequential querying can use every response. Risk V is worst expected squared error as in 62. Each error count lies in [R−R^(3/4),R+R^(3/4)], R=nε→∞, ε→0, no extra relation. This interval can be widened even to [0,M] for M∼R (use priors just below M). Let m be the number of Y errors, T the regressions, U the improvements. Scale so targets are T/n,U/n. For arbitrary B/R→k∈[0,∞), including B=0:

* For scalar regression, the one-batch value tends to (3√3/8)ε/n in the sense n V_one/ε→3√3/8, while n V_two/ε² and n V_seq/ε² both tend to (1−k)_+. This is a 1/ε-order ratio in MSE at B=0, equivalently 1/√ε in root MSE. Do not label it a call multiplier in this near-census problem. Exact recovery if B≥floor(R+R^(3/4)).
* For T,U together the value for all policies including one batch obeys n V/ε→1. For churn alone or T,U,churn,net jointly it tends to 2. More generally for B/n→α∈[0,1] these joint limits become (1−α)/(1+α) and twice that. Half-pair simple random sampling (or (1+α)/2 in general) is optimal. The surprising part is the disappearance of the value of feedback under the harder objective, despite using exactly the same input data.
* If one grade per case is mandatory instead, see 62. Even adaptive first assignment for regression pays n V/ε→(1/k−1)_+/4 for 0<k<∞. Relative to the free design, insisting on one grade each costs order 1/ε in squared error for 0<k<1. With an already-existing fair log the cost can be larger. At k=0, B→∞, the mandatory one-coverage rate is ε²/(4B). No claims about logs interchangeable with ex ante budget.
* A four-batch design below attains the scalar sequential limit without knowing R or the margin band. Its first three batches all use the new checkpoint Y and the last calls the old X only on Y errors. A two-batch procedure attains the same rate if given the upper error cap. Several waves do not mean several switches between models. Practical tuning within each batch and elapsed wall time are empirical questions.

## One batch

Take z=(√3−1)/2, C=1−z. Uniformly sample ⌊Cn⌋ cases for Y and a uniform subset of ⌊zn⌋ of them for both. Let f be the 01 bit and y the Y error bit. Use
      mean_pair(f−.75y) + .75 mean_large(y).
It is exactly design-unbiased and the variance is
   (1/⌊Cn⌋−1/n) S²_f + (1/⌊zn⌋−1/⌊Cn⌋) S²_(f−.75y).
By the law of total variance and unbiasedness of the sample variance within the large sample. Here S² is variance with denominator n−1. The scaled n/ε variance tends to
   (1/C−1) u + (1/z−1/C) (u−1.5u+.75²) = 3√3/8
for T/R→u, m/R→1. It is independent of the unknown overlap. This is a specific two-phase difference estimator. At finite n it is useful to include the fixed oracle control-variate coefficient too.

For a lower bound choose u=.75, and use the empirical van Trees score in 60 with rare vector
   v=(1+√3/2,0,−√3/2) on 01,10,11,
zero to first order at 00. All 3 rare probabilities are positive. A case with no call has energy o(ε). The leading energies divided by ε of Y alone, X alone, both are
   (u+√3/4)^2, (√3/8)^2, u(1+√3/2)^2+(1−u)3/4
respectively. The first is A=u(1+√3/2), the second smaller and the third exactly 2A. Each policy with data-independent assignment has total leading energy ≤nε(A+o(1)), by the cost. Therefore n V/ε≥2A−u−A+o(1)=3√3/8+o(1), even for nonlinear biased estimates. The omitted relative mass argument from 60 suffices at this scale.

## Flexible sampling and joint targets

For the joint objectives a uniform sample of floor((n+B)/2) full pairs gives the claimed limits by the sample-mean variance formula. For the lower use the prior in 62 supported on 00,01,10 only (u=1). For arbitrary sequential querying put p_X=E[# X calls]/n and likewise p_Y under the *same* prior. For score vector v=(a,b) on 01,10 the expected leading energy divided by nε is at most p_Y a²+p_X b²+o(1). Indeed, on a fresh case a Y call has leading energy a² and an X call b². For a Y call on X0 its additional conditional variance divided by ε is a²+o(1), while on X1 it vanishes. Similarly for X. This holds even interleaved, since unobserved grades are independent conditionally on the transcript and parameter. Optimize the lower bound in v for each score. For T,U the limiting maximum is ≥max(1/p_Y,1/p_X)−1. For churn it is ≥1/p_Y+1/p_X−2. Take subsequences for p, or infinity for a zero. Since p_X+p_Y≤1+α, this proves the two joint lower bounds. All omitted cases are included in the empirical target.

## Flexible sampling and a directional target

Let H=(floor(R+R^(3/4))−B)_+. Choose a uniformly random n−H cases, query Y and return to X on every observed Y error. Count every regression among the selected cases and divide by n−H. This estimates T/n unbiasedly and respects the hard cap. Its variance is H S²_f/[n(n−H)], bounded above by (1−k)_+ ε²/n+o(ε²/n). At k=0 this removes an entire factor of ε from single-batch risk. For any fixed upper bound M=o(n) the same finite estimator works with H=(M−B)_+.

Lower for k<1. Use independent cases with probabilities ε(u,u,1−u) on 01,10,11, where 0<u<1 is fixed, rest 00. Denote the event of membership in the target band by A. Before conditioning on A, at any reached transcript (including random seeds) unobserved states have independent conditional distributions. Let H be the number of untouched cases and let M=H+# X0-only cases, N=# Y1-only cases. If v is the full iid conditional variance of *count* T, then for large n
   v≥ (1−o(1)) uε (M+N)
since the conditional chances of 01 on these three sets are uε, uε/(1−ε) and u, respectively. Last rate has positive variance for fixed u<1.

Let P_X,P_Y be counts of cases receiving their first call on the respective sides and Z_X,Z_Y the numbers of initial errors on those sides. These are actual counts, not expectations. There were at least P_X+Z_Y−N calls to X. Therefore
   M≥P_X+Z_Y−N−B−Z_X.
Indeed at least P_X+Z_Y−N−B cases are missing Y, and X1-only accounts for at most Z_X of those. Adaptively collected first errors obey Z_a=ε P_a+O_P(√R), by second moments of centered predictable increments, also if some cases never receive a call. Substituting P_Y=n−P_X−H, H≤M gives
   (1+ε)M+N ≥ R−B+(1−2ε)P_X−O_P(√R).
With probability tending to one, v≥(1−o(1)) uε (R−B).

Truncating the prior requires care because ε may be much smaller than exp(−√R). Let A' be the same target interval narrowed by 2 counts at both ends. With probability tending to one the transcript has P((A')^c | transcript)≤R^(−5), by concentration and Markov, and Z_Y≤2R. Work on such a transcript. The conditional count variance v≤C R. Write T−E[T|transcript]=Σ_i D_i, D_i independent centered Bernoulli residuals with variances v_i and E|D_i|=2v_i. Given the values at any one or two coordinates in their conditional supports the probability of A^c is at most R^(−5). To see it, first resample those coordinates independently from their conditional laws. Modifying up to two cases cannot move either margin from A' outside A. Thus
   E[(Σ D_i)^2 1_{A^c}|transcript] ≤ R^(−5) (v+4v²) = o(v),
including v=0 by convention. Cauchy also bounds the change of squared centering on conditioning on A. Consequently P(A|transcript) Var(T|A,transcript)≥(1−o(1))v on good transcripts. Average over these with the high probability count bound above. Risk under the prior conditioned on A is at least (1−o(1))u ε(R−B)/n², which lower-bounds the minimax value. Send u↑1 after the limit. This proof needs only R→∞. For a one-sided cap M∼R use a prior centered at M−M^(3/4) with a narrower band of half-width M^(3/4)/2 in place of A.

## Without a bound on either error count

For n≥16 draw a random ordering. First query Y on n0=floor(n/4). Let c0 be its error count. Choose
   L=min(n−n0,ceil(8√[n(c0+1)])).
Next query Y on the rest of the prefix of length n−L, possibly empty as a new request. Let c be the total prefix error count. Set
   b=max(1,ceil(c^.6),ceil(c (c/n)^.25),
         ceil(c L/(n−L)+3√[(c+1)L n]/(n−L)+5)).
Choose h=min(L−1,(c+b−B)_+), s=L−h. Query Y on the next s cases and omit h final cases. Finally, among observed Y errors, query X on a uniform subset of min(m_obs,h+B). Give each reviewed regression weight 1 in the prefix and L/s in the suffix. Multiply their sum by m_obs/min(m_obs,h+B) (zero if no errors) and divide by n.

The budget holds deterministically. Integrating out reviews gives the exact prefix count plus L/s times the sampled suffix count. Conditional on the prefix the latter is unbiased for the remaining count. The random choice of L on the first n0 does not break conditional uniformity. This is an exact unbiased estimator for every fixed table even on overload. The finite constants above are planning choices, not coverage statements. The final square-root expression is a heuristic reserve, not a confidence bound.

Proof of the rate. The suffix is no longer than Lmax=ceil(8√[n(m+1)])=O(√(nR))=o(n). Except with probability smaller than n^(−A) for each fixed A, L≫m: for R≤n^.4 this is deterministic from L≥√n for large n, otherwise c0≥m/8 except with probability exp(−Ω(R)) by hypergeometric concentration. Always b=o(R) uniformly as m/R→1 because Lmax=o(n), c≤m. Thus h≤(m+o(R)−B)_+ and h/L=o(1) outside that exceptional event. For the number Z of errors in the last Lmax positions, the hypergeometric union bound P(Z≥j)≤(e m Lmax/(nj))^j follows by counting j-subsets of m errors. With probability 1−n^(−A) for every fixed A one has c≥m/2 and Z≤b: if c<m/2 then Z>m/2. If c≥m/2, then b is bounded below by a constant times max(m^.6,m ε^.25). For j that lower bound the probability is at most (C ε^.25)^j, superpolynomially small since R^.6 log(1/ε)≫log n. Thus the final stage can almost always check every observed error. On exceptional events the squared count estimate is bounded by a polynomial in n, negligible even on the εR scale. Conditional mean count variance from omitting h is
   h (L/s) S²_suffix ≤ h (L/s) L/(L−1) T_suffix/L.
The expected suffix fraction equals T/n exactly, by conditioning on the first n0 and uniformity of the remainder, then averaging on the initial uniform sample. This proves the same upper bound as before without knowledge of the scale. With (m/R,T/R)→(1,u) the leading count variance divided by εR is u(1−k)_+. To obtain this equality in addition to the upper bound, the chance of Z>o(R) with the threshold just chosen is superpolynomially small, and the suffix fraction squared has expectation o(ε) by a second moment bound for a uniform subset of the remaining n−n0 cases with L≥√n. The empirical target is fixed. There is no claim of minimax adaptation over all possible pairs of systematic benchmark and evaluator costs.
2026-12-15T07:43:34+00:00
