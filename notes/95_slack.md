# The number of rounds changes when the budget includes extra profiles

After 85, 87, 90–94. Extension of the main theorem to B=W e extra units, e an integer, e=o(N), where N=n/W→∞ and prices and number of old models may grow. No empirical decisions or inputs used. This is a derivation before checking through computation. The prior 85 upper at e=0, notes 77/81, are retained. Keep all earlier assumptions. Check the new lower, the conditional estimators, small games, and the closest adaptivity-round literature before claiming priority. No GPU jobs to test the mathematics. CPU ≤30min per job and eight simultaneous.

## Statement
Use K=D/W from 85, with the same loss and no free grades. Current model price one, total predecessor price W, budget n+We pathwise. Put A=(1+1/W)e. The following constants are for counts, normalized by N/max(1,m)^2 (or N/R² as in 77).
* Sequential and ≥4 rounds: K~1 whenever e=o(N).
* Two rounds: K~d/4, where d solves d(d+A)=N, throughout e=o(N).
* Three rounds: K~d/4 where (d+A)log d=log N and d>1, when e=o(log N). For e=Ω(log N), K=Θ(1); for e/log N→∞ with e=o(N), K~1.
* The one-round orders are unchanged. Every upper from two rounds on is exactly design-unbiased. Extra budget can be ignored for four.

Consequently the transition to bounded risk for three rounds is at e of order log N. It takes order N extra profiles to bound the loss for two rounds (sufficiency by taking all Y and up to e full old profiles). At e=o(log N/loglog N) the sharp three-round loss is unchanged in ratio, then follows the implicit root. This is stronger than replacing the old logarithms by N for growing prices, and avoids a result restricted to the exact equality n. We should not claim the critical-constant limit at e=c log N.

## Lower

For 93 take M=sqrt(N(e+1)), p=M/n. The one-row bound summed over n and the new budget leaves β W (M−e); multiplying the old lower by 1−e/M proves the claim. Below write S_j for Y unobserved on the zero path at the end of round j. Use the same empty and uniformly placed singleton alternatives with a predecessor drawn with weights w_i/W. Let G be the set of seeds at which all conditions below on the empty estimates hold for that coordinate; it suffices to take G depending on seed only, requiring the weighted square average of the estimates ≤η², so P(G^c)≤K/(N η²). Among S_{b−1}−S_b locations whose Y is first asked at the end, the weighted number with this X not queried anywhere is ≥S_{b−1}−S_b−(S_b+We)/W. The two possible X values on an unpaired location cost at least 1/4 on average. The S_b locations cost at least (1−η)²/2 per location on G by using only the X=0 alternative. By minimizing over S_b or combining these two terms, with U=(S_{b−1}/W−e/W)_+,
   E[U 1_G] ≤ (4+o(1)) K
when K=o(N) and η→0. Use η=N^(−1/8) when K=O(sqrt N). This allows biased methods and old-first queries, including queries on locations that never receive Y. For one round S_0=n gives order N as before. Weighted average empties replace the single estimate in 77.

On the all-Y-error alternative of 87, after the first round the weighted average number of inspections q_i, including any earlier ones, is at most S_1/W+e for *every* seed. For α=N^(1/4), c=2α+1, the posterior bound gives
  E [ N/(S_1/W+e+c)] <= (c/α)^2 (K+1/(4W)).
Use only for two/three rounds. For two, Cauchy on G or Jensen yields
  P(G)^2 N/[E(U 1_G)+A+c] ≤ (4+o(1)) (K+1/(4W)).
It suffices to take K=O(d), and A+c=o(N) forces K→∞. Since d+A≥sqrt N and c=o(sqrt N), this yields 4K≥(1−o(1))d.

For three assume e=o(log N), d→∞ and K=O(d). Set x=S_1/n, U=(S_2/W−e/W)_+. Both d and K are at most O(log N/loglog N). Write l=log N. Restrict to the G seeds with U≤l^4 and x≥l^(−4). The discarded probability is O(l^(−3)) by Markov applied to the two displayed expectations and to empty estimates (e+c=o(N/l^4)). Choose the integer m=ceil((S_2+We)/W)+1 for each such seed. Thus m≤U+A+2≤2l^4. For each possible m separately take exactly m uniform random Y hits, independent fair old errors on them and zero X elsewhere. At least S1−S2−(S2+We) locations have neither first-round Y nor X in either of the first two rounds on the empty path. The probability all m hits lie in this set is at least (1−o(1))x^m, uniformly. Indeed the subtraction plus m is O(W l^4), a relative O(l^8/N), raised to power at most 2l^4. On that event both sets of actions are unchanged and all old bits there are unobserved. Even given the locations the weighted Bayes count risk after the last actions is at least 1/4 since the remaining average number of X calls is at most m−1. For each m, E[1_{seeds with this m} x^m] ≤ (4+o(1))K m²/N. Sum over m. Except on an additional O(l^(−3)) probability set we have x^m ≤ l^18/N. The prior did not adapt to the seed, only this summation does.

Denote the remaining good set by S. Then (U+A+2)log(1/x)≥l−18 log l, on S. The all-Y bound implies E[1/x | S] ≤ (4+o(1))(K+1/(4W)) because x≥l^(−4). By convexity of z↦1/log z on z>1, conditional Jensen gives
  (E[U|S]+A+2) log E[1/x|S] ≥ l−18 log l.
This forces K→∞ since A=o(l). Also E[U|S]≤4K+o(1), using the stated η so that ηK=o(1). Therefore 4K+A≳l/log l, whence
  log(4K) ≥ l/(4K+A) − o(1).
The additive 2 costs O((log l)^2/l)=o(1) and the truncation error is o(1) after division. The map log v − l/(v+A) is increasing with derivative ≥1 in log v, giving 4K≥(1−o(1))d including when d grows very slowly.

## Last-wave construction with extra money
Use a random order. Have observed a prefix of n−L with c0 hits, then screen the next s=L−h, observing a hits there and C=c0+a. The budget after screening is h+W e for the last wave, so verify j=min(C,J) of these C hits with J=e+floor(h/W). The base estimate expands by C/j using weights 1 for the early hits, L/s for late hits as in 81. Identify \hat V, the C/j-expanded count of verified regressions among just the a late hits. For a=0 the corrective terms involving a vanish.
In specified low-count states choose a uniform independent sentinel among the s, and I its hit indicator. Write
   G(u)=min(h,(h+W(e−c0−u−1))_+)
   F(u)=min(h,(e−c0−u−1)_+).
In the *same* last wave buy Y for the next G(a−I) rows and full profiles for the first F(a−I) of these. If G<h then F=0, otherwise W F is covered by leftover old allowance. Add to each base estimate:
  (regressions in the F segment) + .5 (Y hits in the subsequent G−F)
    − F(a−1) \hat V/s − .5 (G(a−1)−F(a−1))a/s.
If C>J all coefficients of the extra observations and centers vanish. Otherwise every first-screen and second-screen hit was verified, and \hat V is exact. Each correction is unbiased conditional on the prefix of n−L, by exchanging a uniformly selected sentinel and the future position with the other s−1 fixed, then averaging over the sentinel to get the stated centering term. For a=0 use zero for both centers. The choice whether to use this correction depends only on the n−L prefix. The last batch contains mixed Y and X calls, but can still execute Y first and every old model once.

## Two rounds
Take d from the stated root, h=ceil(e+W d), L=n, always use the extra correction. Then h=o(n), J=d+A+O(1)=N/d+O(1), d→∞. If m stays bounded then for large n C≤J. All Y unpaired with X are in the final U=min(h,h−e+m+1)≤W d+m+2 positions. Completely unobserved Y are in the last W(m+1). Thus absolute error is bounded by .5(Z_U+Z_{min(n,W(m+1))}) plus ≤2U m/s from the expansion and centers. Z_i counts Y hits in the last i positions, E Z_i²≤m i/n+(mi/n)². Multiplying squared norm by N/m² yields ≤d/(4m)+o(d) by the triangle inequality, as d²/N≤1. For m=0 the loss vanishes.

For m→∞ split out the independent centered verification noise when C>J. Its conditional variance is ≤(n/s)^2 m²/(4J). For the remaining error use the latent accurate prefix successes V and values F=F(a−I), F'=F(a−1), G=G(a−I), G'=G(a−1). Write
   −sum(last h−F) T + (h−F') V/s
       + .5 [sum(F+1 to G) Y − (G'−F') C/s],
with the F+1..G positions indexed from s. This identity holds also when C>J, where F=F'=G=G'=0. All suffix sums are differences of sums over at most U final positions. The discrepancies |F−F'|≤1 and |G−G'|≤W cost O(Wm/n) in absolute terms. Center each permutation sum at its population mean and center the prefix averages at the same means. For each of Y,T the expected squared maximum absolute centered sum over the last i≤U is O(U m/n) by Doob on the centered reverse sum divided by n−i, since U≤h=o(n). Prefix centering times U contributes O(U² m/n²). Thus the scaled second moment is O(U/(Wm)+1/N)=O(d/m+1)=o(d). Cross terms with verification noise vanish by conditional expectation. Total ≤d/4+o(d) uniformly by subsequences. At e=0 one can use the simpler proof of 81.

## Three rounds when e=o(log N)
Let d from the root, d0=ceil d, M=ceil(d^(.3)), ε=d^(−.2), η=1/sqrt(log d). Take x=exp(−η)/d, L=ceil(nx), and first n−L Y. Given c0 observed hits take
   h=min(floor((1−ε)L), e+W(d0+M c0)).
Use the extra correction if c0<d0+ceil(A)+1. Always y-prefix requests, then the s late screens, then one mixed final batch as above.

If the cap is inactive, J≥A+d+M c0−1. An overload implies m>d+A−1 and Z_L=m−c0≥(1−1/M)m. In fact J=e+floor(e/W)+d0+M c0, hence overload implies m>d+A: integer m≥e+floor(e/W)+d0+1>d+A. The bound for sampling without replacement
   Pr(Z_L≥ceil((1−1/M)m)) ≤ binom(m,ceil((1−1/M)m))(L/n)^{ceil((1−1/M)m)}
is at most [exp(−η/2)/d]^m for large d because (log d+log M)/M=o(η). Thus the contribution to scaled error is o(1) even with O(m/ε) absolute errors (N=d^{d+A}). This probability bound is needed only in the noncapped case.

For 1≤m≤(d+A+2)² the cap cannot bind. On a low-count branch, away from overload, apply the bounded-m argument from two rounds to absolute errors, with h≤e+W(d0+M m), U≤W(d0+M m)+m+1, and the last W(m+1) positions for completely missed Y. The centering now costs ≤2U m/s with s≥L/2, a scaled squared contribution o(1) uniformly since all factors except W are polylogarithmic. The worst is d/4+o(d) as M=o(d). On a high-count branch m≥d0+ceil(A)+1. Conditional on the first screen, the unrestricted weighted latent estimate has variance ≤h Z_L/s. With h≤e+W(d0+M m), this contributes O(M) in scaled units using E Z_L=L m/n. Adding the conditional variance from the rare overload is negligible. Split into these two cases by the first screen only.

For m>(d+A+2)² a low-count branch has Z_L≥m/2 with probability ≤(4L/n)^(m/2), negligible even after multiplying by N/ε². The unrestricted weighted estimate on high branches incurs O(M/ε)=o(d) in scaled Y loss from the same calculation with s≥εL. For capped overload, J≥(1−o(1))N x, and the C latent weighted successes in [0,1/ε] have population variance (denominator C) bounded by their mean squared distance from 1/2, hence at most 1/4+a/(C ε²). Multiplying by C²/m² and integrating gives ≤1/4+O(x/ε²)=1/4+o(1) since a≤Z_L. The conditional sample mean variance is bounded by this population variance divided by J. Therefore the scaled loss due to verification is ≤(1+o(1))d/4. In particular the constant does not lose a factor from the cap. This establishes the stated sharp root.

## At and above logarithmic extra allowance
If e≥c log N for a fixed c>0, take L=ceil(x n) with x=exp(−6/c)/4, h=min(2 W c0,floor(L/2)). No sentinel needed. Allow h=0. Off cap, overload implies m>e and Z_L≥m/2, costing O(N)(4 L/n)^(e/2)=o(1). On cap J≥N x/3 and weights are at most two so K=O_c(1). The scaled Y error is O(1) as h≤2W m.

If e/log N→∞ take f,δ→0 with f δ² e/log N→∞ (e.g. both (log N/e)^(1/4)). Pilot floor(fn) with H hits and actual sampling fraction g. Set L=n−floor(fn). If H/g≤e/2, take h=0, else let a=1/(1+min(1,(1+3δ)H/(gN))) and h=n−floor(a n). No sentinel. If m<e/4 the former case yields exact recovery except with superpolynomially small probability by hypergeometric Chernoff. Otherwise H/g=m(1+O(δ)) with relative error at most δ/4 except with such probability. The h=0 case then gives m<e. For the other branch C=am(1+O(δ)) with relative error at most δ conditional on a typical pilot and the weighted number of latent successes divided by m is v+o(1) for v=t/m. The latter follows from additive concentration at scale δm on the second sample, plus H=O(g m). No union over possibly huge W or all n sample sizes. If (1+3δ)H/(gN)<1 then J≥(1+2δ)am thus C≤J. In either branch with h>0 the scaled Y variance is (1−a)/(a y) v(1−x v)+o(1) with x=m/n, y=m/N. The prefactor stays bounded even if y→0. If a=1/2 then y≥1−O(δ), and conditional count variance from X contributes at most (2−2/y)_+ v(1−v)+o(1) as in 85. The total is bounded by 1+o(1), and the estimates are O(m) on all paths. 93 gives the matching lower.

## Checks to run
1. Implement the mixed last wave, compare exhaustive small ordered tables incl every sentinel and subset with independent count moments. Verify special case e=0 where possible and a direct comparison against the exchangeable final control (81). Preserve early signed outputs.
2. Compare d, d+A, x, overload bounds, conservative horizons and small-game lower witnesses. Test whether onset is practically useful before introducing any new method or use in empirical sections. Verify that the critical e is logarithmic with integer costs, including the overhead of paying for Y. No superiority forecast at moderate n.
3. Reread against prior two-stage analysis, published adaptive sampling, negative flip auditing and finite-budget sequential designs. Maintain proofs from 85 separately if anything here fails. The derived result would establish robustness over a nontrivial interval of hard budgets.
2026-12-15T11:09:09+00:00
