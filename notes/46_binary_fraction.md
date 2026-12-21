# Binary outcomes can gain from a pilot at every positive review fraction

A caution against extending the rank-one theorem in 30 beyond the regime in which it was proved. Same paired binary grades, coded X,Y∈{−1,1}. There are two known types, equally frequent. Let 0<b<1. On the first type use two scores (X+Y)/2 and b(X−Y)/2. On the second type use b(X+Y)/2 and (X−Y)/2. Think of two groups with different stakes on average performance and performance change. The scores are additive and have zero sparse-review constant. At every fixed fraction 0<α<1 the two-wave leading RMSE coefficient is strictly smaller than the best single-batch coefficient, in the global minimax problem as well as at uniform endpoint marginals.

## Proof

For symmetric joint laws give agreement probability r and split equally across the two sign choices within agreement or disagreement. The endpoint marginals are uniform, regardless of r. By convexity of V, at any one type average query rates over sign flips of both endpoints and over interchange of the sides. This group preserves each joint law and each score up to sign. It acts transitively on the four logs, so constant within-type rates suffice both for the oracle and for the robust design at these margins. Conversely for any constant query rate q, V at an arbitrary law never exceeds V at the symmetrized law (average with its simultaneous sign reversal) by concavity in the law. Thus the hard symmetric examples give the global values too, also for the oracle allowed to pick rates based on the law.

The two unscaled scores are centered, orthogonal eigenvectors of T in 45 with eigenvalues q+(1−q)r and q+(1−q)(1−r), respectively. Their second moments are r and 1−r. Therefore their V values are φ(r,q), φ(1−r,q), where

    φ(r,q)=r(1−r)(1−q)/(q+(1−q)r).

Use continuous limits at each interior r for q→0. When r=q=0 the score is zero on support and V=0, while the worst over r can be approached by r→0 through the interior. For q∈(0,1), φ has the unique maximizing r=s_q=√q/(1+√q), with maximum ψ(q)=(1−√q)/(1+√q). Indeed φ(r,q)=r/[q+(1−q)r]−r, concave in r and convex in q. The opposite coordinate maximizes at 1−s_q.

For a single batch, fixing each coordinate in turn and maximizing over both type laws replaces each φ by ψ. Averaging the two type rates is optimal by convexity and symmetry of the resulting maximum. Therefore

    Q_α²=(1+b²) ψ(α)/2.

With two waves the unknown r_1,r_2 are common to both objectives in the design game. At q_1=q_2=α the worst coordinate is strictly below Q_α² unless r_1=r_2=s_α or r_1=r_2=1−s_α. In either exceptional case only one coordinate reaches Q_α², while the other has strict slack. The derivative of the saturated risk at fixed rate sum 2α is nonzero because ∂φ/∂q=−r(1−r)/(q+(1−q)r)² and b≠1. Moving a small amount of rate toward its higher-stakes group decreases this value and preserves slack on the other coordinate. Thus for *every* common-law pair a strictly better design exists. Because one can use positive interior rates, the oracle value as an infimum of continuous functions is upper semicontinuous on the compact square. Its maximum is strictly below Q_α². This proves the strict inequality.

The gap also holds for scores with genuinely nonzero binary interaction: at fixed α the minimax root coefficients are Lipschitz in scores, by using a small fraction of the reviews reserved for estimating the perturbation, or by a fixed finite-cover estimator at slack rates. For rigor one needs continuity, not Lipschitz. At α fixed, upper semicontinuity of the global C_α in scores follows from the finite cover of law-dependent interior designs and continuity of the interior perspective objective in scores. Lower semicontinuity of Q_α follows by fixing uniform m and using the supremum definition of V and compactness of the feasible rate set. Thus a small common XY perturbation of both scores suffices. Do not assert Lipschitz without additional proof.

## Numerical plan

For chosen λ∈[0,1], Sion gives the dual

    H(λ)= min_{q_1+q_2=2α} (L(λ,q_1)+L(1−λ,q_2))/2,
    L(λ,q) = max_r λ φ(r,q)+(1−λ)b² φ(1−r,q).
    C_α²=max_λ H(λ).

Optimize over interior rates with vanishing slack toward feasible endpoints and use the limits for envelopes. To upper bound the maximum by finitely many λ=(i+1)/(L+1), 0≤i<L, note that for every point in [i/L,(i+1)/L] each of its two weights is at most 1+1/L times the corresponding grid weight. At any near-optimal q, bound L by its tangent upper bound at a rational near-optimal r; conversely at any fixed λ and r-pair lower bound the q minimum by a tangent. Produce a rigorous finite interval for one example along with plots across α and b. Verify V with the general cone program at several mixtures. This is a contrast to sparse-review equality and makes no universal magnitude claim. Both regimes must be named.
2026-12-15T05:32:55+00:00
