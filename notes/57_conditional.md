# An efficiency frontier for a fixed randomized log

## Why this matters

The gain of the estimators in 43, 51 and 55 over a conditional estimator is earned by *averaging over the original randomized routing*. If an evaluator demands an unbiased answer for each realized assignment, there is an efficiency price even with a single metric on a square. A sample from an archived log and a fresh randomized evaluation have different sources of uncertainty. This development follows 54 and the first physical requests in 55, before any new full validation tables or frontier simulations. Check survey literature on double sampling for stratification, two-phase calibration, conditional design unbiasedness and conditional bias (various definitions), incomplete observations, estimator sensitivity and prediction-powered inference. Some previous treatments condition on inclusion of a single unit or on auxiliary balance, or hold the whole observed auxiliary frame fixed by design. These definitions have to be distinguished.

## A unified game

Let ξ=E[estimate | s,L] integrate all review decisions and internal randomization after the complete first log, including pilot selections. We measure

    B E[(estimate−τ)²] + λ n E[(ξ−τ)²]

for one coordinate in each original game (max coordinate outside), α=lim B/n ∈[0,1), B→∞. Force ξ=τ at λ=∞. All cases have a sharp game as in 39 with ∑ w m'z≤1, 0<z, α z<1, E[g | s]=f, objective squared

    J_{α,λ}(ν,z,g) = (α+λ) E (g−f)² + E[(1/z−α) Var(g | L)].

Take g=f and omit the first term at infinity. The α positive ordinary case is α times the former J with q=αz. Sion is available: the objective is concave in ν for fixed design and jointly convex in z,g for fixed ν, by the equivalent E[Var(g|L)/z]+αE[(E[g|L])²]−αE f²+λE(g−f)². The finite positive penalties are more than regimes of conditional unbiasedness. They describe the price of tolerating conditional mean error at the log-noise scale 1/√n. A rule can have negligible conditional mean error at the review scale yet pay nothing of the exact conditional price. Limiting risk is rooted as usual. For α=λ=0 use the sparse theorem with equality of games below. For every α+λ>0 the lower bound below works.

## Achievability

Use 45’s stratified estimator, with q_n=(B/n)z. Positive slack in cost and rates and finite covers as before. A fixed design yields ξ=n⁻¹Σg, so nE(ξ−τ)² exactly E(g−f)². Conditional variance scaled by B has the stratum formula in this game, up to o(1) even for α=0. For a stratum size M, write a=MzB/n and draw ⌈a⌉. The error from replacing the reciprocal sample fraction by the unrounded one costs at most (B/n²)M²/a² times a bound on the score variance, or O(1/B) uniformly. The variance denominator correction costs O(1/n). On overflow sample B rows globally and still estimate the same mean g, with O(1/B) variance. The probability tends to zero using bounded z and slack. For a batch design selected from a finite menu on O(√n) reserved random logs, ignore those rows and reweight the complements within type. The shift in target has mean square o(1/n). By Jensen across the reserve randomization the n-scaled squared conditional mean bound remains the average menu value plus o(1), even with selection. Alternatively for exact conditional unbiasedness take g=f and select rates on *all* realized logs. Under every feasible selection and overflow rule ξ=τ. In two rounds choose a uniform pilot, fit to its states and use the whole corpus in the main survey (deduplicating, leaving slack for the pilot). At fixed corpus the pilot indices and states are independent of L. Jensen suffices for the λ term and exactness is preserved when g=f.

## Lower bound through projection of the complete data error

This proof does not assume any regularity, linearity or conditional independence of the estimator's review samples. Work along a subsequence with bounded scaled loss. Use the smoothed varying prior of 45 on θ and i.i.d. states within types, for each compatible law ν; P is this joint law. Let * denote conditioning on the empirical population belonging to the local class of 39, a set depending on s only. The omitted mass ε_n is exponentially small in √n, uniformly. This avoids clipping, which could invalidate conditional unbiasedness or increase the penalty. Given (s,L), ξ is unchanged by this conditioning. The expectation over * of both scaled losses is dominated by the maximum fixed-population loss. When α+λ>0 this implies n E_* (ξ−τ)²=O(1). Use an untruncated expectation for the expected rates zℓ=lim E[number of distinct reviews in stratum ℓ]/(B w mℓ), defined only when w mℓ>0. Then αzℓ≤1. Rates shared across all laws in a fiber in the batch experiment because the untruncated log mixture is common. For sequential policies use the same rates across coordinates at fixed ν.

For a test function h(t,s,L), let S_h sum across cases of h minus its expectation given type and θ (centering may also be conditional on L for test functions centered given L). On the finite state space, pass to a subsequence on which

    E_* [(ξ−τ) S_h] → E[d h]

for all h. Cauchy and the independent variances give a bounded linear functional on the limit L²(P) of one observation, with d mean-zero within type and E d²≤liminf nE_* (ξ−τ)². This applies also to bounded tests varying with θ that converge in L², by the same variance estimate after centering. For any type and any test u(s) of mean zero under ν_t, choose a direction ν_t u in the simplectic prior coordinates. Its full-data score is a sum of ν_t(s)u(s)/p_t(s|θ), with conditional mean zero, converging to u on support and bounded. Integrating the derivative of the joint density over θ, against (ξ−τ) and the local event fixed by s, gives minus its inner product with the prior score. The latter is O(n^{1/3} n^{-1/2})=o(1). Therefore E[d|s,t]=0 and g=f+d is balanced on support. No differentiability of the estimator with respect to any parameter is needed.

Next let η=n⁻¹ΣE[f_i|L_i,θ] under P, δ=τ−η. For tests a(s,L) centered given L and b(L) centered given type under the limit law, take sums U,V centered under P at the current θ given (type,L) and type, respectively. Let W=E_*[U|θ,transcript], where transcript includes all random seeds. Under P the analogous W₀ is precisely the sum of a-centered terms on reviewed rows, by conditional independence. The martingale difference property gives

    E W₀²/B → E[z a²],  E V²/n → E b²,  E[W₀ V]=0,

when a is set to zero on zero-mass logs. For α=0 an arbitrary number of reviews could concentrate on such logs, hence we explicitly impose this last restriction. All three conclusions persist under * for W: |W−W₀| ≤ const·n P(local event fails | θ,transcript), so E_*|W−W₀|²=O(n²ε_n). Bounded sums also transfer second moments. The data-processing identity, conditional independence of the estimator's remaining randomness given (s,L), and the representation of d imply

    E_*[(estimate−η) W] = E_*[(ξ−τ+δ) U] → E[g a],
    E_*[(estimate−η) V] → E[d b].

Use the square inequality with W+√(B/n)V:

    liminf B E_* (estimate−η)²
      ≥ 2E[g a]+2√α E[d b]−E[z a²]−E[b²].

Maximizing gives E[Var(g | L)/z]+α E[(E[d|L])²]. A zero rate forces zero conditional variance. To recover loss at the empirical target subtract B E_* δ²→α E Var(f|L) and twice B E_*[(ξ−τ)δ]→2α E[d(f−E[f|L])]. The result is α E d² + E[(1/z−α)Var(g|L)]. Add λ E d². Exact or o(n⁻¹) squared conditional bias forces d=0. Components of g can always be set to f off support since the only restrictions are by state. Distinct law/coordinate witnesses may choose distinct subsequences for d, holding z fixed. For interior rates use convex minimax to get the common g for the robust game. For closed rates mix with the constant z=1/2 and g=f with weight δ to get interior feasibility, with increase bounded by δ times a uniform constant by joint convexity. This also handles zero-mass symbols, since the extended g on those symbols remains bounded at each fixed law and they cost zero. Thus all the stated games follow.

## Connection at zero and examples

At α=λ=0 and fixed ν,z positive, the sparse V minimized in h equals the conditional-variance infimum in g. Take hℓ=E[g|ℓ] and apply Cauchy with weights z to each state, bounding V by E[Var(g|L)/z]. Conversely g=hℓ+zℓ(f−A'h)/(A'z) is balanced, and centering reduces the reciprocal quadratic term. Convex minimax transfers the same equivalence to the robust design. This connects to 39 without a regularity assumption as λ↓0.

At λ=∞, a single binary regression score and x,y,t as in 55 give sharp sparse coefficient at the compatible law (within the game)

    G_cond(ν)= [√(t(x−t)) + √(t(y−t))]/2.

By Cauchy, allocate proportional to the two roots. All other strata have zero conditional variance. For fixed margins maximize at the clamp of xy/(x+y) to [max(0,x+y−1),min(x,y)] by differentiation. At equal old and new error ε∈(0,1/2], x=1−ε,y=ε, the maximum is √(ε(1−ε))/2 at independence. The unrestricted local coefficient is ε/2. Thus requiring exact conditional unbiasedness costs a factor (1−ε)/ε in reviews even at zero net change. A vanishing n-scaled squared conditional bias gives the same price. At a fixed design the frontier with a finite penalty can trade these two effects smoothly. Evaluate this on the staged cases, and give a restricted estimator upper comparison, as well as interpreting the distinction between the archived log and the complete randomized evaluation. Check formulas independently.
2026-12-15T07:02:30+00:00

### Equivalent computational form

For 0<α+λ<∞ let q*=(α+λ)z/(1+λz), applied componentwise. Then J_{α,λ}=(α+λ)J(g,q*) from 45 at an effective review probability q*. This follows from (α+λ)(1/q*−1)=1/z−α. The budget becomes Σm q*/(α+λ−λq*)≤1. This is a convex constraint since q↦q/(a−bq) is convex increasing on the positive-denominator domain. Thus the same cone as 45 works. λ=0 gives the previous positive game. At fixed B and n, averaging R independent copies of an estimator *on the very same initial log*, with independent review randomization but the same fixed grades, gives RB times the resulting MSE equal to B times the original MSE plus (R−1)B times the squared conditional bias averaged over logs. This gives one interpretation for λ=(R−1)B/n. It is a mathematical identity for repeated independent copies. It is not a result about a coordinated RB-query procedure allowed to share selected indices.
2026-12-15T07:19:46+00:00
