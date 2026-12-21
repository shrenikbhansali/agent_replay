# One batch versus two for a reused benchmark

**Main new direction, extending 29.** A single scalar objective cannot gain a leading-order minimax factor from seeing earlier second labels. For a menu of k objectives, one small pilot suffices for the adaptive optimum, yet insisting on a single batch can cost a factor asymptotic to log(k)/π in squared minimax error in the worst finite-alphabet problem. Binary pairs cannot have this gap, regardless of the number of questions. The order of the limits is essential. Verify prior art, in particular Heinrich and randomized information-based complexity, before claiming priority.

## Notation and loss

Keep the known first channel and unrestricted fixed finite corpus. Let the maximum loss be max_j sup_ω E |T_j−τ_j|², so the adversary may pick both the coordinate and corpus before randomization. This is **not** E max_j or simultaneous confidence. A single paid state reveals all scores. The one-batch class selects an entire possibly randomized set of ≤B after seeing all first labels but before any reveal. Estimation can use all the resulting information. The fully adaptive class can request labels one by one as above. A two-batch class can use all labels in a pilot before picking the remainder.

Fix k and a finite set of types t. Each is a finite A_t shared by n_t cases and a k-vector f_t(s). Predictions, policies and graph supports are part of the type, arbitrary and fixed before logs. Type probabilities w_t=n_t/n tend to positive limits. Repeated types do not require any stochastic homogeneity of true states across units. B→∞, B=o(n). Define δ_tj for each scalar coordinate as in 20, and δ_t(λ) by applying the vector radius of 29 to f scaled coordinatewise by √λ, with λ a probability vector. Set

    C = max_λ Σ_t w_t δ_t(λ)
    D = max_λ Σ_t w_t √(Σ_j λ_j δ_tj²).

Use limiting weights for limiting constants. If at least one radius is positive then C>0. The claim is

    √B R_adaptive → C,   √B R_two → C,   limsup √B R_batch ≤ D.

R denotes the square root of the maximum expected squared error. In particular no restriction on the competing estimators' bias. A vanishing fraction of pilot labels suffices. For a scalar or one-dimensional null spaces, D=C so a one-batch procedure is already asymptotically minimax. The pilot procedure requires repeated known types for its uniform consistency argument. Procedure, guarantee and plots must distinguish the asymptotic constants from finite errors.

## Proof

*Adaptive lower.* The maximum loss dominates the λ-weighted sum at the same corpus. Apply 29 to the weighted vector for any λ. Use B→∞ at fixed k, then maximize. No need for continuity in λ in this step other than attainment. The projection radius is continuous, for example by distance duality with compact dual ball.

*One batch upper.* Fit each scalar Chebyshev projection on each type. Choose type masses p_t, then sample an index uniformly within the chosen type independently B times with replacement. Deduplicate. Use all h scores and add the mean of residuals multiplied by w_t/p_t. First-label variance is O(1/n) for finite fixed types. Worst-case residual second moment is at most max_j Σ w_t² δ_tj² / p_t. Minimizing over p yields D² by the allocation identity below. Attributes known from logs could improve this guarantee.

*Allocation identity.* For any finite nonnegative matrix v_tj,

    min_p max_j Σ_t w_t² v_tj / p_t
       = [max_λ Σ_t w_t √(Σ_j λ_j v_tj)]².

Omit zero rows. ≥ follows by mixing coordinates and Cauchy. At a maximizing λ every remaining type has positive weighted moment, because a missing term could gain Θ(√ε) at O(ε) loss. The derivative at λ toward each simplex vertex is nonpositive. This implies p_t proportional to w_t times that square root bounds each coordinate by the displayed value. At all zero choose arbitrary p. Compactness and continuity of the square-root objective imply continuity of the optimal value; no optimizer continuity required.

*Two batches upper.* For each type let ν_t be the empirical law of its fixed states. If known, fit the scalar L²(ν_t) projection of each score onto the row space of A_t. Write v_tj for the residual second moment. Using the allocation identity, the optimal common second-moment upper bound is at most C² since for every λ

    Σ_j λ_j v_tj = min_h E_{ν_t} Σ_j λ_j (f_tj−A_tᵀh_j)² ≤ δ_t(λ)².

Knowing ν would also reveal the target, so this is a design inequality only. Implement it with b=⌊√B⌋ pilot reveals per type, sampled uniformly with replacement independently of first logs. T b=o(B) for the fixed T types. Let ν̂_t be the pilot estimate, and smooth as ν̃_t=(1−η)ν̂_t+η Uniform over its finite states. Use η=b^(-1/4) for b>1. With probability 1−O(exp(−c√b)) simultaneously ν̃_t(s)≥(1−η)ν_t(s) for every state, by Hoeffding and finite alphabets. Thus the actual second moments for any fits are bounded by their design values divided by 1−η. Fit using ν̃_t, and compute p using their moments. The fitted values and some bounded representatives h may be taken uniformly bounded even for ill-conditioned frequency vectors: choose an unweighted full column basis X of the state-by-log prediction space, solve weighted least squares, and express its coefficients as a convex combination of the finitely many nonsingular square-subsystem interpolants by Cauchy–Binet (prove using Cramer's rule). Embed these coefficients back into h on a fixed column basis. Alternatively a 1/√η norm bound suffices for the second moments on the rare event, but can endanger H when B/n approaches zero slowly. Use the finite-basis bound. Regularize allocation by mixing η of uniform type mass into p, costing another factor 1/(1−η). This bounds every bad-event second moment by O(1/η). Use the B−Tb remaining independent draws from these p_t and uniformly within each type. Include the pilot indices in the possible draws, and reuse any already purchased answers. First logs are independent of pilot given the fixed corpus. Conditional on pilot, the per-coordinate estimate combining all h(L) and the fresh importance-weighted residual mean remains unbiased for the exact corpus. The squared error is at most O(1/n) + (C_n²/(1−η)² + o(1))/(B−Tb), uniformly in the corpus. This proves the upper bound. Use w_t=n_t/n inside the algorithm and C_n. An alternative proof uses the fact that ν̃ gives every state at least η/|Ω|, so second moments on a failed pilot are automatically ≤ O(1/η) times the reference values without pointwise bounds on the fitted predictors. Keep the basis argument for H.

*Rank bound.* For each type let K={y:A_ty=0,‖y‖₁≤1} and L the image of ker A_t under y↦(√λ_j f_tjᵀ y)_j. Vector duality gives δ_t(λ)≥sup_{y∈K} ‖(√λ_j f_tjᵀy)_j‖. Since the image lies in L, √λ_j δ_tj ≤ δ_t(λ)‖Proj_L e_j‖. Sum squares to get D≤√(max_t dim ker A_t) C. Always C≤D, by fitting the scalar projections for any λ. Thus if each type has at most one independent hidden contrast, C=D regardless of k. For binary two-endpoint logs this includes the full square. The rank here is that of the signal-null space.

## Universal upper bound on the gap

For all types δ_t(λ) ≥ max_j √λ_j δ_tj. At λ attaining D let E_j be independent unit exponential variables, and set x_j=√(λ_j/E_j). Homogeneity gives

    C ‖x‖₂ ≥ Σ_t w_t max_j x_j δ_tj .

For every type the maximum on the right has the distribution √(Σ λ_j δ_tj²) / √Exp(1). Its expectation is √π times that norm. For the left side split at E=1/k. Jensen gives an expected norm of at most √(log k + exp(−1)) for the part with E≥1/k, by integrating exp(−t)/t. The remainder is bounded by its expected 1-norm, at most 2 Σ√λ_j /√k ≤2. Thus

    D/C ≤ [√(log k+exp(−1))+2]/√π.

The additive 2 can be sharpened (threshold log correction) but is immaterial for the limiting ratio. This argument is a Fréchet or max-stable randomization and should be credited as such.

## Sharp family within ordinary pair logs

Take k outputs. An old and new label u,v in the alphabet of 2k values form a complete graph. Encode j by the integer part of ((v−u) mod 2k)/2 and sign ± by its parity. At type t let f_t(u,v)=±a_tj e_j, with nonnegative amplitudes at most one. These can be shifted/scaled to [0,1] with the same ratio. For each j, a uniform u and the corresponding signed shift v make the observed endpoint (including its side) exactly uniform under either sign, even on conditioning on j. Therefore

    δ_tj=a_tj,     δ_t(λ)=max_j √λ_j a_tj,

by zero predictor and the two opposite signed shifts. This is a genuine random endpoint channel, not just a hidden index.

For this family the batch upper is sharp. Choose a coordinate j. Generate every state by a uniform u, the shift encoding j, and independent signs with a common sign mean per type. Give each type an independent symmetric beta prior on plus probability of total concentration a. The first logs are independent of all signs and of j. Thus for any one-batch rule its per-type sample sizes b_t have the same law at every j. Grant the value of j to the estimator after selection. Repeats carry no extra information. Posterior expected variance of a sign mean from b_t signs is a/[(a+1)(a+b_t)]. The contribution of unseen signs in the finite-corpus mean has an additional squared factor (1−b_t/n_t)², plus nonnegative residual variance. Posterior independence across types and Jensen in b_t therefore lower bound the Bayes risk for that coordinate by

    min_t (1−B/n_t)² ⋅ a/(a+1) ⋅ Σ_t w_t² a_tj² /(a+E b_t)

once B<min n_t. Maximize in j and use the allocation identity with these common expected counts. This gives (1−o(1)) D_n²/B for a→∞ and T a=o(B). The prior used for a coordinate is only a lower-bound device; the worst-case corpus remains fixed. The more informative game giving j **before** selection is not used.

A simple two-type example [1,b] and [b,1] in equal proportions gives D=√((1+b²)/2) and C=max((1+b)/2,1/√2). At b=√2−1 there is strict separation. A cyclic shift of amplitudes (1,1/√2,…,1/√k) with k equally common types gives unbounded separation by the union bound C≤2/√k and D=√(H_k/k).

To attain the sharp constant use k^k equally likely types t∈{1,…,k}^k. Write m=⌊k/log k⌋, let a_tj=1/√t_j for t_j≤m and zero otherwise. At uniform λ, D≥k^(-1/2) E√Z for Z the sum of k independent copies of an amplitude squared; E Z=H_m∼log k and Var Z≤π²/6. Therefore D≥(1−o(1))√(log k/k). For any λ and x>0, the per-coordinate exceedance probabilities p_j=P(√λ_j a_tj>x) satisfy p_j ≤ min(m/k, λ_j/(kx²)). Independence across coordinates and log(1−p)≥−p/(1−m/k) imply

    P(max_j √λ_j a_tj>x) ≤ 1−exp{−1/[k(1−m/k)x²]}.

Integrating gives C≤√π / √[k(1−m/k)]. Combining both bounds, the supremum, over fixed finite type and alphabet problems, of the limiting ratio R_batch/R_adaptive is asymptotic to √(log k/π) as k→∞. Equivalently its square is asymptotic to log k/π. The finite-instance asymptotics in n,B are taken *first* for every k. This is a worst-case possibility theorem. It is not a statement of savings for a growing real benchmark. The enormous number of types is a limitation. Consider a derandomization with a polynomial-size type sample or the cyclic construction for empirical work.

## Verification to do

Independently check norm identities by enumeration of pair supports and conic feasibility, rank-one collapse on binary readers and a strict counterexample on finite menus. Specify a real repeated-type demonstration whose pilot can fit using a small number of shared labels. Test the two-batch design, including finite failures. Read relevant actual papers on vector-valued integration and sequential survey sampling. These formulas are research conjectures and derivations until proof checks and literature review are complete.
2026-12-15T04:39:23+00:00

Solver check 7759190 found a large primal-dual discrepancy for a sparse 2×2 matrix. Debug 7759193 also found the same optimizer issue on a sparse 6×7. Preserve original in src/prior/menu_unpolished.py. Changes introduce explicit KKT directional checks and exact coordinate exchange by bisection, then test the actual dual value against worst-coordinate primal risk. No paper result used the unpolished solver.
