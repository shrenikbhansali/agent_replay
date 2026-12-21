# Exact universal constant, plus a binary-score family

This improves and shortens 30. Replace the large k-only construction there as the primary sharpness argument.

## Exact supremum for each k

Let E₁,…,E_k be independent unit exponentials. Put

    β_k = (1/√π) E √[(1/k) Σ_j 1/E_j] .

Under the fixed-type asymptotics of 30, the supremum of the ratio of batch to fully adaptive minimax RMSE among all nondegenerate finite problems with k scores is **exactly β_k**. This is a supremum, not necessarily a maximum. The result already holds for uniformly randomized observation of one endpoint on complete 2k×2k pair graphs. All scores may be in [0,1]. The proof does not require 31's local characterization.

Upper. The Fréchet trick of 30 proves D √π ≤ C E√(Σ λ_j/E_j) for λ attaining D. The expectation on the right is symmetric concave in λ. Averaging over permutations proves its maximum is at the uniform λ. The expectation is finite by comparison with Σ_j 1/√E_j. Thus Q/C ≤ D/C ≤ β_k.

Lower. Choose the signed-shift family of 30 in which types have amplitudes distributed as independent 1/√E_j. Then C=√π for *every* λ by the max-stable identity, and D=√π β_k by symmetry and concavity. To stay with finite types, truncate each amplitude above L, and round down to multiples of 1/L. For these two functionals the change in sup is at most the expected Euclidean distance between the original and truncated/rounded vector. This tends to zero since Σ_j 1/√E_j is integrable at fixed k. Ignore zero-probability types. The limiting frequencies can be arbitrary real numbers realized by deterministic integer counts. Scale all scores by 1/(2L) and add 1/2 to fit [0,1], preserving the ratio. These are finite-type examples one for each L. Take n,B→∞ first, then L→∞. No claim of the sharp ratio in a finite sample. The simple two-type example from 30 is within a few percent of the true sharp k=2 upper.

Asymptotics. From 30 the numerator expectation is ≤ √(log k+exp(−1))+2. Truncate each X=1/E at k. Its first moment is log k+O(1) by integrating 1−exp(−1/x), and its second moment ≤1+2k. The sample mean of k independent copies has variance O(1). Thus E√(sample mean) ≥ √(first moment)−O(1/√log k), showing β_k ∼ √(log k/π). Also β₁=1. At k=2 change variables to S=E₁+E₂ and X=E₁/S, independent Gamma(2,1) and Uniform. Then E [1/√S]=Γ(3/2) and E [1/√(X(1−X))]=π, so β₂=π/(2√2). For plots a stable one-dimensional quadrature follows from the fractional moment Laplace identity

    β_k = (1/(2π)) ∫₀^∞ [1−(2√(t/k) K₁(2√(t/k)))^k] t^(−3/2) dt,

where K₁ is the modified Bessel function. Equivalently set x=2√(t/k) and integrate (2/(π√k)) [1−(xK₁(x))^k]/x². Check the factor numerically at k=1 and 2. Use exact integral representations, high precision or small-x asymptotics near zero. β² is the worst leading label multiplier for squared error.

## Binary-valued objectives, asymptotically sharp

To avoid relying on real-valued scores, let types be nonempty subsets S of {1,…,k}. Give size s probability p_s=c s^(−3/2), c a normalizer, with conditional uniform subset. Amplitudes a_tj=1{j∈S}. The signed-shift identity can be implemented for binary scores via a sparse graph. Each endpoint is (x,b) with x∈{0,1}^k and b a bit. A legal edge goes to (x⊕e_l,b′) for any l and b′. At active j∈S give score x_j if j≠l, otherwise the bit 1{b=b′}. Inactive j scores zero. Subtract the additive midpoint of the two j-th bits for active j. The residual vector is precisely ±e_l/2 if l is active, zero otherwise. For fixed l and sign, choosing a uniform first vertex and the implied second vertex makes the logged symbol uniform and independent of sign and l. Therefore the same radius equality holds. For the batch lower bound consider the prior using l=j and the two signs. The additive averages have O(1/√n) fluctuation and expectation independent of sign. For active coordinate j its additive term is exactly 1/2 under this prior. Thus the batch lower matches D as before. The alphabet grows exponentially with k. This result concerns possibility, not a natural design.

Ignoring a common factor 1/2, D = c H_k/√k, by symmetry and concavity. For C sort x_j=√λ_j in decreasing order. The expectation of max_{j∈S} x_j is b·x with

    b_j = (c/k) Σ_{s=1}^{k−j+1} s^(−1/2) binom(k−j,s−1)/binom(k−1,s−1).

The b_j decrease, so C=‖b‖₂. b₁≤2c/√k. For j≥2 bound the binomial ratio by ((k−j)/(k−1))^(s−1). For any integer s≥1, s^(−1/2)≤Γ(s−1/2)/Γ(s) by Jensen on Gamma(s,1). Sum the generating function to get

    b_j ≤ (c/k) √[π(k−1)/(j−1)].

Consequently D/C≥H_k/√(4+π H_{k−1}), asymptotic to the sharp β_k. A polynomial number of types suffices with approximation. Sampling independently T≈k² log³(k) subsets gives a uniform o(1/√k) approximation for C with positive probability by a Euclidean 1/(√k log k)-net on the positive unit sphere, Hoeffding and the 1-Lipschitz maximum map. D has the needed lower bound from just the uniform mixture by the same concentration. The alphabet is still large.

## Why this could be a paper

The exact β_k law, the rank-one exception, and equality for a tiny pilot against all adaptive procedures delimit where a new review round can ever have first-order minimax value. For the familiar case of two binary actions, a tiny one-label log may fail to price the individual metrics, yet adaptivity is useless to first order even for a huge fixed menu. The opposite behavior exists for larger decision alphabets. The result concerns the worst coordinate's expected squared error. It excludes neither gains for observed populations nor savings for early stopping, high-probability simultaneous inference or winner selection.
2026-12-15T04:46:59+00:00
