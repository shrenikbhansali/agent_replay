# A nonasymptotic version of the local gap and a continuous sensitivity curve

Same signed example as in 39. Here j is a group plus an internal binary tag. A pair is active for j if both endpoints are in group j, and its signed score is +1 for a tag match and −1 for a mismatch. This can describe a screened case archive: ★ is absence of any tag, and at least one tag is required to enter. This screening condition may be expensive and cannot be assumed free in the ordinary two-release translation study.

## Sensitivity to a single structural zero

With the endpoint marginals in 39, now allow the pair (★,★) but bound its fraction by s∈[0,(k−1)d]. The mass H of two ordinary endpoints is at most d+s. The squared adaptive constant becomes d(d+s), while the squared batch constant stays kd². In particular a single released bound can unlock the gap in a model whose alphabet itself is complete. For the batch upper use rates 1/(kd) on ordinary logs, 0 elsewhere, zero first-log estimator. Each h_j≤d and the budget is one. The same j-specific priors prove the matching lower for every s. For the adaptive upper use rates proportional to each h_j on both endpoints in group j. At the oracle design use intensity h_j/[d(d+s)] and fill unused cost. A pilot learns h_j. The direct finite rule below gives an alternative proof. For the lower, put mass h=(d+s)/k uniformly on each diagonal block, mass d−h on that ordinary group paired to ★ in each order, and mass s on (★,★). The sums are one and both endpoint marginals are preserved. The vector tilt u_j=f_j√(d/h) has conditional second-moment sum one on every ordinary log, zero on ★. It is conditionally mean-zero. Use x_j=1/√k for all j to get √[d(d+s)]. All tilted laws keep the cap in expectation. For an exact upper bound s>0 on empirical (★,★), use any s'<s for the lower prior, then approach from below. When s=0 the construction assigns that state zero probability. These arguments allow a vanishing neighborhood of the marginal center as in 39.

## Add one to every active count

Even for a fixed finite n, let g_j be the average of the fractions of first and second endpoints in group j across all cases. Let h_j denote the mass of pairs entirely in that group and H the fraction with two ordinary endpoints. Assume only max_j g_j ≤ g and H ≤ u. These constraints are on the corpus. Queries depend only on first logs, known score structure and pilot answers. The algorithm itself needs neither upper bound.

After first logs let a_j=N_j/n be the observed fraction with group j. Every active item for j has logged group j. A random row logged in j is active with probability v_j=h_j/a_j. Conditional on the first logs take b i.i.d. pilot indices with replacement within each nonempty group. Write X_j for the number active, including multiplicity, so X_j∼Bin(b,v_j) independently. Set p_j proportional to a_j²(X_j+1). On the B'=B−kb>0 remaining attempts, draw group j with probability p_j, then a uniform row in that group with replacement. Deduplicate all labels. Return the mean signed score vectors weighted by a_j/p_j and shrunken by √B'/(1+√B'). Empty groups are ignored. Return zero if no groups are populated. There is no pilot cost when b=0. Conditional on the logs and pilots, the unshrunk estimator has the exact corpus mean. Averaged over pilot counts, the one-draw second moment for coordinate j is bounded by

    a_j²v_j E[1/p_j]
       = a_j²v_j + v_j E[1/(X_j+1)] Σ_{i≠j} a_i² (1+b v_i)
       ≤ Σ_i a_i² v_i + Σ_{i≠j} a_i²/(b+1).

Use v E[1/(Bin(b,v)+1)]=(1−(1−v)^(b+1))/(b+1). This holds also at v=0. Average the first term over logs to get Σ g_i h_i ≤ gu. As E a_i²≤g_i²+g_i/(2n) by independent random sides, the squared error after shrinkage satisfies

    R²_two ≤ [gu + (k−1)(g²+g/(2n))/(b+1)] / (1+√(B−kb))².

The cancellation of the squared target uses the constant conditional mean of the unshrunk post-pilot samples. We discard opportunities when some pilot groups are empty, so this is an at-most-B result.

## One batch lower under the same finite bounds

Set g=u=d(1+ε), ε>0. Use k prior experiments, one per coordinate, with the same first-log laws as in 39. The uniform tags in diagonal block j are adjusted to have random sign mean, plus probability drawn from Beta(a/2,a/2). Select one whole batch of ≤B distinct indices. Let l_j be the count drawn in logged group j. Given the first logs the requested rows in group j are exactly active under prior j. The others reveal no information about this sign mean. Grant the value of j after selection. The variance from the unobserved signs' common parameter alone lower bounds the conditional Bayes error, averaged over requested values, by

    (N_j−l_j)²/n² × a/[(a+1)(a+l_j)].

Averaging over the common log experiment, the randomized selection and the k objectives permits Jensen on the quadratic perspective. E N_j/n=d and Σ l_j≤B. At a=√(B/k), worst risk squared is therefore at least (d−B/(kn))₊²/(1+√(B/k))² before trimming. In these priors H and all g_j are averages of [0,1] variables of mean d. Conditional on the random sign parameter all are independent across cases. A multiplicative Chernoff upper tail gives probability of violating any bound ≤(k+1) exp(−nd ε²/(2+ε)). Clip estimators to [−1,1]. Hence for the fixed class,

    R²_batch ≥ (d−B/(kn))₊²/(1+√(B/k))² − 4(k+1) exp(−nd ε²/(2+ε)).

A simple b=⌊√B⌋ pilot uses k groups. At k=o(√B), B=o(n), n ε²/(k log(nk))→∞, ε→0 this gives a **growing-k finite class** with batch-to-two-wave squared minimax risk ratio at least (1−o(1)) k. A general upper of k+o(k) on these classes follows directly from fixed thresholds and an adaptive lower with a single j prior. This is stronger in a particular sequence of problems than the global β comparison, which takes n,B limits first.

## Check

Run symbolic, binomial and small brute-force checks for the add-one rule. Include finite brackets for k=2,4,8,16 with matched n and B, showing both where they separate and where they do not. Keep one moderate example in the main text, with an explicit class and constants. Use exact rational or interval arithmetic for any finite certificate. Show the sensitivity curve as a function of s in the same illustrative problem. Include the uniform and fixed-equilibrium cases in 39.
2026-12-15T05:16:56+00:00
