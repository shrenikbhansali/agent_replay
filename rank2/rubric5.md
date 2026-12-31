# At five draws the Strict rubric wins

[Table 8 in Abdaljalil et al.](https://arxiv.org/pdf/2612.10757v1#page=24) reports three exact finite-pool curves under **Predicted**. Their protocol gives a deterministic comparison at the omitted K = 5 using only printed summaries. The [five scoring levels](https://arxiv.org/pdf/2612.10757v1#page=21) and [uniform tie choice](https://arxiv.org/pdf/2612.10757v1#page=22) matter. At K = 3, [two joint finite examples](practice2.md) give opposite winners under these same structural constraints.

Run `python3 -B rank2/rubric5.py` from the repository root. The checker uses rational arithmetic and [the transcribed display](practice2.json). Run `python3 -B -m unittest rank2.test_rubric5 -v` for tests including exhaustive small fractional profiles.

| Lower bound for Strict minus | Extra [Table 7](https://arxiv.org/pdf/2612.10757v1#page=23) information used | Cell radius | Quality points |
|---|---|---:|---:|
| Lenient | None | 0.01 | 1.765490 |
| Moderate | Moderate median | 0.01 | 0.025864 |
| Moderate | Moderate pooled frequency | 0.01 | 0.015721 |
| Moderate | Moderate threshold counts and median | 0.01 | 0.033496 |
| Moderate | None | 0.005 | 0.005373 |
| Moderate | None | 0.01 | −0.010847 |

Each row is a separate valid certificate. The last row is inconclusive. It gives no evidence of a reverse ordering. The 0.01 radius allows one unit of the final digit. The 0.005 row assumes nearest rounding. The authors do not state a rounding guarantee. All bounds condition on fixed grades in [0,100] and equal prompt weights. They say nothing about the size of a population effect. No Strict top-frequency statistic is needed.

## Why the additional information matters

In a prompt, sort slots by score, high first. Give each slot the mean quality of its score block. Uniform tie priority produces this rank profile in expectation. Each profile has at most five constant runs. Averaging profiles across prompts can destroy this property, so bound each prompt before averaging. For T = 256, let

$$
w_k(i) = \binom{T-i}{k-1}/\binom{T}{k}, \qquad 1\le i\le T.
$$

For competitor R and Strict S, bound $F_5^R-F_5^S$ from above. The checker gives coefficient vectors $a^R,a^S$ in millionths for the eight displayed budgets followed by K = 1. Opposite last coefficients cancel because both rubrics share the **same unknown singleton mean**. Define

$$
r^j = s_j w_5 - \sum_k a^j_k w_k,\qquad (s_R,s_S)=(1,-1).
$$

Let $H_j(u)$ maximize $r^j\cdot x$ over quality profiles in $[0,100]^T$ with at most five runs and at least $u$ equal initial entries. Then, for displayed centers $y$ with radius $e$ and lower bounds $u_{jp}$ on top tie widths in prompt $p$,

$$
F_5^R-F_5^S \le
\sum_j\left[\sum_{k>1}(a_k^j y_k^j + e|a_k^j|) +
\frac1{20}\sum_{p=1}^{20} H_j(u_{jp})\right].
$$

The sum over $k>1$ uses displayed budgets only. Each normalized profile is the average of its binary threshold words over thresholds in [0,1]. Thresholding can only remove changes, so binary maximization suffices after multiplying by 100. For suffix beginning at rank $i$, first bit $b$, and at most $d$ later changes, compute
$$
D_d(i,b)=b\,r_i+\max\{D_d(i+1,b),D_{d-1}(i+1,1-b)\}.
$$
Omit the second option at $d=0$ and initialize the empty suffix at zero. Then $H(u)=100\max_b [b\sum_{i<u}r_i+D_4(u,b)]$. A single backward pass provides all widths. The coefficients came from column generation on these binary words and were rounded to six decimals before exact checking. Their optimality is unnecessary.

## Translating the frequency summaries

- The Moderate median is 0.490. Even allowing ±0.001, at least ten prompts have top width at least $\lceil0.489\times256\rceil=126$. The median-only proof deliberately uses 125 and bounds the remaining ten by one.
- With threshold counts we can assign the lower bounds 4 once, 16 nine times and 126 ten times, in sorted order. No matching between rubrics is needed.
- Alternatively, pooled Moderate frequency 0.497 within ±0.001 implies mean top width at least $0.496T$. With $\lambda=0.0008$ the mean support is at most $\max_u[H(u)+\lambda u]-0.496T\lambda$. This proof needs no quantiles.

The result tolerates arbitrary ordering of grade means between score levels. Applying it to noisy replays, deterministic priority within ties, or a judge that recomputes scores on each subset would require a new argument.
