# Buying human grades for all judge comparisons and all budgets

## Main conclusions

Consider already scored lists of width $T$ and $J$ frozen judges. Grades in $[0,1]$ are fixed and arbitrary. Count distinct graded segment–system slots. The target is every pairwise difference of expected selected grade at every $K=2,\ldots,T$, using uniform subsets without replacement and uniform priority inside exact score ties.

* A simple design reads **exactly** $b$ distinct slots. It clips inclusion probabilities proportional to the largest absolute contrast at each slot, then rounds them jointly to a fixed-size sample. One set of grades gives unbiased estimates at every budget. We give a directly computable simultaneous interval and a sharper-order theoretical guarantee.
* The sum $E$ of these maximum coefficients measures how much the rankings overlap. We give its **exact worst value** over all score arrays. It grows as $(J/\mathrm e)\log(T/J)$ if $T/J\to\infty$, and saturates at $T$ when $J\ge T$. The constant $\mathrm e$ is Euler's number.
* Put $A=J\log(1+T/J)$. For $2\le J\le T$ and sufficiently many equally weighted segments, the worst-case number of labels for **simultaneous** error $\delta$ with failure probability $\alpha$ is of order
$$
 \boxed{\frac{A}{\delta^2}\log\frac{A}{\alpha}.}
$$
For fixed $J$ and fixed confidence this grows as $\log T\log\log T$. Adaptive querying cannot remove the second logarithm. The lower bound requires all contrasts. Identifying a winner alone can be cheaper.
* For the distinct objective of **maximum coordinate MSE**, a convex program tailored to the observed rankings and budget sandwiches the finite minimax risk within a universal constant, including arbitrary adaptive and biased procedures. A simpler convex program has a sharp factor-two guarantee relative to its lower bound for unbiased estimation. Both account for the census limit.

The [priority review](label_prior.md) is essential. Rank-linear importance weighting, cancellation, upper completion intervals, envelope sampling, common variance proposals and fixed-size PPS sampling have close precedents. [Schnabel et al.](https://arxiv.org/pdf/1604.07209#page=5) give the direct ranking analogue. [Fitas, Theorem 2 and Supplement S3](https://arxiv.org/html/2608.21496v2) studies a single search family under iid candidate acquisition, with the maximum outside the expectation of squared error. [Kuboyama](https://arxiv.org/html/2609.18622) studies fixing the winner under all label completions. [Hait](https://arxiv.org/html/2609.37873v2) develops shared-proposal inference for multiple targets. The strongest distinctions here are the finite overlap extremum and the matching **joint** accuracy cost under a fixed cap on distinct labels. Priority of the general linear-query MSE bounds needs a separate search in survey sampling and information-based complexity. No claim of priority is needed for the sampling primitives.

## Notation and exact support

Write $i$ for a slot, $v_i$ for the weight of its segment, with weights summing to one across segments. For judge $j$ the position $R_{ji}$ is uniform on its contiguous tie block in descending score order. Write
$$
 w_{kr}=\binom{T-r}{k-1}/\binom{T}{k},\qquad
 a_{jlk,i}=v_i E[w_{k,R_{ji}}-w_{k,R_{li}}].
$$
For one row $a$ of this matrix the target is $f_a=\sum_i a_i x_i$, where $x_i=y_i-1/2\in[-1/2,1/2]$. Centering is free because $\sum_i a_i=0$. The analysis concerns design-based uncertainty over our random acquisition, conditional on this entire array and the fixed grade vector. It does not provide inference for a fresh set of prompts or for a new human grader. Affine normalization requires an externally known grade range. A scale with no such bound needs separate treatment.

The slots with nonzero coefficients in at least one row are exactly those needed for all numerical contrasts under arbitrary label completions. For a single budget $T$ this reduces to variation across judges in winner probability. For all widths from $k_0$ through $T$ it suffices to check $k_0,k_0+1$ when $2\le k_0<T$. The argument in [the priority note](label_prior.md) follows also from the stable inequality below. For strict orders one budget $k_0$ suffices. If one physical grade is reused across multiple ranking positions, first add its coefficients. The rank-specific two-anchor and variation proofs require one tie interval per independently graded slot per judge. They can fail for arbitrary pooled positions.

## Why an entire width range behaves like a few scales

For one slot and pair define $d_h=\Pr(R_j\le h)-\Pr(R_l\le h)$. This sequence changes sign at most once after ignoring zeros. Ordered endpoints give stochastic dominance. Nested intervals give one monotone transition between the signs on the two outer tails. By summation by parts, dropping $v_i$ temporarily,
$$
 f(k):=\frac{T(T-1)a_k}{k(k-1)}
 =\sum_{h=1}^{T-1} d_h Q_k(h),\qquad
 Q_k(h)=\frac{\binom{T-h-1}{k-2}}{\binom{T-2}{k-2}}.
$$
The ratios $Q_{k+1}(h)/Q_k(h)=1-(h-1)/(T-k)$ on the positive support decrease in $h$. Consequently the transform of a sequence with at most one sign change also has at most one sign change in $k$. Indeed, orient the input positive first. Once the sum is positive or zero, multiplying by a nonnegative decreasing sequence preserves nonnegativity, by comparison with its value at the sign change. Moreover
$$
 f(k+1)-f(k)=-\frac{1}{T-k}\sum_h(h-1)d_h Q_k(h).
$$
The same argument proves that **$f$ has at most one turning point**, including weak monotonicity and zero tails. This controls within-scale fluctuations even when the comparison changes sign.

**Two-anchor inequality.** For $2\le r<s\le k\le T$,
$$
 |f(k)|\le\frac{k-r}{s-r}\big(|f(r)|+|f(s)|\big).
$$
To prove it, on $Q_r>0$ set $u=Q_s/Q_r$, $z=Q_k/Q_r$. Then $0\le z\le u\le1$. The successive differences $u_h-u_{h+1}$ and $z_h-z_{h+1}$ equal respectively $u_h(s-r)/(T-h-r+1)$ and $z_h(k-r)/(T-h-r+1)$ whenever both consecutive denominators $Q_r$ are positive. The ratio of these decrements is at most $C=(k-r)/(s-r)$ in the sense $0\le z_h-z_{h+1}\le C(u_h-u_{h+1})$. Orient $d$ positive first and choose an index $h_*$ at its change of sign, allowing an endpoint when there is only one sign. Then
$$
 0\le f(k)-z_* f(r)\le C(f(s)-u_* f(r)).
$$
This proves the inequality. Zero coefficients at the two anchors force all subsequent ones to vanish. On dyadic scales two earlier anchors even control all magnitudes up to a constant. With strict rankings, $d$ has one weak sign, so $|f(k)|\le |f(r)|$.

## Exact cross-judge envelope

Define $e_i=\max_a |a_i|$ and $E=\sum_i e_i$. For an iid draw distribution $q$, $\min_q\max_{i,a}|a_i|/q_i=E$ by summing the required inequalities, with $q_i=e_i/E$. This familiar range optimum is useful because $E$ is observable before labeling. Here is a sharp finite calculation of its worst value.

For ranks $r\le t$, define
$$
 g(r,t)=\max_{2\le k\le T}(w_{kr}-w_{kt}).
$$

**Theorem.** For every collection of segments of common width $T$ and $J\ge2$ judges,
$$
 \boxed{\quad E\le E_{J,T}:=\sum_{i=1}^T
 g\left(\lceil i/J\rceil,\ T+1-\lceil(T+1-i)/J\rceil\right).\quad}
$$
Equality is attainable with strict rankings on every segment. In particular $E_{J,T}=T$ for $J\ge T$, $E_{J,T}=\Theta(J\log(1+T/J))$, and $E_{J,T}\sim (J/\mathrm e)\log(T/J)$ as $T/J\to\infty$.

**Proof.** The sum of maxima is convex in the probability arrays. Uniform tie averaging mixes strict rankings, so maximizing over strict orders suffices. For one segment each slot contributes $g(r_i,t_i)$ at its minimum and maximum ranks. The key uncrossing inequality for $r_1\le r_2\le t_1\le t_2$ is
$$
 g(r_1,t_1)+g(r_2,t_2)\ge g(r_1,t_2)+g(r_2,t_1).
$$
Write $w_{kr}-w_{kt}=\sum_{h=r}^{t-1}u_k(h)$ for $u_k(h)=\binom{T-h-1}{k-2}/\binom{T}{k}$. Higher $k$ has decreasing likelihood ratio in $h$ against lower $k$ by the preceding ratio identity. Let $k_o,k_m$ maximize the outer and middle intervals on the right. An empty middle interval gives the inequality by splitting the outer interval. Otherwise the middle maximum is positive. If $k_o\ge k_m$, the middle sum for $k_m$ is at least that for $k_o$, so at some middle point $u_{k_m}\ge u_{k_o}$ with $u_{k_m}>0$. Hence $u_{k_m}\ge u_{k_o}$ everywhere to the right. Assign $k_o$ to the left interval and $k_m$ to the right one. Only the right tail changes, favorably. If $k_o<k_m$, the same middle comparison favors $k_m$ everywhere on the left tail, so assign $k_m$ left and $k_o$ right. This proves uncrossing.

Sort minima increasingly and swap inverted maxima until both are sorted. Each such swap is admissible and weakly improves the sum. At most $J$ slots can have any particular rank as their minimum, and similarly as their maximum. Thus the sorted minima are at least $\lceil i/J\rceil$, and maxima at most $T+1-\lceil(T+1-i)/J\rceil$. Monotonicity of $g$ gives the bound.

To attain it, take $J$ copies of every rank. Assign the first $T$ and last $T$ copies in sorted order to the $T$ slots as the two extremes. Distribute the middle copies arbitrarily with $J-2$ more assignments per slot. All these copies lie between the prescribed extremes. The resulting bipartite multigraph of slots and ranks is $J$-regular, so it decomposes into $J$ perfect matchings by Hall's theorem and induction. These are the strict judge rankings.

For the asymptotics, $w_{kr}\le1/r$ and the maximum over $k\ge2$ occurs at $k=\min(T,\max(2,\lfloor(T+1)/r\rfloor))$ by the consecutive ratio. For $r\to\infty$, $r/T\to0$, the product
$$
 w_{kr}=\frac{k}{T}\prod_{h=1}^{r-1}\left(1-\frac{k-1}{T-h}\right)
$$
at that maximizer gives $r w_{kr}\to\exp(-1)$. In the extremal pairing the larger rank is at least $T/2$, contributing at most $2/T$ per slot to the difference from the single-rank maximum. Sum the harmonic asymptote over $J$ copies of each rank up to $T/J$. Restricting to $R\le r\le (T/J)/R$ for fixed large $R$ loses only $O(J\log R)$ by the harmonic upper bound, and the product estimate is uniform there as $R\to\infty$. For bounded $T/J$, the $\min(J,T)$ slots with minimum rank one already contribute one each using $K=T$. This proves the claims.

## One fixed-size design, with practical intervals

Drop zero-exposure slots. If $b$ reaches their remaining count, read the census. Otherwise choose $p_i=\min(1,c e_i)$ with $\sum_i p_i=b$ and $b$ a positive integer. In particular $1/c\le E/b$. Use pairwise pivotal rounding. While two probabilities remain fractional, move the pair along the line of constant sum to either endpoint in the unit square, with the unique mixing probabilities preserving both means. Each step fixes at least one coordinate. The final indicators $I_i$ have the requested marginals and exactly $b$ ones. Any pairing order chosen without grades works. Report
$$
 \widehat f_a=\sum_i I_i a_i x_i/p_i.
$$

**Finite simultaneous interval.** For $m$ contrast rows and $L=\log(2m/\alpha)$, all errors simultaneously lie within
$$
 r_a=\sqrt{L\sum_i a_i^2(1-p_i)/p_i}
       +\frac L3\max_{0<p_i<1}|a_i|/p_i
$$
with probability at least $1-\alpha$. Take the maximum of an empty set as zero. This guarantee is valid for every fixed choice of inclusion probabilities positive on support. Intersect each resulting interval with the exact completion interval
$$
 \sum_{i:I_i=1}a_i x_i\ \pm\ \tfrac12\sum_{i:I_i=0}|a_i|.
$$
The latter holds surely for arbitrary acquisition. If all pairwise upper endpoints are $U_{lj,k}$, choosing the judge minimizing $\max(0,\max_{l\ne j}U_{lj,k})$ gives the corresponding regret certificate on the simultaneous event. A budget or judge chosen after inspecting these intervals is covered. Repeated stopping at different sample sizes needs extra protection.

**Signed concentration proof.** For deterministic $z_i$, set $V=\sum p_i(1-p_i)z_i^2$ and $H=\max_{0<p_i<1}|z_i|$. Then
$$
 \Pr\left\{\left|\sum_i (I_i-p_i)z_i\right|>
 2\sqrt{V u}+2Hu/3\right\}\le 2\exp(-u).
$$
For coefficients of one weak sign, pivotal rounding bounds the moment generating function by that for independent Bernoulli indicators. Indeed $\prod_i[1+p_i(\exp(t z_i)-1)]$ is concave along each pivotal step, since the varying factors have slopes of opposite signs along that line. For signed coefficients separate positives and negatives and use Cauchy–Schwarz with doubled $t$. The centered log moment bound is $t^2 V/(1-2|t|H/3)$ for $2|t|H<3$, by the usual Bernstein exponential series bound on each centered Bernoulli term. Chernoff optimization gives the claim. Apply it to $z_i=a_ix_i/p_i$, use $|x_i|\le1/2$, and take a union bound. A negative covariance claim alone would not justify a signed tail inequality.

## Joint error over the entire contrast family

**Theorem.** Take $2\le J\le T$, $0<\alpha\le.05$ and $0<\delta\le1/32$. Write $A=J\log(1+T/J)$. For $N$ equally weighted segments of common width $T$ with $N\ge C_0\delta^{-2}\log(A/\alpha)$ for a sufficiently large universal constant, the minimum number of distinct labels sufficient in the worst case over scores and fixed grades for
$$
 \Pr\{\max_{j,l,k}|\widehat f_{jlk}-f_{jlk}|\le \delta\}\ge1-\alpha
$$
is $\Theta(A\log(A/\alpha)/\delta^2)$. The lower proof permits randomized adaptive queries and arbitrary estimators. For even widths it allows exactly half the slots to have binary grade one on every segment. A small panel may instead admit a cheaper census. The upper bound below works for arbitrary segment weights, has no lower bound on $N$, and depends on actual $E$.

### Upper proof with no extra $\log T$ union penalty

Use the fixed-size design above. For each judge pair, partition $k=2,\ldots,T$ into dyadic groups $s\le k<2s$, $s=2,4,\ldots$. The number $G$ of groups is at most $\binom J2\lfloor\log_2 T\rfloor$. Put $q=\log(8G/\alpha)$. Then for an absolute constant $C$,
$$
 \max_{j,l,k}|\widehat f_{jlk}-f_{jlk}|
 \le C\big(\sqrt{E q/b}+E q/b\big)
$$
with probability at least $1-\alpha$. Since $E\le E_{J,T}=O(A)$ and $A$ dominates both $\log T$ and $J$ up to constants, $\log(G/\alpha)=O(\log(A/\alpha))$. This gives the claimed order. For fixed $J$ the logarithm in $q$ grows as $\log\log T$. For small actual widths the explicit finite interval above has usable constants.

Here is a direct path argument. Drop all certainty slots from random errors. For one group write
$$
 z_i(k)=\frac{x_i a_{k,i}}{p_i}\frac{s(s-1)}{k(k-1)},\qquad
 X(k)=\sum_i(I_i-p_i)z_i(k).
$$
Suppress the judge indices. The omitted scaling is less than four. Let $h_i=\max_{k\text{ in group}} |a_{k,i}|/(2p_i)$, $H=\max_i h_i\le1/(2c)$. Start the sequence at a zero vector. Its coordinate variation $V_i$ is at most $5h_i$ by the one-turn property. Its total weighted variation $M=\sum p_i(1-p_i)V_i$ is at most 10. Indeed $w_{kr}/k$ decreases with $k$, so the sum across slots of the within-group maximum of the absolute contrast is at most four, even with ties. Use twice the two judges' selection probabilities at $s$ as a dominating vector. Trivial zero paths can be discarded.

Interpolate the path linearly and parametrize by weighted variation. Divide into $m=\lceil M/(qH)\rceil$ pieces of variation at most $qH$, padding the end with constant pieces up to a power of two $n<2m$ unless $n=m$. Over $l$ consecutive pieces the coordinate change is bounded by $2H$ and its variance sum is at most $2H\cdot lqH$. Use the signed inequality on the $2^d$ aligned blocks of length $n2^{-d}$ at each depth $d$, with exponent $q+2d$. The total failure probability is at most $2\exp(-q)/(1-2\exp(-2))$. Each prefix of whole pieces is a disjoint union of at most one block per depth. Hence all endpoints are bounded by an absolute multiple of
$$
 H\sum_{0\le d\le\log_2 n}
 \left[\sqrt{n2^{-d}q(q+2d)}+q+2d\right]
 =O(Hq\sqrt n).
$$
The first scaled series is summable geometrically and $(1+\log n)^2=O(\sqrt n)$.

Within one piece let $v_i$ be its coordinate variation. The absolute change anywhere is at most $\sum_i |I_i-p_i|v_i$, whose expectation is at most $2qH$. Its random centered part is the signed statistic with coefficients $(1-2p_i)v_i$, bounded by $5H$, with variance sum at most $5qH^2$. Take exponent $q+\log m$ and union over pieces for an additional failure probability at most $2\exp(-q)$. The additional maximum is $O(H(q+\log m))=O(Hq\sqrt n)$. Since $n\le 2(1+M/(qH))$, the combined bound is $O(\sqrt{qHM}+qH)$. Restore the scaling and union over $G$ groups.

### Adaptive lower proof

First take even $T\ge4$. Reserve disjoint top blocks of length $B=\lfloor T/[2(m+1)]\rfloor$ for a baseline and $m=\min(J-1,\lfloor T/4\rfloor)$ active judges. These blocks use at most half the slots. Each judge ranks its own block first, with all remaining slots in any fixed strict order. Other judges may duplicate the baseline. Pair every slot in the first half with a distinct slot in the other half. Members of a pair have complementary binary grades. Different pairs on different segments use independent bits conditional on hidden signs. Seeing either member reveals exactly one bit. The ranks and pair identities are public.

Subdivide each active top block at ranks $b_0=0$, $b_l=32^{l-1}\le B$ for $1\le l\le L=1+\lfloor\log_{32}B\rfloor$. For each of $R=mL=\Theta(A)$ resulting blocks across judges, draw an independent fair sign $\theta_g$. Every first-half slot in this block on every segment has grade distributed as Bernoulli$(1/2+a\theta_g)$, $a=8\delta\le1/4$. All other first-half slots use fair bits. These are priors on fixed unknown labels. There is no label resampling on a repeated read.

Use $k_1=T$, $k_l=\lceil3T/b_l\rceil$ for $l>1$. At budget $k_l$ the active judge selects inside its designated block with probability at least
$$
 1- k_l b_{l-1}/T-\exp(-k_l b_l/T)
 \ge 1-3.5/32-\exp(-3)>5/6
$$
for $l>1$, by bounding hits on higher ranks and misses of all first $b_l$ slots. At $l=1$ the hit is certain. The conditional expected active utility differs from $1/2$ by more than $2a/3$ in the direction $\theta_g$. The baseline is affected by at most $a\exp(-3)$ since its own first $B$ slots are fair and it selects outside them at most that often. Thus each of these $R$ expected contrasts has the required sign with margin greater than $a/2$. Each realized contrast is an average of $N$ independent variables in $[-1,1]$ conditional on the signs. With probability at least $1-\alpha/4$ they all lie within $a/4$ of their conditional means when $2R\exp(-Na^2/32)\le\alpha/4$. Estimating all to error $\delta$ would then decode every sign.

For an adaptive algorithm, include all its independent coins in the transcript. Given a transcript, the posterior on the signs still factorizes. Each novel informative observation contributes its Bernoulli likelihood to one block. Which observation to request next depends only on the history and independent coins. Let $n_g$ be the number of distinct informative bits seen in block $g$. Recode each bit to $Z=2Y-1$ on the first member of its pair. The posterior log odds at $g$ are
$$
 \Lambda_g=\log\frac{1+2a}{1-2a}\sum_{g} Z.
$$
Given the underlying signs, the centered sums $M_g=\sum_g(Z-2a\theta_g)$ are martingales with $\sum_g E M_g^2\le b$ by orthogonal increments and the hard cap. Since the logarithm is at most $6a$,
$$
 E\sum_g |\Lambda_g|\le6a(2ab+\sqrt{Rb}).
$$
With probability at least $1/2$, the average absolute log odds are at most $24a^2 b/R+12a\sqrt{b/R}$. If $b\le10^{-4} R\log(R/\alpha)/a^2$, this is at most $\log(R/\alpha)/8$ since $\log(R/\alpha)\ge\log20$. On such a transcript, the best conditional probability of decoding every sign is
$$
 \prod_g(1+\exp(-|\Lambda_g|))^{-1}
 \le\exp\left(-\tfrac12 R\exp\left(-\sum_g |\Lambda_g|/R\right)\right)
 \le\exp(-R^{7/8}\alpha^{1/8}/2).
$$
Use $\log(1+x)\ge x/2$ on $[0,1]$ and Jensen's inequality. Unconditionally the error probability is at least $\alpha^{1/8}/8>5\alpha/4$ for $\alpha\le.05$. This contradicts simultaneous failure at most $\alpha$ plus the concentration failure $\alpha/4$. A prior contradiction proves existence of a fixed grade assignment with excessive failure.

For odd $T\ge5$ use the same construction with $\lfloor T/2\rfloor$ pairs and one extra fair slot. For $T=2,3$ use a single active top slot and a distinct fair baseline top slot at $k=T$. For $T=2$ take the baseline to be the complement instead, preserving balance and increasing the comparison gap. The single-sign proof applies directly. The constants in this lower bound certify order only.

## Finite minimax design for maximum coordinate MSE

For applications at small width, use the actual matrix of signed comparisons. This section applies to any given finite matrix. It concerns
$$
 \mathcal R_b=\inf_{\text{algorithm}}\sup_{|x_i|\le1/2}
 \max_a E(\widehat f_a-f_a)^2,
$$
with at most $b$ distinct coordinate observations. The maximum here is **outside** the expectation. The probability design can depend on the full known matrix. The lower proofs also allow adaptive dependence on previously observed grades. Put $\mathcal P=\{p\in[0,1]^n:\sum_i p_i=b\}$, with $n$ the number of slots and $0<b\le n$. Use $0^2/0=0$ and $u^2/0=\infty$ for nonzero $u$. An algorithm using fewer than $b$ observations can be padded with unused queries.

### Unbiased algorithms

Define
$$
 V_*=\min_{p\in\mathcal P}\max_a\sum_i a_i^2(1-p_i)/p_i .
$$
The minimax risk among procedures unbiased on every possible population lies between $V_*/4$ and $V_*/2$.

For the upper bound use the centered Horvitz–Thompson estimate and pivotal rounding. Pairwise covariances of the indicators are nonpositive, since each pair product can only decrease in conditional expectation. The covariance matrix has zero row sums since the count is fixed. Therefore for deterministic weights $z_i$,
$$
 \operatorname{Var}\sum I_i z_i
 =\sum_{i<j}(-\operatorname{Cov}(I_i,I_j))(z_i-z_j)^2
 \le 2\sum_i p_i(1-p_i)z_i^2.
$$
Apply this with $z_i=a_i x_i/p_i$.

For the lower bound take independent fair signs $Y_i=2x_i$. Write $I_i$ for whether a label is eventually queried and $p_i=E I_i$ under this prior. The observed signs $I_iY_i$ are pairwise orthogonal in mean square even with adaptive acquisition. For two queried coordinates condition just before observing the later one and separate the two possible orders. Also $E[\widehat f_a(1-I_i)Y_i]=0$ since the unread value is independent given the transcript whenever it remains unread. Pointwise unbiasedness gives $E[\widehat f_a I_iY_i]=a_i/2$. Orthogonal projection yields $E\widehat f_a^2\ge\sum a_i^2/(4p_i)$. Subtract $E f_a^2=\sum a_i^2/4$ to obtain the claim. The same $p$ works for all rows.

The factor two between the upper guarantee and the lower program is unavoidable for this comparison. Take $a=(1,-1)$ and $b=1$. Then $V_*/4=1/2$. With first-label probability $p$, unbiasedness forces the two conditional estimates to have slopes $1/p,-1/(1-p)$ in the observed centered grade. Offsets cannot reduce the worst variance over both equal-sign endpoint inputs below $1/[4p(1-p)]\ge1$. The symmetric estimator achieves one.

**Optimization.** For a least-favorable mixture $\lambda$ of comparison rows the weighted problem has $g_i=\sum_a\lambda_a a_i^2$ and optimizer $p_i=\min(1,c\sqrt{g_i})$ with $\sum p_i=b$, filling any remaining slots arbitrarily if the positive support is too small. The associated objective $\sum g_i(1-p_i)/p_i$ is a lower bound on $V_*$ for every mixture. Any trial $p$ gives an upper bound by evaluating the worst row. Strong duality follows from the convex epigraph program with a strictly feasible positive allocation when $b<n$. Numerically keep a small positive mass on every relevant row until checking the worst primal row. A dual optimizer with zero weights can leave the primal completion on zero-weight slots undetermined.

### Allowing bias and adaptive methods

For each row write
$$
 W_a(p)=\sum_i a_i^2(1-p_i),\qquad
 C_a(p)=\min_d\left[\|(1-p)\odot a-d\|_1^2+\sum_i d_i^2/p_i\right],
 \qquad
 \Gamma_*=\min_{p\in\mathcal P}\max_a[W_a(p)+C_a(p)].
$$
The program is jointly convex in $p$ and one $d$ per row, since the quadratic-over-linear term is a perspective. The following sandwich holds with a conservative numerical lower constant,
$$
 \boxed{\qquad \Gamma_*/300\le\mathcal R_b\le\Gamma_* .\qquad}
$$

**Upper bound.** Round $p$ pivotally. Estimate the row by $\sum_{i:p_i>0} I_i (a_i+d_i/p_i)x_i$. The bias is at most half the displayed residual norm. The covariance bound and $(u+v)^2\le2u^2+2v^2$ bound the variance by $W_a(p)+\sum d_i^2/p_i$. For computation the optimal $d_i$ has the sign of $a_i$ and magnitude $\min((1-p_i)|a_i|,p_i\tau)$, where the unique root is
$$
 \tau=\sum_i\big((1-p_i)|a_i|-p_i\tau\big)_+.
$$
This follows by differentiating after restricting to the segment between zero and $(1-p_i)a_i$. Thus the observed coefficient has magnitude $\min(|a_i|/p_i,|a_i|+\tau)$, with sign preserved. If a confidence interval is required, add the deterministic bias bound to the signed concentration interval with the new coefficients. Unbiased intervals cannot be silently reused after shrinking.

**Computational shortcut.** The reduced convex row objective $F_a(p)=W_a(p)+C_a(p)$ has derivative $-\min(|a_i|/p_i,|a_i|+\tau)^2$ at positive interior $p_i$. Differentiate on a fixed active set using the formula for $\tau$. The two expressions agree at a change of active set. For a zero coefficient use derivative zero. At a trial interior allocation, average these values and gradients over any mixture of rows, giving $\bar F$ and $g$. A certificate for the remaining optimization gap is
$$
 \bar F-g^\top p+\sum_{i=1}^b g_{(i)}
 \ \le\ \Gamma_*\ \le\ \max_a F_a(p),
$$
where $g_{(i)}$ are the sorted gradients in increasing order. The left side minimizes a supporting hyperplane over $\mathcal P$. This avoids a dense auxiliary variable matrix and gives a check on approximate optimization.

**Lower bound.** Fix any procedure of risk $r$ and take its inclusion probabilities under the same fair-sign prior. For any row the expected posterior variance is $W_a/4$, so $W_a\le4r$. To control the remaining term, define
$$
 L=\max_{0\le u_i\le1,\ \sum p_i u_i^2\le1}\sum_i(1-p_i)|a_i|u_i.
$$
Then $C_a\le L^2$. Indeed $L$ is the infimum over $d$ of $\|(1-p)\odot a-d\|_1+\sqrt{\sum d_i^2/p_i}$. The unit ball of this infimum is the convex hull of the two norm balls, whose polar is the intersection of their polars. A zero $p_i$ forces $d_i=0$ and causes no difficulty. Squaring the sum dominates the sum of squares.

Fix a maximizing $u$ and split its objective into dense terms $p_i\ge1/4$ and sparse terms $p_i<1/4$. The dense total is at most $\sqrt{3W_a}\le2\sqrt{3r}$ by Cauchy–Schwarz. Denote the sparse total by $L_s$. Form an alternative prior of independent signs, shifting their means on the sparse set to $\theta_i=\operatorname{sign}(a_i)u_i/2$ and leaving the others fair. If $P_0,P_1$ are the transcript laws, the chain rule gives
$$
 D(P_0\Vert P_1)=\sum_{\rm sparse}p_i[-\tfrac12\log(1-\theta_i^2)]
 \le\tfrac16\sum_i p_i u_i^2\le1/6.
$$
Hence their total variation is less than $0.3$. Conditional on a transcript, the two posterior means of the **realized finite target** differ by the nonnegative quantity
$$
 \Delta=\tfrac14\sum_{\rm sparse,\ unread}|a_i|u_i.
$$
Observed coordinates contribute identically. Under $P_0$, $E\Delta=L_s/4$ and $\Delta\le L_s/3$. Consequently $\int \Delta\min(dP_0,dP_1)\ge(1/4-0.3/3)L_s=0.15L_s$. The same integral is at most $2\sqrt r$ by the triangle inequality through the estimate, conditional Jensen, and the risk bound under each prior. Thus $L_s\le(40/3)\sqrt r$. Combining the two parts gives $W_a+C_a\le [4+(2\sqrt3+40/3)^2]r<300r$. This holds for all rows under the same $p$, proving the result.

## What to test in the translation protocol

1. Keep the registered exact full-budget calculation separate. Its support is usually much smaller than the all-budget support. The new all-budget comparisons would be supplementary unless explicitly locked before their own data exposure.
2. On ESA scale divide the fixed human grades by 100. Use group and segment weights in the coefficients before designing a sample. Distinct duplicate system slots are separate if they have their own labels. An ESA slot backed by two ratings consumes that pair of assessments. A deterministic grade range for MQM would need independent justification.
3. Evaluate the envelope and variance designs at **identical distinct slot caps**, including certainty observations. Compare uniform relevant slots, complete segments, full-winner union plus randomized residual coverage, the centered system-norm proposal of Schnabel et al., the summed absolute difference proposal, and a fixed score proxy with design-corrected residuals. A proxy fitted on the same revealed labels can bias the result. If an iid proposal repeats slots report actual unique reads and also compare a fixed-size version. The [prior note](label_prior.md) gives the individual baseline formulas.
4. Report maximum absolute error over all pairs and budgets **inside each trial**, worst coordinate RMSE across trials, regret, and interval coverage separately. The convex MSE result does not guarantee that optimizing it wins on the simultaneous criterion. Empty intervals after intersecting probabilistic bounds and exact completion bounds indicate a failed event or an implementation error. Retain such trials in failure counts.
5. The hard-cap upper designs are practical on a finite score matrix. The lower bound with fresh independent block signs is a worst case over score arrays and equal segment weights, with a substantial panel-size condition. Its constants should not be used as sample-size recommendations for the translation panels. Sharp worst-case inference on the given labels does not settle population variation over documents or rater effects.

Run `python3 -B -m unittest rank2.test_label_theory -v` for small checks without any score files.
