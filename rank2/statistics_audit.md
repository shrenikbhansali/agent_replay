# Statistical audit of sampled report design

I checked the [sampling proof](design_rates.md) against the [finite LP](ten.md) and the deterministic [order](design_theory.md) and [leading-count](design_audit.md) arguments. My checks use only synthetic distributions and exact synthetic weights.

## Verdict and scope

I found no material flaw in the finite risk inequalities or the leading population radius, with the quantifiers below. The sampling proof correctly separates a worst-case **empirical reconstruction** guarantee from a high-probability **population** guarantee. The strongest additions would be the explicit affine reader below, the improved exact tests, and a strict-ranking extension to the high-precision count. The latter is a new argument for fixed grids.

* The target is the **expected** grade on another iid prompt at the same width, sampling rule, and judge. The phrase “for a new prompt” could suggest coverage of its realized grade, which is impossible at the claimed rate. The guarantee concerns the supremum over budgets and judges for one common iid sample of prompts. The result needs neither iid candidates nor independent judges. Data-dependent judge development on the evaluation prompts is outside the model.
* Define regret as $\max_{2\le k\le T}[\max_j F_{jk}-F_{\widehat j(k),k}]$, with probability taken jointly over the sample and the reader's coins. A single realized recommendation is essential. If a policy is evaluated by its conditional expected grade under a mixed action, the two-way ambiguity argument loses its factor of two. Also specify that the full observations consist of sampled rows, with unknown prompt law.
* State even $T$ throughout the lower theorems and empirical transfers, $0<\alpha\le1/8$, $J\ge2$ for decisions, and fixed ex ante placements unless a deterministic adaptive proof is explicit. Sampling lower bounds use the full data so apply to every table. The fitted-column lower bound relies on a fixed grid or a common deterministic query path. Selecting and publishing sites after seeing the hidden curve can leak information.
* Distinguish the two uses of “grid.” The display rounds to nearest on a common uniform lattice of step $2e$ through $1/2$, with a fixed tie rule. The budget design is the set $S$. The bounded-error version of the lower theorem is worst case over admissible reporting errors. An arbitrary known deterministic reporting device with error at most $e$ need not induce these ambiguities.
* An exact empirical $F_1$ is available. Replacing it by a population constraint would change the estimator. For a fixed design, the empirical upper radius $B$ holds for every $N$. The lower bound at finite $N$ has slack. The large panel thresholds are **sufficient** for transferring the one-fewer-column impossibility. They are neither minimum panel sizes nor population sample-complexity guarantees.
* A design sequence **exists** at the sharp count and any sequence giving $O(r)$ error must have at least that leading count. A site count alone does not guarantee the rate. The exact leading regret conclusion uses $\log J=o(\log(H/\alpha))$. Necessity for regret of order $r$ from a two-judge subproblem does not itself require that restriction.
* For one fixed budget and one judge the $N^{-1/2}$ statement assumes fixed confidence. For $k\ge2$ a balanced word with the top half all ones versus its complement gives conditional grade gap at least $1/2$, since missing the top half has probability at most $1/4$. Vary the mixture probability locally. This also supplies the fixed-budget lower rate if desired.

## Finite and limiting proofs

**Upper risk.** The dual LP controls reconstruction against the empirical curve simultaneously, including perturbations that depend on the sample. A dyadic block starting at $a$ has $w_{ki}\le(k/a)w_{ai}\le2w_{ai}$. Bounded grades have standard deviation at most $1/2$, giving expected block maximum at most $1/\sqrt N$. Its one-row oscillation is $1/N$. A one-sided bounded-difference bound on that absolute maximum and a union over $JH$ suffice. The direct union requires the extra factor two. The smaller deterministic threshold can be chosen in advance. No union between those two alternatives is required.

**Sampling lower risk.** The ratio-32 construction has block mass at least $1-3.5/32-\exp(-3)>5/6$. Rounding the test budget upward accounts for the extra $0.5/32$. The outside grades can all oppose a sign. The decision argument requires fair complementary filler or an otherwise centered baseline. The entire balanced vector of words can be encoded by sorting common fixed labels with deterministic scores given those words, avoiding auxiliary information in the full rows. Bayes exact recovery factors over the independent signs even for joint randomized decoders. The affinity bound and the $J$-way second moment bound are both in the correct direction.

For explicit constants, write $\ell$ for the number of ratio-32 blocks. Then $H\le5\ell$ and $y=\log(\ell/(6\alpha))\ge\log(4/3)$. Hence $\log(H/\alpha)\le y+\log30\le13y$. The block bound $2a/3$ dominates
\[
 \frac13\sqrt{\frac{1-e^{-1}}{13}}\min(1,\sqrt{\log(H/\alpha)/N}).
\]
The judge test gives at least $\tfrac18\min(1,\sqrt{\log J/N})$ for accuracy and at least as much for regret. Taking the maximum proves that **$c=1/20$ works** for both inequalities, with the judge term zero when $J=1$.

**Transfer.** The systematic offsets have all prefix discrepancies bounded by a single uniform empirical CDF discrepancy. Taking left limits covers the half-open threshold convention. Summation by parts gives exactly the factor $s/T$ as an upper bound. The elementary exponential-martingale estimate gives $4\exp(-N\tau^2/2)=1/4$. On the all-half transcript the two failure probabilities sum to at least one conditionally on that transcript, giving unconditional maximum at least $3/8$. When $\lambda=0$ the LP part is vacuous. The strict-prefix-at-$e\sqrt N\ge1$ proof has margin $0.8+\sqrt{2\log16}/13<1$ and event probability at least $(1-1/(4\cdot0.8^2))(3/4)>1/4$.

**Leading constants.** The growing block ratio costs only $O(\log(1+\log Q))=o(A)$ in the log number of tests. In the fair binomial the indicated half-window has probability at least $3/8$ including any tie. The factor $3/16$ allows half credit at a tie. At $q=0$ the likelihood-ratio correction in log scale is $O(a\sqrt N)=O(\sqrt A)=o(A)$. At finite positive $q$ it is $O(\sqrt N)=o(A)$ for fixed $a$. At $q=\infty$ even the main exponent is $O(N)=o(A)$ for fixed $a<1/2$. These cover bounded $N$ on the last subsequence. The simultaneous error lower bound follows from $1-(1-p)^{J\ell}\ge1-\exp(-J\ell p)$ when $J\ell p/\alpha\to\infty$, including $\alpha\downarrow0$. The decision proof uses $\ell$ in place of $J\ell$.

**Count transfer.** With $2U_1\le\delta-e$ and $\lambda\ge1/2$, the tightened slack is at least $(\delta-e)/2$ and the loosened relative slack is $(\delta-e+\tau)/\delta$, with $\tau=O(U_1)$. These suffice for order. For the leading constant at $e/\delta\to1$, the extra $U_1=o(\delta-e)$ is important. The high-precision sufficiency target $r/\min(L,\sqrt{r/e})$ has inverse log $L+o(L)$ and tolerance ratio at most $\sqrt{e/r}$. The broadest width regime requires the strengthened deterministic audit.

**Finite counts.** Solving the two stated single-target LPs with rational primal and dual witnesses gives radii $0.00053710260647\ldots$ and $0.00050427038687\ldots$ in probabilities. At the displayed tolerance the transfer thresholds before strict rounding are $158237.5639\ldots$ and $1297939.5159\ldots$. I recover the stated first sufficient integers $158238$ and $1297940$. This independent calculation takes the global placements from the finite certificate as given. It does not re-run the combinatorial search. The greedy exact-count counterexample is sound because the digit-to-tail ratio is $s/(T-i-s+1)>N$ wherever the tail is nonzero. Its unusually fine precision lies outside the logarithmic precision regime below.

## A shorter, constructive leading upper bound

On a log-budget net of mesh at most $\eta$ with $M$ representatives let
\[
 u=\frac1N\log\frac{2JM}{\alpha},\quad
 \rho=\sqrt{1-\exp(-2u)},\quad
 s=\frac{(1-\rho^2)\operatorname{atanh}\rho}{\rho}\in[0,1].
\]
Use limiting values at $0,1$. If $\widehat x$ reconstructs the empirical mean at a representative to within $B$, predict $1/2+s(\widehat x-1/2)$ throughout its cell. With probability $1-\alpha$ its simultaneous population error is at most
\[
 \boxed{\rho/2+sB+\eta.}
\]
Indeed the binary KL divergence $d(x\Vert p)$ is jointly convex in empirical and population means by the log-sum inequality. Its tangent at $(1/2,(1+\rho)/2)$ has value $u$, with slopes $-2\operatorname{atanh}\rho$ and $2\rho/(1-\rho^2)$. Thus $d(x\Vert p)\le u$ implies $p\le(1+\rho)/2+s(x-1/2)$. Reflection gives the lower line. Integrating $1/(1-t^2)$ from $0$ to $\rho$ gives $s\le1$. Apply the bounded-observation Chernoff union bound from the note, then the reconstruction error and the population log-Lipschitz inequality. Ties can be coupled by a single uniformly randomized tie order for all subset sizes.

At finite positive $q$ use $\eta=1/N$, $M=O(1+N\log T)$, so $u=A/N+O(\log N/N)$ for a net of this order. The risk is at most $\psi(q)+o(1)$. This gives one elementary estimator without a KL inversion or a compactness step. At $q=0$ retain the dyadic bound, since the extra $\log N$ need not be negligible compared with $A$. At $q=\infty$ use the trivial bound.

## Sharper finite confidence obstructions

The three binomial test errors in the note round correctly. The direct one-judge bound at $T=32$, $N=1000$, $\alpha=.05$ is $0.0596777\ldots$, and rounding the affinity condition gives $1,660,731$. There are stronger statements at precision $\delta=0.0005$.

| Uniform 95% guarantee | Necessary number of iid prompts even with all rows |
|---|---:|
| Estimate a single $F_T$ to within $0.05$ percentage points | at least $3,800,001$ |
| Realized two-judge regret at $T$ at most $0.10$ percentage points | at least $2,705,543$ |

Use the rank-one bit, its opposite at rank $T$, and fixed balanced middle from the note. The label pool is fixed across alternatives. Observing all scores and grades can be reduced to observing the bits. Their binomial total is sufficient. For accuracy put equal prior on 81 probabilities $p_j=.46+.001j$, $0\le j\le80$. For decisions use just $p=.5\pm.0005$ and complementary words. First increase the spacing slightly about $1/2$. Then an estimate within $\delta$ recovers the correct alternative, or a recommendation of regret at most $2\delta$ identifies the better judge. The finite Bayes errors are continuous in the probabilities, so a strict lower bound above $0.05$ at the listed limiting spacings suffices.

Write $P_j(i)$ for the count mass and $M$ for the number of alternatives. The Bayes classification error is at least
\[
 \frac1M\sum_{j=0}^{M-2}\sum_i\min\{P_j(i),P_{j+1}(i)\}.
\]
At each count, choose an index attaining the maximal mass. Charge each adjacent minimum leftward before this index and rightward thereafter. Each nonmaximal-index term is charged at most once, so this sum is bounded by the sum of masses minus the maximum. The exact integer checks give lower bounds strictly above $0.05037493$ at $N=3,800,000$ for accuracy and $0.05000001885$ at $N=2,705,542$ for regret. Smaller sample sizes cannot help because an estimator can discard excess rows.

The [synthetic checks](test_statistics_audit.py) scale a binomial mode to $10^{20}$, then multiply successively by exact neighboring mass ratios outward and round **down** at every step. Ratios do not exceed one, so after $j$ steps the scaled loss is at most $j$. For a window of radius $w=9000$, add $w(w+1)$ to the sum of integer weights and bound all $N-2w$ omitted terms by the larger endpoint weight plus $w$. This upper bounds the true scaled normalizer. Dividing the integer weights by this upper bound gives pointwise rational lower masses. All pass/fail comparisons above are exact. These are necessary sizes for a worst-case confidence guarantee, without any empirical claim about benchmark variability.

## Extension of the sharp count to strict rankings

**Claim.** The high-precision leading count and log-density statement in [the sampling note](design_rates.md) hold for strictly ordered, balanced rows under the original hypotheses, including $e\sqrt N\to0$. This is a fixed-design population lower bound. It does not assert an analogous empirical lower bound at arbitrary precision.

Keep $A=\log(JH/\alpha)\to\infty$, $A=o(N)$, $r=\sqrt{A/(2N)}$, $L=\log(1/r)$, $U=\log(T/L)\to\infty$, $0<e=o(r)$ and $\log^+(1/g)=o(U)$ for $g=e\sqrt N$. Take even $T$ and $m=|S|=O(LU)$, since larger orders cannot violate the leading lower bound. The upper design is unchanged. The proof supplies the same finite product obstruction up to absolute constants on budgets through $K_0$ with $\log(K_0/L)=(1-o(1))U$.

### 1. A deterministic all-zero prefix when $\log(1+m)=o(U)$

Choose an integer $D$ with $D/[(m+1)(1+1/g)]\to\infty$ and $\log D=o(U)$. For example multiply the denominator by $\exp(\sqrt U)$ and round up. For an even integer $d\in[D,2D]$, put $d$ zeros at the top of each strict list and write $t=T-d$, $c=T/(2t)$. Eventually $t\ge T/2$ and $1/2\le c\le5/8$. Write $w'_s$ for width-$t$ weights and
\[
 a_s(d)=\binom ts/\binom Ts,\qquad S'=S\cap[2,t].
\]
Take any noiseless suffix LP witness $z$, so $\|z\|_\infty\le1/2$, $w'_1z=0$ and $w'_sz=0$ on $S'$. Let $h$ be $1/8$ on the first half of the suffix and $-1/8$ on the second half. For a common $\theta\in[0,1]$, set the suffix profiles to
\[
 x^\pm=c{\bf1}+\theta h\pm z/2.
\]
Both lie in the unit cube with sum $T/2$. Apply the note's systematic binary rounding to the suffix for each iid prompt. Every word is balanced. All judges can rank the same fixed labels by permuting them strictly. Use one uniform offset per prompt, shared by both words if both are needed.

At measured $s\le t$, both means are
\[
 \mu_s=a_s(c+\theta w'_s h),\qquad
 a_s/2\le\mu_s\le3a_s/4,\qquad w'_s h\ge1/16.
\]
The last inequality uses $s\ge2$ and the probability at most $1/4$ of missing the upper half. The empirical deviation is simultaneously bounded with probability at least $3/4$ by
\[
 v_s=\tau a_s s/t\le\tau/(d+1),\qquad \tau=\sqrt{2\log16/N}.
\]
Here $a_s s/t$ is the $(d+1)$-st original weight. For $s>t$ the value is identically zero, even if zero happens to be a rounding boundary. The empirical first budget is always $1/2$.

It remains to pick $d,\theta$ so that every nonconstant measured center is **strictly farther** than $v_s$ from the nearest rounding boundary. Average first over a uniform $\theta$ and then over a uniform even $d\in[D,2D]$. These are design choices for the two laws and are fixed before any prompt is sampled.

* If $a_s>e$, the interval traced by $\mu_s$ has length $a_s w'_s h\ge a_s/16$. The proportion of bad $\theta$ is at most $O(v_s/e+v_s/a_s)$ by counting the boundaries at spacing $2e$ intersecting the interval enlarged by $v_s$. Since $a_s\le\exp(-ds/T)$ we have $s/t\le2\log(1/e)/d$. Thus the bad proportion is $O(\tau/(de))$ uniformly in $d$.
* If $0<a_s\le e$, take $\tau<1/8$. The entire expanded interval lies in $[3a_s/8,7a_s/8]\subset(0,e)$. There is at most one boundary $b$ in $(0,e)$, the same for every $d$. A bad choice requires $a_s(d)\in[b,4b]$. While $a_s(d)>0$, $a_s(d+1)/a_s(d)=1-s/(T-d)\le\exp(-s/T)$. There are therefore at most $1+(T/s)\log4$ possible lengths in that range. For each such length the bad proportion is $O(v_s/a_s)=O(\tau s/T)$. Averaging over lengths gives $O(\tau/D)$ for this case. If zero is a display value this case is automatically safe.

The total bad probability over $m$ sites is $O(m\tau/(De)+m\tau/D)=o(1)$. Thus one pair $d,\theta$ works for all measured sites. The choice is independent of $z$. The length averaging handles even a boundary arbitrarily close to zero.

For every omitted $2\le k\le K_0=\lfloor T/(4D)\rfloor$, $a_k\ge1-kd/T\ge1/2$. Take $z$ to maximize $B_{t,k}(S',0)$. The two populations differ at the target by $a_k B_{t,k}(S',0)$. For decisions, put both words on the same labels, exchange their roles between worlds and duplicate the second judge as needed. All measured values in both worlds share the same transcript on the common good event. A smaller radius would force one of the worlds to fail with probability at least $3/8$. Consequently
\[
 R_J\ \ge\ \tfrac12 a_k B_{t,k}(S',0)
 \ \ge\ \tfrac1{16}\prod_{s\in S\cup\{1\}}\left|\frac{k-s}{k+s}\right|,
 \qquad
 D_J\ \ge\ a_k B_{t,k}(S',0).
\]
For estimation, simply duplicate a single word. The second inequality uses the [product lower bound](design_theory.md) in the suffix, then adds factors of magnitude at most one for any $s>t$. Here $K_0$ loses only $o(U)$ in log length.

### 2. Rounded sums are indistinguishable when $m^{12}/(Ng^6)\to0$

For this case use the full width and a noiseless maximizing $z$ for $B_T(S,0)$. Generate a balanced strict word from $1/2+z$ by systematic rounding and use its binary complement for the other world. All measured means are exactly $1/2$. Let $V\in[-1/2,1/2]^m$ be the centered measured vector from one prompt. In the first world the centered normalized sum is $X=N^{-1/2}\sum_{i=1}^N V_i$ and in the second it has the law of $-X$. Both have the same covariance. Include the complementary judge for decisions and duplicate as needed. The whole released table is then the same deterministic function of $X$ or $-X$, including any fixed tie rule. Its possible changes are confined to coordinate hyperplanes at odd multiples of $g$. The first budget is deterministic.

For $m\ge1$ let $Z$ be the centered Gaussian with that covariance, possibly singular. For any event in the released table let $C$ be its preimage in normalized sum coordinates. For $0<h<g/4$ convolve the indicator of the closed sup-norm $h$-neighborhood of $C$ with a product of smooth probability bumps supported on $[-h,h]$ in each coordinate. This majorizes $1_C$. Subtract the same construction for $C^c$ from one to get a minorant. Both agree with $1_C$ outside the $2h$-neighborhood of the rounding hyperplanes. Every third partial derivative has absolute supremum $O(h^{-3})$ with a dimension-independent constant by the one-dimensional derivative $L^1$ bounds.

Replace the independent summands successively by centered Gaussian summands with matching covariance. Conditional Taylor expansion to order two cancels all terms through that order. The third-order remainder summed over the $N$ replacements is $O(m^3/(h^3\sqrt N))$, since each coordinate has bounded third absolute moment before the $N^{-1/2}$ scaling, including the Gaussian coordinates. This bound holds for either smooth envelope and either sign of $X$.

A zero-variance Gaussian coordinate is zero and never near a boundary. For a nondegenerate marginal and a positive boundary $b=(2j+1)g$, the probability of $[b-2h,b+2h]$ is at most $4h/(g-2h)$ times the probability of $[b-g,b-2h]$ by monotonicity of the density on the nonnegative axis. The comparison intervals are disjoint. Reflect to treat the negative boundaries and sum over $m$ coordinates. Uniformly over all transcript events,
\[
 |\Pr(X\in C)-\Pr(Z\in C)|
 \ \le\ O\!\left(\frac{mh}{g}+\frac{m^3}{h^3\sqrt N}\right),
\]
and the same holds for $-X$. This avoids any smallest-eigenvalue assumption and covers deterministic treatment of observations exactly on a boundary. Choose $h=m^{1/2}g^{1/4}N^{-1/8}$, eventually below $g/4$. The two transcript laws have total variation distance $O((m^{12}/(Ng^6))^{1/8})=o(1)$. For $m=0$ they coincide.

Hence the minimum average testing error is at least $(1-o(1))/2>\alpha$. Any radius strictly below $B_T(S,0)$ for estimation or $2B_T(S,0)$ for realized regret would solve this test. The full-width product bound therefore holds with $K_0=T$.

### 3. Exhaustion and localization

On any subsequence with $\log L=o(U)$, $m=O(LU)$ implies the hypothesis of part 1. Every remaining potential counterexample has a further subsequence on which $U=O(\log L)$, so $m=O(L\log L)$, $1/g\le L^{o(1)}$ and $L\le\tfrac12\log(2N)$. Part 2 applies there. Equivalently, split subsequences according to whether the ratio $\log L/U$ tends to zero or is bounded below by a positive constant.

In either case an $O(r)$ guarantee requires
\[
 (m+1)\pi^2/2\ \ge\ [L-O(1)]\,(H_{K_0}-H_{m+1})_+,
 \qquad H_j=\sum_{i=1}^j i^{-1}
\]
by the same discrete harmonic comparison as in the note. Since $\log(K_0/L)=(1-o(1))U$ and $\log((m+1)/L)\le O(1)+\log U$, this forces $m\ge(2/\pi^2-o(1))LU$. Every interior interval $[L\exp(aU),L\exp(bU)]$ with $0<a<b<1$ lies below $K_0$ eventually. The same localization as in the [design audit](design_audit.md) forces fraction $b-a+o(1)$ at the leading count. This extension treats fixed placements only. No claim is made at $e=0$.

## Reproduction

Run `python3 -B rank2/test_statistics_audit.py -v`. The five synthetic tests cover the lower-mass recurrence, large-sample necessary conditions, three small binomials, rational fixed-target thresholds, and a numerical check of the KL tangent inequality.
