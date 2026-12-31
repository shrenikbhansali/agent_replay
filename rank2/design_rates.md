# How many columns are useful when questions are sampled?

**Sampling and reporting errors.** A publisher computes exact subset means on $N$ independent prompts and rounds the resulting table. Write $B$ for the certified worst-case reconstruction bound on the chosen columns. For a new prompt from the same law, simultaneous error over all budgets is at most
$$
 B+O\!\left(\sqrt{\frac{\log(1+\log T)+\log(1/\alpha)}{N}}\right)
$$
with confidence $1-\alpha$. Up to saturation, the sampling term is necessary in order even with every rank on every prompt. It has a **double logarithm** in width $T$. The proof uses one sample of prompts for all budgets and analytic averaging over subsets. There is no amplification of prompt uncertainty by interpolation coefficients.

Two distinct lower bounds are needed. Exact indistinguishability for a population table alone does not imply indistinguishability after random sampling. Below, a coupling transfers the compression obstruction to rounded empirical tables of strict binary rankings. At fixed positive display precision the population minimax radii converge to the exact table radii. An exact empirical scalar can encode many integer rank counts. Arbitrarily precise empirical displays do not inherit the general population column lower bound.

## Model

Each prompt contains $T$ slots with binary labels and arbitrary score rankings. Different judges see the same labels. Use fixed priority or uniform averaging inside ties. Prompts are iid, allowing arbitrary dependence among slots and judges within each prompt. Let $X_i\in[0,1]$ be the prompt grade at descending rank $i$. The prompt curve is $G(k)=w_kX$ with
$$
 w_{ki}=\binom{T-i}{k-1}/\binom Tk,\qquad
 F_k=E G(k),\qquad \bar F_k=N^{-1}\sum_{r=1}^N G_r(k).
$$
The population target is $F$ at this same fixed width and with this same sampling rule. Each reported budget covers all judges. The table gives **empirical** $\bar F_1$ exactly, and $\bar F_s$ rounded to nearest on a grid of step $2e$ containing $1/2$ for $s\in S\subseteq\{2,\ldots,T\}$. The upper bound allows arbitrary perturbations of at most $e$. The central lower bound uses literal rounding or the worst case over such perturbations. All evaluations of $G_r(k)$ use analytic expectations. There is no Monte Carlo noise from drawing a few subsets.

Let $B=B_T(S,e)$ be the maximum over $k$ of the [fixed-grid LP](ten.md)
$$
 B_k=\max\{w_kz:\|z\|_\infty\le1/2,\ w_1z=0,\ |w_sz|\le e\ (s\in S)\}.
$$
Fix $0<\alpha\le1/8$. Let $R_J$ be the smallest radius giving a uniform $1-\alpha$ guarantee on maximum absolute population error over all $K=2,\ldots,T$ and all $J$ judges, given the table. Let $D_J$ be the analogous guarantee on maximum **population regret** of the recommended judge across these budgets. Take the infimum over readers, including randomized decisions. For $D_J$ take $J\ge2$. Define
$$
 H=1+\lfloor\log_2(T/2)\rfloor,\quad
 U_J=\min\left\{
 \sqrt{\frac{\log(2J(T-1)/\alpha)}{2N}},\quad
 \frac{1}{\sqrt N}+\sqrt{\frac{\log(JH/\alpha)}{2N}}
 \right\},\quad
 r_J=\min\left\{1,\sqrt{\frac{\log(JH/\alpha)}{N}}\right\}.
$$

## Sampling theorem

For every even $T\ge2$ and $N\ge1$, put $\tau=\sqrt{2\log(16)/N}$ and $\lambda=(1-\tau/e)_+$, taking $\lambda=0$ if $e=0$. There is a numerical $c>0$ such that
$$
 \boxed{\max\{c r_J,\lambda B\}\le R_J\le\min\{1/2,B+U_J\},}
$$
$$
 \boxed{\max\{c r_J,2\lambda B\}\le D_J\le\min\{1,2(B+U_J)\}.}
$$
The upper bounds hold at every width. All lower bounds here hold with strict rankings, exactly $T/2$ passes on every prompt and a common pool for all judges. In particular, if $e\sqrt N\ge 2\sqrt{2\log16}$, or just $B=O(r_J)$, both risks have order $B+r_J$. For fixed $T,J,e>0$ and confidence, $R_J\to B$ and $D_J\to2B$ uniformly over the finitely many grids. Hence a uniquely minimax placement from [the exact search](ten.md) also uniquely minimizes each of these risks for all sufficiently large $N$ at the same column count. The proof does not imply this last conclusion for realistic sample sizes. Some verified separations between grids are very small.

### Upper bound in four steps

1. Apply the certified deterministic predictors to the empirical table. Their error against $\bar F$ is at most $B$ for every sample. Compare $\bar F$ to $F$ afterwards. This avoids multiplying the sampling error by the norm of a predictor.
2. For a dyadic group $a\le k<2a$ with $a=2,4,\ldots$, each $w_{ki}\le2w_{ai}$. Indeed $w_{ki}/k$ is $1/T$ times the probability that $k-1$ draws from the other slots all rank below $i$. Therefore
$$
 E\max_{a\le k<2a}|\bar F_k-F_k|
 \le 2\sum_i w_{ai}E|\bar X_i-EX_i|\le1/\sqrt N.
$$
3. Changing one prompt changes that maximum by at most $1/N$. The bounded-differences inequality and a union bound over $JH$ groups give the second term in $U_J$. A direct two-sided Hoeffding union bound gives the first. Choose the smaller threshold before looking at the data.
4. Selecting the largest predicted accuracy loses at most twice the simultaneous error. A constant prediction $1/2$ or the trivial regret cap gives the stated clipping.

### Why even the full sample costs a double logarithm

Let $Q=32$, $b_0=0$, and $b_i=Q^{i-1}$ for $i=1,\ldots,L$ up to $T/2$. Then $L=1+\lfloor\log_Q(T/2)\rfloor$. In each prompt put one Bernoulli bit $Y_i$ on every rank in block $(b_{i-1},b_i]$, and its complement on the reflected bottom block. Fill unused symmetric pairs by fixed opposite grades. For independent signs $\theta_i=\pm1$ the bits are independent with probabilities $1/2+a\theta_i$, for $0<a<1/2$. All rows are balanced.

At $k_1=T$ the winner is in block 1. For $i>1$ choose $k_i=\lceil3T/b_i\rceil$. The probability $p_i$ that the best selected rank lies in block $i$ satisfies
$$
 p_i\ge1-k_i b_{i-1}/T-\exp(-k_i b_i/T)
 \ge1-3.5/32-\exp(-3)>5/6 .
$$
The first subtraction bounds hitting an earlier rank. The second bounds missing the entire leading $b_i$ ranks. Relative to the known baseline at $a=0$, the sign of the mean shift at $k_i$ is $\theta_i$ and its magnitude is at least $a(2p_i-1)>2a/3$. The entire outside mass can oppose the bit. For a decision version fill each unused pair by an independent fair bit and its complement so that the baseline is exactly $1/2$. Rank the same labeled slots for a second judge with the complementary word. Its curve is the complement at every budget. Any additional judges may duplicate that judge. Error below $2a/3$ for estimation or $4a/3$ for regret would recover every sign. One can fix labeled candidate identities and produce strict scores deterministically from the words. Even seeing those scores and grades then supplies no more information about the signs than the bits themselves.

Give the signs independent equal priors. The affinity $\sum\sqrt{p q}$ between the two laws of one bit observed $N$ times is $(1-4a^2)^{N/2}$. Cauchy–Schwarz gives total variation at most the square root of one minus squared affinity, so the minimum average sign error is at least $(1-4a^2)^N/4$. The likelihood and prior factorize, hence the best probability of recovering all signs is the product of individual success probabilities. Take
$$
 a=\tfrac12\sqrt{1-(6\alpha/L)^{1/N}} .
$$
Then the probability of some error is at least $1-\exp(-3\alpha/2)>\alpha$. Since $L\asymp H$ and $1-\exp(-x)\asymp\min(1,x)$, this proves the sampling lower bound for a fixed number of judges.

To obtain the $\log J$ term put independent bits on rank one for all judges, with opposite last ranks and fixed balanced middles. In alternative $j$ only bit $j$ has probability $1/2+a$. Under the null all have probability $1/2$. The likelihood ratio $L_j$ has $E_0 L_j^2=(1+4a^2)^N$. For any recommendation at $T$, Cauchy–Schwarz bounds average success by
$$
 J^{-1}\sum_j E_0[1\{\widehat j=j\}L_j]\le J^{-1/2}(1+4a^2)^{N/2}.
$$
With $a=\min(1/4,\sqrt{\log J/(16N)})$ this is at most $J^{-3/8}$. Wrong choices cost $a$, and simultaneous estimation within less than $a/2$ would identify the best. Taking the larger of the two obstructions proves the $c r_J$ terms.

### Transferring a deterministic LP witness to iid binary prompts

A central population ambiguity might be resolved by the distribution of sample means. The following coupling keeps every sampled report near its central cell simultaneously.

For any profile $x$ of sum $T/2$, set $P_i=\sum_{j\le i}x_j$. For each prompt draw a single independent uniform $U$ on $[0,1)$ and make the binary word
$$
 Y_i=\lfloor P_i+U\rfloor-\lfloor P_{i-1}+U\rfloor .
$$
Every word has exactly $T/2$ passes and $E Y_i=x_i$. The empirical average of every prefix differs from $P_i$ by at most the empirical uniform CDF discrepancy $D_N$ since $\lfloor P_i+U\rfloor$ differs from $\lfloor P_i\rfloor$ by a threshold indicator. Summation by parts with decreasing rank weights gives
$$
 |\bar F_s-w_sx|\le (s/T)D_N\qquad\text{simultaneously for all }s.
$$

For completeness $\Pr(D_N>t)\le4\exp(-Nt^2/2)$ suffices. On $0\le v\le1/2$ write $M(v)=(\#\{U_r\le v\}-Nv)/(1-v)$. Conditional on the uniforms revealed so far, the remaining ones are uniform on $(v,1)$, giving the martingale property. At $1/2$ this is a sum of $N$ fair signs. The maximal inequality for $\exp(\pm h M)$ gives each one-sided tail at $Nt$ at most $\exp(Nh^2/2-hNt)$. Optimize at $h=t$ and reverse the uniforms for the other half of the interval. The proof applies on finite grids and then a dense sequence. Thus $D_N\le\tau$ has probability at least $3/4$.

Take a maximizing $z$ for $B$ and any $0<\lambda'<\lambda$. Use $x^\pm=1/2\pm\lambda' z$. In either world, on this event every released number rounds to $1/2$. The empirical pass rate is identically $1/2$. The two target values differ by $2\lambda' B$. For the choice version add the complementary judge and duplicate it if needed. Recommendations incur regret $2\lambda'B$ on the wrong side. On the common transcript a randomized reader has conditional failure probabilities summing to at least one for any smaller radius. Thus one world fails with probability at least $3/8$. Take the supremum over $\lambda'$. This proof also works on the all-half path of a deterministic adaptive grid. It does not condition a lower bound on the random seed of a randomized grid.

## Exact leading risk, including the nonvanishing regime

**Theorem.** Put $A=\log(JH/\alpha)$ and $\psi(q)=\tfrac12\sqrt{1-\exp(-2q)}$. Suppose $A\to\infty$ along any sequence of even widths, sample sizes and confidence levels as above. With all prompts revealed, the minimax simultaneous accuracy radius satisfies
$$
 R_J^{\rm full}=(1+o(1))\psi(A/N).
$$
The same leading radius holds from any fixed table with $B=o(\psi(A/N))$. If $J\ge2$ and $\log J=o(\log(H/\alpha))$, in particular for fixed $J$, simultaneous decision regret is $(2+o(1))\psi(A/N)$ under either information model. These are high-probability radii. For $A=o(N)$, $\psi(A/N)\sim\sqrt{A/(2N)}$.

**Lower proof.** Use the geometric blocks above with integer ratio $Q=\max(32,\lceil A\rceil)$ and $L=1+\lfloor\log_Q(T/2)\rfloor$. The first budget stays $T$. For $i>1$ take $k_i=\lceil\sqrt Q T/b_i\rceil$. Now $p_i\ge1-(\sqrt Q+1/2)/Q-\exp(-\sqrt Q)=1-o(1)$ uniformly. The shift at each test budget is at least $(1-o(1))a$ with its bit's sign. For accuracy use independent bits for every judge and block. All words remain balanced and can be realized on the same labels. There are $JL$ independent tests with $\log(JL/\alpha)=A-o(A)$, since $H\le L(1+\log_2 Q)$.

The exact single-bit Bayes error $p_N(a)$ is the probability that a binomial count with success probability $1/2+a$ falls below $N/2$, plus half its tie probability. Under the fair binomial, the interval $[N/2-\sqrt N,N/2]$ has probability at least $3/8$ by symmetry and Chebyshev's inequality. Bounding the likelihood ratio from below there gives
$$
 p_N(a)\ge\tfrac{3}{16}(1-4a^2)^{N/2}
 \left(\frac{1-2a}{1+2a}\right)^{\sqrt N}.
$$
Consider subsequences with $A/N\to q\in[0,\infty]$. For $q=0$ take $a=(1-\gamma)\sqrt{A/(2N)}$ for fixed $0<\gamma<1$. Then $\log p_N(a)\ge-[(1-\gamma)^2+o(1)]A$. For $0<q<\infty$ take any fixed $a<\psi(q)$, so $-\tfrac12\log(1-4a^2)<q$. For $q=\infty$ take any fixed $a<1/2$. In every case $JL p_N(a)/\alpha\to\infty$, so the probability $1-(1-p_N(a))^{JL}$ of at least one error exceeds $\alpha$ eventually. Let $\gamma\downarrow0$ or $a\uparrow\psi(q)$. For decisions use the complementary pair construction with $L$ tests and the stated restriction on $J$. The simultaneous regret threshold doubles.

**Upper proof.** For $q=0$ the dyadic bound already gives the leading constant, and for $q=\infty$ the trivial bounds match. The following extra argument covers $0<q<\infty$. Take a net of $O(1+N\log T)$ integer budgets such that every log budget is within $1/N$ of its representative. One integer representative per nonempty log cell suffices. Both empirical and population curves are 1-Lipschitz in log budget. Indeed if $k<l$, choose a uniform $k$-subset of a uniform $l$-subset and couple the tie order. The larger winner survives with probability $k/l$, so the difference is at most $1-k/l\le\log(l/k)$.

For each representative let $p=F_k$, $x=\bar F_k$, and let $d(x\Vert p)$ be binary relative entropy. The Bernoulli Chernoff bound $\Pr\{d(x\Vert p)>u\}\le2\exp(-Nu)$ holds for bounded observations, since convexity bounds their exponential moments by those of Bernoulli variables with the same means. The union bound gives $d(x\Vert p)\le q+o(1)$ at all representatives and judges simultaneously with probability $1-\alpha$. The extra logarithmic cost is $O(\log N)=o(N)$.

For two probabilities $p_1,p_2$ satisfying $d(x\Vert p_j)\le u$, their affinity $C=\sqrt{p_1p_2}+\sqrt{(1-p_1)(1-p_2)}$ obeys $C\ge\exp(-u)$. In fact the average of the two divergences is $d(x\Vert p_*)-\log C$ with $p_*=\sqrt{p_1p_2}/C$. Hence $|p_1-p_2|\le\sqrt{1-C^2}\le2\psi(u)$. Use the midpoint of the feasible range and extend it to nearby budgets. For a reconstructed table, allow each empirical representative to range within $B=o(1)$ of its reconstruction. The resulting feasible diameter is at most $2\psi(q)+o(1)$ uniformly. Otherwise compactness gives a limiting pair with a common empirical value and divergences at most $q$ by lower semicontinuity, contradicting the diameter bound. Select the largest estimate for the decision upper bound. This completes all subsequences.

## Finite numerical implication

A single unknown bit already gives a useful exact lower bound. At rank one put a Bernoulli bit of probability $1/2\pm a$, at the last rank its complement, and fill the middle with fixed balanced grades. The second judge orders the common labels complementarily. The average error of the best test with equal priors is exactly
$$
 \Pr\{Z<N/2\}+\tfrac12\Pr\{Z=N/2\},\qquad Z\sim\operatorname{Bin}(N,1/2+a).
$$

| Prompts | $a$ in pp | Test error | Wrong-judge regret in pp |
|---:|---:|---:|---:|
| 733 | 3.0 | 0.051926 | 6.0 |
| 1,000 | 2.5 | 0.056855 | 5.0 |
| 1,043 | 2.5 | 0.053028 | 5.0 |

At each size a uniform 95% population guarantee below $a$ accuracy error or $2a$ regret is therefore impossible even with full prompt data. The examples use constructed prompt laws. They leave the risk on particular benchmarks unspecified. For comparison at width 32 and $N=1000$ the universal one-judge $U_1$ at 95% is 5.968 pp by the direct bound. The five-column optimum adds at most 1.582 pp to this conservative guarantee. Publishing the whole curve still leaves sampling uncertainty.

A separate necessary condition for estimating even $F_T$ within $\delta<1/2$ at confidence $1-\alpha$ follows from the affinity bound as $a\downarrow\delta$.
$$
 N\ge\frac{\log(4\alpha(1-\alpha))}{\log(1-4\delta^2)}.
$$
At $\delta=0.0005$ and $\alpha=.05$ this requires at least 1,660,731 prompts in the worst case. The same lower bound applies to guaranteeing regret of at most $0.001$. This necessary condition is specific to the unstructured worst-case population model.

## Column counts at statistical precision

Let $M_T(\delta,e)$ denote the deterministic column count of [the design problem](design_theory.md), excluding free $F_1$. Write $M_{T,N,\alpha}^{\rm pop}(\delta,e)$ for the smallest fixed column count giving one-judge population radius at most $\delta$. The preceding theorem immediately yields
$$
 M_T(\delta/\lambda,e)\le M_{T,N,\alpha}^{\rm pop}(\delta,e)
 \le M_T(\delta-U_1,e)
$$
when $\lambda>0$ and $\delta>e+U_1$. The analogous bracket for simultaneous population regret uses $\delta/2$ and $U_J$. The lower side extends to deterministic adaptive requests and the upper side is a fixed design. Below the statistical lower bound the guarantee is impossible regardless of column count.

**Order consequence.** Suppose $T\to\infty$, $\delta\to0$, $e\sqrt N\ge2\sqrt{2\log16}$ and $2U_1\le\delta-e$. Put $L=\log(1/\delta)$ and $n_0=L/\sqrt{1-e/\delta}$. The deterministic order theorem then gives
$$
 M_{T,N,\alpha}^{\rm pop}(\delta,e)\asymp n_0\log(1+T/n_0).
$$
Indeed both adjusted targets are within constant factors of $\delta$ and their distances from $e$ are within constant factors of $\delta-e$. For the enlarged target, $1-\lambda e/\delta=1-e/\delta+\tau/\delta$ and $\tau=O(U_1)$. Removing the free anchor changes the diverging counts by at most one. For example with fixed confidence, $T\to\infty$, $r_1\to0$, $\delta=C r_1$ for sufficiently large constant $C$, and $e$ a fixed proportion of $\delta$ bounded away from zero and one, this gives the number of columns needed to achieve the full-data statistical rate.

For an asymptotically exact leading constant one can transfer the brackets in [the design audit](design_audit.md) whenever their own assumptions hold. If $e/\delta\to0$, the order conditions above already keep both adjusted logarithms at $L+O(1)$ and both ratios vanishing. When $e/\delta\to1$, take $U_1=o(\delta-e)$ so that the adjustment to $1-e/\delta$ is relatively negligible. In either case, if $T/n_0\to\infty$, the corresponding leading constants multiply $L\log(T/n_0)$. These deductions depend on the deterministic asymptotic proof. The finite sampling theorem itself uses neither analytic continuation nor the asymptotic brackets.

### Finer displays via a tied prefix

The multiplicative factor $\lambda$ can vanish when $e\sqrt N$ is small. The sampling lower bound still applies. For a large enough width one can also keep the high-precision column obstruction on a shorter range of budgets. This argument permits uniform tie averaging.

Take an even $d<T$ with $\tau/(d+1)<e$. Tie the top $d$ slots, if any, in a single score block containing $d/2$ passes and use strict rankings on the remaining $T'=T-d$ slots. Draw their grades by the same systematic rounding. The deviation of every empirical mean from its population mean is now at most $w_{T,s,d+1}D_N\le D_N/(d+1)$, because the first $d$ centered errors are zero and the weights decrease. Relative to $1/2$, the mean signal at budget $k$ is the suffix signal multiplied by
$$
 A_k=\binom{T'}k/\binom Tk ,
$$
the probability the subset misses the tied block. For $k>T'$ the signal is zero. In the suffix use a noiseless central witness vanishing at $S'=S\cap[2,T']$ and at 1. Both sampled transcripts round to $1/2$ on the same high-probability event. Thus for every omitted $k\le T'$,
$$
 R_1\ge A_k B_{T',k}(S',0)\ge
 \frac{A_k}{4}\prod_{s\in S'\cup\{1\}}\left|\frac{k-s}{k+s}\right|.
$$
The last step is the finite product obstruction in Section 3 of [the design proof](design_theory.md). All prompts remain balanced. For the empirical target, deterministic equally spaced offsets replace $\tau$ by $1/(2N)$ in the cell condition, but one must also subtract the target error $w_{T,k,d+1}/(2N)$ from the lower bound.

For $K_0=\lfloor T/(2\max(1,d))\rfloor$, all $k\le K_0$ have $A_k\ge1/2$ by a union bound. Consequently any successful $m$-column design at $\delta<1/8$ must satisfy
$$
 (m+1)\pi^2/2\ge \log(1/(8\delta))\,(H_{K_0}-H_{m+1})_+ ,
$$
where $H_j=\sum_{k\le j}1/k$ here denotes a harmonic number. This follows by summing the omitted-budget product bound with weights $1/k$. Every observed site, even beyond $K_0$, contributes at most $\pi^2/2$ by the discrete integral comparison in the design proof. In particular when $L\to\infty$, $\log(T/L)\to\infty$, $\log(1+d)=o(\log(T/L))$, $e/\delta\to0$ and $2U_1\le\delta$, the lower bound is $(2/\pi^2-o(1))L\log(T/L)$. To see this, it suffices to consider $m=O(L\log(T/L))$, since larger orders already imply the bound. Then $H_{K_0}-H_{m+1}\ge(1-o(1))\log(T/L)$. The high-precision upper bracket at target $\delta-U_1$ matches this lower bound. This extension needs no lower bound on $e\sqrt N$, but it does need the stated width relative to the tied prefix and $e>0$.

**Strict variant at sampling precision.** If $e\sqrt N\ge1$, ties in the trimmed construction can be removed. Take $d=12<T$ or any larger even constant. Independently for each prompt, fill the first $d$ ranks by the alternating word or its complement with equal probability. The population prefix still averages to $1/2$. With probability at least $1-1/(4\cdot.8^2)$, the empirical frequency of the first pattern differs from $1/2$ by at most $.8/\sqrt N$ by Chebyshev's inequality. Its contribution to every empirical budget error is then at most $.8/\sqrt N$. The suffix contributes at most $\sqrt{2\log16/N}/13<.2/\sqrt N$ on an independent event of probability at least $3/4$. Both events hold with probability above $1/4$, sufficient for the two-world lower bound at $\alpha\le1/8$. The harmonic obstruction then holds for strictly ordered balanced pools.

### Sharp number of columns for full statistical efficiency

Take $A=\log(JH/\alpha)\to\infty$, $A=o(N)$, $r=\sqrt{A/(2N)}$, $L=\log(1/r)$, $U=\log(T/L)\to\infty$. Suppose $0<e=o(r)$ and $\log^+(1/(e\sqrt N))=o(U)$. In the model allowing tied scores, the following sharp leading count is enough to retain the full-data $(1+o(1))r$ simultaneous accuracy radius, and is necessary even for any fixed constant times $r$.
$$
 \boxed{\qquad m=(2/\pi^2+o(1))\,L U.\qquad}
$$
Here a column contains one common budget for all judges. The same holds for regret when $\log J=o(\log(H/\alpha))$, with full risk $(2+o(1))r$. At $e\sqrt N\ge1$ the strict variant gives the same necessity without ties.

For sufficiency design at deterministic target $r/\min\{L,\sqrt{r/e}\}$. This is $o(r)$, its logarithm in inverse probability is $L+o(L)$ and the ratio of display tolerance to target vanishes. Apply the high-precision upper bracket of [the design audit](design_audit.md), then the full-data efficiency theorem above. For necessity take $d=O(1+1/(e\sqrt N))$ in the tied construction. The harmonic obstruction at population target $Cr$ gives the matching constant for every fixed $C>0$. Use duplicate judges for the estimation lower bound and the complementary pair for decisions. By restricting the product information sum to $[L\exp(aU),L\exp(bU)]$, $0<a<b<1$, the localization argument in the audit also forces a fraction $b-a+o(1)$ of sites in every such interval for a design attaining the leading count. This controls density on a log scale and allows fluctuations in individual adjacent ratios.

For example, take fixed confidence and fixed $J$, $N\sim T^p$ with $p>0$ and display half-step $e\sim2/\sqrt N$. Then $r\sim\sqrt{\log\log T/(2N)}$ and the sharp number is $(p/\pi^2+o(1))(\log T)^2$, even for strict balanced lists. This example only needs the shorter upper proof in the audit since $\log L=o(U)$. It describes growing widths. The exact finite grids should be used at 32 and 64.

## Strict finite panels and a precision counterexample

For the **empirical** target on exactly $N$ prompts there is a separate elementary transfer. Realize a profile $x$ with integer total by the $N$ systematic offsets $(j-1/2)/N$ for $1\le j\le N$. Every prefix error is at most $1/(2N)$ and hence every $s$-budget error is at most $s/(2NT)$. For even $T$, strict balanced rows suffice. The empirical minimax radius at fixed grid $S$ lies between
$$
 \left[(1-1/(2Ne))_+ B-1/(2N)\right]_+\quad\text{and}\quad B
$$
when $e>0$. Apply the construction to central twins shrunk just below the indicated factor. Rounding at the measured sites agrees strictly, and the two target half-errors lose at most $1/(2N)$. No parity condition on $N$ is required. Using $s/(2NT)$ individually in the LP gives a sharper test whenever all reduced tolerances are positive.

In particular, at $e=1/20000$ and $\delta=1/2000$, let $B_*$ be the exact optimum with one column fewer than the claimed minimum. The threshold
$$
 N>\frac{B_*/e+1}{2(B_*-\delta)}
$$
suffices to transfer the lower count to an exactly $N$-prompt empirical panel. From the rational optima this gives $N\ge158{,}238$ for width 32 and $N\ge1{,}297{,}940$ for width 64. These are sufficient panel sizes for the argument. It gives no such conclusion at $N=1000$. The upper grid guarantees apply at every panel size.

**Why precision assumptions matter.** With strict rankings and an exact display on a finite binary panel, a single high-budget scalar can encode all leading rank counts. Write $c_i\in\{0,\ldots,N\}$ for the number of passes at rank $i$. Choose
$$
 s=\lfloor NT/(N+1)\rfloor+1,\qquad b_i=\binom{T-i}{s-1}.
$$
The integer $N\binom Ts\bar F_s=\sum_{i\le T-s+1}b_i c_i$ determines these counts greedily. Indeed $b_i>N\sum_{j>i}b_j$ because the sum is $\binom{T-i}s$ and $s>N(T-s)$. The same decoding works for tolerance $e<1/(2N\binom Ts)$ by rounding back to the integer. For $q=T-s+1\ge T/(N+1)$ leading ranks, an answer at any budget $k$ can use $1/2$ for the unknown tail, with error
$$
 \tfrac12\binom{T-q}k/\binom Tk\le\tfrac12\exp(-k/(N+1)).
$$
Thus additional columns need to cover only budgets through $D=\min(T,\lceil(N+1)\log(1/(2\delta))\rceil)$. For these budgets, the curve is itself a mixture of width-$D$ curves by first drawing a uniform $D$-subset and then a uniform $k$-subset inside it. The deterministic width-$D$ upper design therefore suffices. This is an upper construction for ordinary positive $\delta<1/2$ with $D\ge2$.

For example let $T$ be even of order $\exp((\log N)^2)$, $e=0$, $\delta=N^{-1/4}$. The unrestricted population table needs order $(\log N)^3$ columns. The strict empirical panel needs at most order $(\log N)^2$ by the decoding construction. The smaller count also suffices at order $\delta$ for the population target under iid strict rankings because $U_1=o(\delta)$. This counterexample does not cover fractional rank grades from general score ties, and relies on enormous display precision. It prevents a blanket transfer of population column complexity to finite strict archives.

## Scope for the current paper

The finite table results and exact column counts concern the observed panels. A short addition can state the two-line dyadic bound, the matching geometric-block lower rate, and the single-bit numerical test. These explain why one should report prompt uncertainty separately even after publishing all scores. The more technical transfer and asymptotic counts fit an appendix or a separate treatment. For a known target budget only, the full-data sampling rate is $1/\sqrt N$ for one judge, with no search over scales. For comparing many judges use the $J$ dependence or paired uncertainty estimates as appropriate.

The proof relies on common prompts and exact averaging over all subsets within each prompt. Independent simulation noise at each reported budget requires extra uncertainty terms. Substituting a known population pass rate for the missing empirical pass rate can introduce a coefficient-dependent error. The lower constructions use worst-case, possibly heterogeneous prompts. They do not provide a confidence interval for a particular judged benchmark, or address changes in candidate generation.

Run `python3 -B -m unittest rank2.test_design_rates -v` for small synthetic checks.
