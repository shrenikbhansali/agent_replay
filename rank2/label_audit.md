# Independent audit of joint label design

I found no substantive failure in the sharp envelope, signed concentration, chaining, adaptive lower bound or MSE sandwiches in [the note](label_theory.md), under the model stated below. This audit adds two stronger results. The first is a joint label bound for **all panel sizes and judge counts**. The second narrows the finite biased-MSE sandwich to $\Gamma_*/23\le\mathcal R_b\le\Gamma_*/2$. Both are new arguments here. I have not checked their novelty against external work.

## Scope and small fixes

* Segment weights are nonnegative and sum to one across segments. The joint guarantee is conditional on the rankings and a fixed bounded grade vector. Each label query reveals one coordinate exactly. Duplicate queries reveal no extra information. The worst-case probability runs over the acquisition coins. The lower bounds use product priors to prove existence of bad **fixed** vectors.
* If the usable support is empty, return zero without sampling. Define $0/0=0$ for zero-support range ratios. Read at most $b$ slots, or pad a completed census if exactly $b$ reads are required and $b$ does not exceed the total slot count. State that $b$ is an integer in the MSE section.
* The signed interval needs the specified pivotal design or a separate proof of the requisite moment bound. Marginals and a fixed count alone do not suffice. For example choose one of two disjoint halves of 100 slots uniformly. Take $p_i=1/2$, $z_i=+1$ on the first half and $-1$ on the second. The absolute centered statistic is always 50, exceeding $2\sqrt{25\log40}+2\log(40)/3$ with probability one. I would specify pivotal rounding alongside “every fixed choice of inclusion probabilities” to exclude this sampling rule.
* “The lower bound requires all contrasts” overstates what the proof uses. A small prescribed subfamily suffices, as shown below. The objective is simultaneous numerical estimation. A tight winner-only lower bound would require a different argument.
* Use $\max_a \mathbb E[(\widehat f_a-f_a)^2]$ to keep the order of operations unmistakable. The MSE lower bounds need the whole unknown cube. They do not automatically apply if graders are constrained to known totals, paired complements or a finite menu of possible vectors. The joint lower bound independently allows balanced binary lists.
* For normalization in the two-anchor proof, explicitly exclude zero-weight segments or absorb their weight into $d$. Choose the sign pivot on the **positive support of $Q_r$** after truncation. A later theoretical sign change can lie beyond it.

## Stronger joint theorem for finite panels

Let $N\ge1$, $T,J\ge2$ be integers. Use equally weighted segments, one grade per segment–candidate slot, arbitrary grades in $[0,1]$, uniform random tie resolution and the note's fixed rankings. Write $\mathcal B$ for the least hard cap on distinct reads that suffices in the worst case over all rankings and grades for simultaneous absolute error $\delta$ over all pairwise contrasts and all $K=2,\ldots,T$, with failure probability at most $\alpha$. Let $0<\delta\le1/32$, $0<\alpha\le.05$, and use natural logs except where indicated. Define
\[
 M=\min(J,T),\qquad q_0=\log(J/\alpha),\qquad D_0=q_0/\delta^2,
\]
\[
 U=1+\log^+\!\left[\frac{T}{M}\min\!\left(1,\frac{N}{D_0}\right)\right],
 \qquad q=\log(JU/\alpha),\qquad D=q/\delta^2 .
\]
Then with absolute implicit constants,
\[
 \boxed{\displaystyle
 \mathcal B\asymp\min\{NT,\ MUD\}.}
\]
The lower bounds allow adaptive randomized algorithms and strict rankings, with exactly $T/2$ passes in every segment for even $T$. The upper bound uses one nonadaptive fixed-size design. There are no independence assumptions on the actual grades.

For $J\le T$ and $N\ge D_0$, $MU\asymp J\log(1+T/J)$ and this recovers the note's rate up to the census. For $J>T$ the answer is $\Theta(T\min(N,\delta^{-2}\log(J/\alpha)))$. With few segments and many candidates, a census cap alone misses a further reduction in the number of scales. For example take $J,\alpha,N$ fixed, $\delta\downarrow0$, and $T$ of order $\delta^{-2}\log(1/\delta)$. Then $U$ is of order $\log\log(1/\delta)$.

### Upper bound with the original clipped envelope

For a slot $i$ let $t_{ji}$ be the last rank of its tie interval under judge $j$, and $t_i=\min_j t_{ji}$. For a contiguous tie $[a,t]$ denote the selection probability per tied slot by $P(k)$. Its peak is at most $\min(1/a,1/(t-a+1))\le2/t$ by the individual-rank bound and the unit total mass. Thus the note's envelope satisfies $e_i\le 2/(Nt_i)$.

Choose $D'=C D$ for a sufficiently large absolute constant $C\ge1$. Set the budget to $\lceil\sum_i\min\{1,D'e_i\}\rceil$. Use the original design $p_i=\min(1,c e_i)$ with $c\ge D'$ chosen to attain that integer count, followed by pivotal rounding. If all relevant slots are certain the result is exact. Within each segment, at most $Jh$ slots can have $t_i\le h$. Thus the ordered $t_i$ are at least $\max(1,i/M)$ for $1\le i\le T$. The number read is at most
\[
 \left\lceil N\sum_{i=1}^T\min\{1,2D'/(N\max(1,i/M))\}\right\rceil
 =O(\min\{NT,MUD\}).
\]
For $N\ge 2D'$ sum the harmonic tail beyond $M$. In this case $U=1+\log(T/M)$. For $N<2D'$ first cap the initial $2MD'/N$ slots and sum harmonically beyond that point. The log length of this tail is at most $U$. This scheme retains any savings due to cancellations in the particular rankings.

**Raw variation lemma.** One unscaled contrast $k\mapsto a_{k,i}$ has at most **two changes of direction**. On any increasing subpath, counting the initial jump from zero, its total variation is at most four times its peak absolute value on that subpath.

To see this, the two rank distributions differ by a vector $\beta_r$ with at most four jumps, being the difference of two uniforms on contiguous intervals. Suppress slot and judge indices. Summation by parts gives
\[
 N a_k=\beta_1+\sum_{h=1}^{T-1}(\beta_{h+1}-\beta_h)
       \binom{T-h}k/\binom Tk,
\]
\[
 N(T-k)\binom Tk(a_{k+1}-a_k)
    =\sum_{h=1}^{T-1}h(\beta_h-\beta_{h+1})\binom{T-h}k .
\]
A nonempty combination $P(k)=\sum_{j=1}^d c_j\binom{n_j}k$ with distinct $n_1<\cdots<n_d$ has at most $d-1$ sign changes ignoring zeros. Indeed, drop the zero tail after $n_d$ and divide by $\binom{n_d}k$. Taking a forward difference removes its last term and leaves a positive factor $1/[(n_d-k)\binom{n_d}k]$ times $\sum_{j<d}(n_j-n_d)c_j\binom{n_j}k$. Any $s\ge1$ sign changes before differencing require at least $s-1$ sign changes after differencing, by taking one signed step between each successive pair of opposite-sign values. Induction from a single term proves the assertion. If $P(0)=0$ and $P$ is nonzero one gets the stronger bound $d-2$, since the first difference also has a signed step from the initial zero to the first nonzero value, preserving all the original sign changes at this first stage.

In the displayed derivative $d\le4-\mathbf1_{\{\beta_1\ne0\}}-\mathbf1_{\{\beta_T\ne0\}}$, since each nonzero endpoint requires some interval to touch that end. Also $P(0)=\sum_h h(\beta_h-\beta_{h+1})=-T\beta_T$, using $\sum_r\beta_r=0$. Thus whether $\beta_T$ is zero or nonzero there are at most $2-\mathbf1_{\{\beta_1\ne0\}}$ changes of direction on $k=1,\ldots,T$. The constant case is immediate. Two changes really occur at $T=7$ for intervals $[2,5]$ and $[3,3]$.

Selecting a subsequence cannot add changes of direction, since each nonzero increment has some same-sign step in its original stretch. Start the subpath at $a_1=0$. When $\beta_1=0$ append $a_T=0$ as well. The resulting at most three monotone stretches cost at most four times the peak, since the two endpoint stretches each cost at most the peak. When $\beta_1\ne0$ there are at most two stretches starting from zero, costing at most three times the peak. This proves the raw variation bound without using the normalized two-anchor property.

**Grouping.** Put $h=\lfloor D'/N\rfloor$ and $k_*=\max(2,\lceil(T+1)/(h+1)\rceil)$. Use dyadic groups below $k_*$ and **one** group from $k_*$ through $T$ if nonempty. Fix a judge pair. In each group let $V_i^a$ be the total variation of its coefficient starting from zero, including the $1/N$ weight. Then
\[
 \sum_{i:\,0<p_i<1} V_i^a\le16.
\]

* In a dyadic group starting at $s$, $w_{kr}\le2w_{sr}$ and unimodality bounds variation by $4w_{sr}$. Tie averaging and summing preserve the bound, giving at most eight across two judges after averaging the segments.
* In the final group, at most $2Nh$ slots have either of **these two judges'** end ranks at most $h$. Each uncertain one has $e_i<1/D'$, so the raw variation lemma bounds their combined contribution by $8Nh/D'\le8$.
* For remaining slots both end ranks exceed $h$. At most one tie per judge per segment crosses $h$. Its total variation summed over its slots before segment weighting is at most two, since its total selection probability is the difference of two nondecreasing probabilities of hitting a leading prefix. For all remaining ranks $r>h$, $w_{kr}$ decreases weakly for $k\ge k_*$ by the consecutive ratio. Their combined variation from zero is at most $2\sum_r w_{k_*r}=2$, also after tie averaging. Thus these remaining slots give at most eight across two judges. When $h=0$ the final group is empty.

For each group take the unscaled path $z_i(k)=x_i a_{k,i}/p_i$ on uncertain slots. Its individual variations $V_i$ and total weighted variation obey
\[
 \max_i V_i\le2/D',\qquad
 \sum_i p_i(1-p_i)V_i\le8 .
\]
The first inequality uses $V_i^a\le4e_i$ and $p_i\ge D'e_i$. The second follows from the group sum and $|x_i|\le1/2$. These are precisely the inputs to the note's path proof with $H=2/D'$ and $M_{\rm path}\le8$. The maximum increment in a path starting at zero is bounded by $H$ here, so using its looser $2H$ and $5H$ bounds is safe.

There are $O(1+\log(1+T\min(1,N/D')))$ groups per pair, hence $O(U+\log M)$ per pair. The logarithm of eight times the total group count divided by $\alpha$ is $O(q)$. The signed path bound and a union over groups give simultaneous error $O(\sqrt{q/D'}+q/D')\le\delta$ for large enough $C$. This proof handles ties, including a tie that covers the whole candidate list.

### Lower bound for $J\le T$ using disjoint pairs of judges

Let $m=\lfloor J/2\rfloor$, $B=\lfloor T/(2m)\rfloor$. Then $m\ge J/3$, $T/(2J)\le B\le3T/(2J)$, and $mB\ge T/4$. Assign each of $m$ judge pairs a private set of $B$ disjoint candidate pairs per segment. Within that set one judge places the two candidates of pair $h$ at ranks $h,T+1-h$, and the other swaps them. All other ranks are identical between the two judges. Fill leftover positions arbitrarily, allocating opposite grades in pairs to maintain balance when $T$ is even. Extra judges can duplicate one of these orders. Rankings are strict and fixed in advance.

Within a candidate pair use complementary binary grades, with signed difference $Z_{ghr}\in\{-1,1\}$ for judge pair $g$, position $h$, segment $r$. Seeing either grade reveals a single sign. The contrast is exactly
\[
 f_{gk}=\sum_{r=1}^N\sum_{h=1}^B \frac{c_{kh}}N Z_{ghr},
 \qquad c_{kh}=w_{kh}-w_{k,T+1-h}\ge0,\qquad \sum_h c_{kh}\le1 .
\]
For $1\le b\le B$, use $k(b)=\min(T,\lceil3T/b\rceil)$. Each coefficient $c_{kh}/N\le4/(Nb)$. The top $b$ ranks receive mass at least $1-\exp(-3)$, including certainty when $k=T$. For $b=B$ the total contrast coefficient is therefore at least $1-2\exp(-3)>.90$. On a geometric hierarchy ending at $b$, the probability of the designated ranks $(b/32,b]$ is above $5/6$ by the note's calculation. For the first block use all ranks $[1,b]$.

Give independent hidden signs to these blocks and, conditional on them, use independent bits with signed mean $\mu\theta$ in each block, other bits fair. Here $0<\mu\le1/2$ and the block boundaries are fixed before any queries. At the designated budget the conditional expected contrast has the sign of its block with magnitude at least $2\mu/3$. Indeed the top designated block has mass above $5/6$ and the entire remaining mass, including the mirrored bottom, can oppose it. The sum of squared coefficients is at most $4/(Nb)$. Weighted Hoeffding therefore gives
\[
 \Pr\{|f_{gk}-\mathbb E[f_{gk}\mid\theta]|>\mu/4\mid\theta\}
 \le 2\exp(-\mu^2 Nb/128).
\]
If $\mu\ge8\delta$ and the sum of these failure bounds is at most $\alpha/4$, uniform estimation to $\delta$ would recover every hidden sign with failure at most $5\alpha/4$. The adaptive sign argument in the note then forces $\Omega(R\log(R/\alpha)/\mu^2)$ reads for $R$ signs, with its Bernoulli offset $a=\mu/2$. Repeated or complementary reads contribute no new likelihood factor.

**Many scales, $U\ge16$.** Use $\mu=8\delta$, $b_1=\lceil64D/N\rceil$, and successive multiples by 32 through $B$. Indeed
\[
 \frac{e^{U-1}}{130(1+\log U/q_0)}
 \le \frac{B}{b_1}\le \tfrac32 e^{U-1}.
\]
The left bound uses $b_1\le65\max(1,D/N)$ and $D/D_0=1+\log U/q_0$. Its logarithm is at least $U/2$ for $U\ge16$ and $q_0\ge\log40$. Thus $L=1+\lfloor\log_{32}(B/b_1)\rfloor$ lies between $U/(2\log32)$ and $U$. With $R=mL$ we have $R\asymp JU$ and $\log(R/\alpha)\asymp q$. The concentration failure is at most $2R\exp(-32q)\le\alpha/4$. This gives $\Omega(JUD)$.

**Few scales, $U<16$.** It suffices to prove $\Omega(m\min\{n,\delta^{-2}q_1\})$ for $n=NB$ and $q_1=\log(m/\alpha)$, since $UD\asymp D_0$, $mB\asymp T$ and $q_1\asymp q_0$. Use just $k(B)$.

1. If $n\ge4096q_1$, use $\mu=\max(8\delta,\sqrt{256q_1/n})\le1/4$. The total concentration failure is at most $2m\exp(-2q_1)\le\alpha/4$. The sign bound with $R=m$ gives the claimed minimum.
2. Otherwise take $s=\min(n,\lfloor q_1/2\rfloor)\ge1$, so $s\asymp n$ in this regime. In each judge pair repeat $s$ independent fair signs across its $n$ physical pairs. Partition the nonnegative weights $c_{kh}/N$ greedily into $s$ bins by putting each next weight into a currently lightest bin. The resulting bin masses are at most $1/s+4/n\le5/s$ and total more than $.90$. Use one shared sign per bin. Reveal even the partition to the algorithm.

   Under a cap $ms/40$, at least $m/2$ judge pairs have at most $s/20$ revealed signs each. Each such contrast retains unknown mass greater than $.65$. Given any transcript including the algorithm's coins, the unread signs are still independent fair bits. All-plus and all-minus unread assignments differ by more than $2\delta$, and each has conditional probability at least $2^{-s}$. The conditional joint failure probability is at least
   \[
    1-\exp(-m2^{-s}/2)\ \ge\ 1-\exp(-\sqrt{m\alpha}/2)
    \ \ge\ \sqrt\alpha/4\ >\alpha .
   \]
   Here $s\le q_1/2$ and $\alpha\le.05$. This proves the required census-order lower bound.

### More judges than candidates

When $J>T$ the $T$-judge result already forces $\Omega(T\min(N,\delta^{-2}\log(T/\alpha)))$. It remains to capture the additional $\log(J/T)$. Let $m=\lfloor T/2\rfloor$ and $\ell=\min(N,\lfloor\log_2(J/m)\rfloor)\ge1$. Partition segments into $\ell$ groups of sizes $N_g$ differing by at most one. For each candidate pair $t\le m$ and each $y\in\{-1,1\}^{\ell}$ use a judge whose top slot is the member of pair $t$ specified by $y_g$ on group $g$. Fill the remaining ranks strictly in any order. This uses at most $J$ judges. The two members have complementary grades of signed difference $Z_{tr}$, so the contrast against the opposite pattern at $K=T$ equals
\[
 f_{ty}=N^{-1}\sum_g y_g\sum_{r\in g} Z_{tr}.
\]

Let $\theta_{tg}$ be $m\ell$ independent fair signs. For $N\ge1024\ell$ take conditionally independent $Z_{tr}$ of mean $\mu\theta_{tg}$ with $\mu=\max(16\delta,16\sqrt{\ell/N})\le1/2$. For $N<1024\ell$ use deterministic $Z_{tr}=\theta_{tg}$, $\mu=1$. In the noisy case
\[
 \mathbb E\max_y |f_{ty}-\mathbb E[f_{ty}\mid\theta]|
 \le N^{-1}\sum_g\sqrt{N_g}\le\sqrt{\ell/N}
\]
by the triangle inequality and conditional variances. The deterministic case has zero deviation.

Decode each sign vector by maximizing the estimated contrast over $y$. Each Hamming error costs at least $2\mu\lfloor N/\ell\rfloor/N\ge\mu/\ell$ in conditional expected contrast. On success the conditional regret of the decoded vector is at most $2\delta$ plus twice the displayed maximum deviation. On failure bound the Hamming fraction by one. The expected Hamming error fraction is at most $\alpha+2\delta/\mu+2\sqrt{\ell/N}/\mu\le .30$ in the noisy case and at most $\alpha+2\delta\le.30$ in the deterministic case.

The transcript therefore has mutual information at least $m\ell[\log2-h_2(.30)]$ with the signs, where $h_2$ denotes binary entropy in nats. This follows by bounding the entropy of the error vector by the sum of its bit entropies and applying concavity. Each new read gives at most $\mu^2$ nats by bounding the conditional information by divergence to a fair sign, itself bounded by the chi-squared divergence $\mu^2$. Reading a known counterpart gives zero. The same bound holds in the deterministic case by $\log2\le1$. The chain rule applies to adaptive choices after conditioning on the independent coins. Hence the cost is $\Omega(m\ell/\mu^2)$, giving $\Omega(T\min(N,\delta^{-2}\log(J/T)))$ in both cases. Taking the larger of this and the $T$-judge obstruction proves the full lower bound.

## Finite biased MSE with a smaller constant

Use the notation $W_a,C_a,\Gamma_*,\mathcal R_b$ of the note. For any finite coefficient matrix and the full cube of grades, I get
\[
 \boxed{\displaystyle
 \frac{\Gamma_*}{4+(2\sqrt{\mathrm e}+1)^2}
 \le \mathcal R_b\le \frac{\Gamma_*}{2}.}
\]
The lower denominator is below 23. This concerns worst coordinate MSE with the maximum outside the expectation.

**Upper bound.** Use the same clipped linear estimate. For $0<p<1$, Cauchy gives
\[
 p(1-p)(a+d/p)^2\le (1-p)a^2+d^2/p .
\]
The right side minus the left side is $((1-p)a-d)^2$. The covariance bound therefore gives variance at most $(W_a+\sum d_i^2/p_i)/2$. Squared bias costs at most one fourth of the squared residual norm. Omitted and certainty slots obey the same bound by direct inspection. Optimize the sum as in the note.

**Lower bound.** Fix any adaptive procedure of maximal risk $r$, padded to exactly $b$ distinct reads. Under the fair independent sign prior $Y_i=2x_i$, put $p_i=\mathbb E_0 I_i$ and include all independent algorithm coins in the transcript. Unread signs remain independent given the transcript. Expected posterior variance gives $W_a\le4r$ for every row simultaneously.

Fix a row with $C_a>0$. Put $v_i=(1-p_i)|a_i|$ and take the clipping threshold $\tau$ in the note. Define $u_i=\min(1,v_i/(p_i\tau))$ for $p_i>0$ and $u_i=1$ on omitted positive $v_i$, zero on the remaining omitted slots. Write
\[
 B=\sum_i p_i u_i^2,\qquad
 S=\sum_i(1-I_i)|a_i|u_i,\qquad A=\mathbb E_0 S=\sum_i v_i u_i .
\]
The clipped magnitude is $p_i\tau u_i$ and the nonzero residuals lie on $u_i=1$. Their sum is $\tau$. Thus $A=\tau(1+B)$ and $C_a=\tau^2(1+B)=A^2/(1+B)$. This identity removes the need for a norm duality argument.

Take $c=1/\sqrt{1+B}$ and two product priors on the signs with means $\pm c\operatorname{sign}(a_i)u_i$. Their transcript likelihoods relative to the fair prior are
\[
 L_\pm=\prod_{i:I_i=1}(1\pm c\operatorname{sign}(a_i)u_iY_i),
 \qquad Z=\sqrt{L_+ L_-}=\prod_{i:I_i=1}\sqrt{1-c^2u_i^2}.
\]
Query decisions conditional on past observations and coins carry no likelihood factor. The two posterior means of the realized target differ by $c S$, since read signs contribute identically. For either prior the estimator's mean squared distance from its posterior mean is at most $r$. Multiply the posterior difference by $Z$, integrate under the fair prior and apply the triangle inequality through the estimator. Cauchy–Schwarz and $\mathbb E_0 L_\pm=1$ give
\[
 c\,\mathbb E_0[ZS]\le2\sqrt r .
\]

For $B>0$ and each $p_i<1$, use $\log(1-c^2u_j^2)\ge u_j^2\log(1-c^2)$ and conditional Jensen. Since $\mathbb E_0[\sum I_j u_j^2\mid I_i=0]\le B/(1-p_i)$,
\[
 \mathbb E_0[Z\mid I_i=0]
 \ge \exp\!\left[-\frac{B\log(1+1/B)}{2(1-p_i)}\right]
 \ge \mathrm e^{-1/2}\exp\!\left[-\frac{p_i}{2(1-p_i)}\right].
\]
The same last bound holds when $B=0$, since $Z=1$ almost surely. In that case the alternative priors only change coordinates that are never read and the transcript laws coincide. The inequality $(1-\exp(-x))^2\le x/2$ for $x\ge0$ follows by differentiating the left side. Summing the preceding bound with weights $v_i u_i$ and applying Cauchy–Schwarz gives
\[
 \mathbb E_0[ZS]\ge\mathrm e^{-1/2}\left[
 A-\frac12\sum_i |a_i|u_i\sqrt{p_i(1-p_i)}\right]
 \ge\mathrm e^{-1/2}(A-\sqrt{BW_a}/2).
\]
Combining the inequalities gives
\[
 \sqrt{C_a}=cA\le2\sqrt{\mathrm e\,r}+c\sqrt{BW_a}/2
 \le(2\sqrt{\mathrm e}+1)\sqrt r .
\]
Every row uses the same fair-prior $p$. Zero $C_a$ needs only the posterior variance bound. Optimize over algorithms to obtain the result.

## Checks on the original derivations

### Variation and support

For uniform distributions on contiguous rank intervals, endpoints ordered in the same direction imply stochastic ordering by the common quantile coupling. If one interval is nested, the CDF difference has a monotone central stretch between opposite weak signs. On the positive support of $Q_k$, its multiplier for the next budget is nonnegative and decreasing in rank. A sequence oriented positive then negative with nonnegative weighted sum retains a nonnegative sum after applying such a multiplier. This works also for $(h-1)d_h$. The difference formula in the note therefore establishes the one-turn property including trailing zeros. The proof assumes one contiguous tie interval per grade per judge.

There is a slightly sharper two-anchor bound. With the original $C=(k-r)/(s-r)$, $u=Q_s/Q_r$ and $z=Q_k/Q_r$,
\[
 |f(k)|\le C|f(s)|+(C-1)|f(r)|.
\]
On the positive support of $Q_r$, the sequence $Cu-z$ decreases from $C-1$ and is nonnegative. With the input oriented positive first and a pivot $h_*$ at the sign change on that support, the same comparison gives
\[
 f(k)\le C f(s)-(Cu_*-z_*)f(r).
\]
Also $z/u=Q_k/Q_s$ decreases on $u>0$, hence $f(k)\ge (z_*/u_*)f(s)$ with the ratio taken as zero if $u_*=0$. The upper line controls positive $f(k)$, the lower controls negative $f(k)$ since $0\le z_*/u_*\le1$. No issue arises for $k=s$. This improves the coefficient on the earlier anchor and implies exact support at the two anchors.

### Envelope

Convexity permits simultaneous random tie refinements followed by Jensen. The likelihood-ratio proof of uncrossing is correct with the zero tails retained. For a nonempty middle, its maximizing mass is positive since $k=2$ has positive adjacent differences. The chosen comparison point can be taken with positive middle-maximizer mass. The right or left tail comparison then propagates by the consecutive ratio, including points where both masses vanish. When the middle is empty, each side separately dominates its part of the outer maximum. Swapping inverted maxima preserves admissible endpoint pairs. Intermediate sorted arrays need only satisfy the rank multiplicity inequalities, since an upper bound does not require all intermediate arrays to arise from rankings.

The simultaneous first-$T$ and last-$T$ copy assignment works at $J=2$ and when $J$ does not divide $T$. The copies left between them lie above the greatest minimum and below the smallest maximum, allowing equality at either boundary. The regular bipartite multigraph argument is valid even with parallel edges. For the harmonic asymptote the sign of $w_{k+1,r}-w_{kr}$ on positive support is determined by $T+1-(k+1)r$, giving the stated peak, possibly tied. On $R\le r\le (T/J)/R$ the log of the product at that peak is $-1+O(1/R)$ uniformly and $rk/T=1+O(1/R)$. The total endpoint subtraction is at most two. These facts justify the $\mathrm e^{-1}$ constant.

### Signed tails and chaining

The one-sign product is concave at each pivotal move conditional on the whole history, including a randomized choice of the next pair made before its endpoint draw. The iteration yields the Bernoulli product bound even though indicators need not be independent. Cauchy–Schwarz on the two sign classes at doubled parameter yields exactly $t^2V/(1-2|t|H/3)$ in the centered log-mgf bound. To see the linear tail constant, use $t=\sqrt u/(\sqrt V+(2H/3)\sqrt u)$ on the positive tail. Reflect for the negative tail and handle $V=0$ directly. With $|x_i|\le1/2$ the displayed simultaneous interval follows. One opposite-sign pair at $p_1=p_2=1/2$ shows the variance factor two is necessary in general.

In the scaled dyadic path, the largest inverse scale is $(2s-1)(2s-2)/(s(s-1))=4-2/s<4$. The initial jump costs at most $h_i$ and two monotone pieces cost at most $4h_i$. The weighted variation bound is $(5/2)\cdot4=10$. The dyadic block failure sum is at most $2e^{-q}/(1-2e^{-2})$, and the extra $2e^{-q}$ for the within-piece maxima leaves room under $8e^{-q}$. For one piece the identity
\[
 |I_i-p_i|=2p_i(1-p_i)+(1-2p_i)(I_i-p_i)
\]
shows why the centered absolute increments still satisfy the signed inequality. The path depends only on deterministic grades and known probabilities in the proof. The implementation does not require the unread grades to define its sample. Zero paths should be returned as exact, avoiding a division by zero in the piece count. I found no missing $\log T$ or $\log b$ factor.

### Adaptive lower bound

Conditional on signs, novel informative bits have known conditional means and bounded conditional variance. Previously seen counterparts must be excluded. Posterior factorization follows by multiplying only novel likelihoods. For the original threshold $b\le10^{-4}R\log(R/\alpha)/a^2$ and $y=\log(R/\alpha)\ge\log20$,
\[
 24a^2 b/R+12a\sqrt{b/R}
 \le .0024y+.12\sqrt y < y/8 .
\]
The average log-odds event has probability at least $1/2$ by Markov. The final error bound follows from $1-e^{-x}\ge x/2$ on $[0,1]$ with $x=\alpha^{1/8}/2$. The comparison $\alpha^{1/8}/8>5\alpha/4$ holds even at $\alpha=.05$. Pairing opposite candidate labels within each segment preserves balance without giving extra information when both grades are read. In the original construction require **all distinct pairs, within as well as across segments**, to use conditionally independent bits. Independence of entire segments alone would be insufficient for the posterior product.

### Finite MSE

The orthogonality lower bound for unbiased estimators is sound. For an ordered pair of observed coordinates, condition just before the later reveal, when that sign is still independent of the history. Conditioning instead on the final set of queried coordinates would be unsafe. With $a=(1,-1)$ and one read, conditional estimator offsets average out under opposite endpoint inputs and internal noise can only increase variance. The stated factor two against the lower program is attained. Dual optimization needs positive trial probabilities on the relevant slot support for a finite unbiased upper bound.

For the clipped program the derivative identity follows by fixing $d_i=(1-p_i)a_i$ on a fully corrected coordinate or $|d_i|=p_i\tau$ on a clipped one and applying the envelope derivative. These give $-|a_i|^2/p_i^2$ and $-(|a_i|+\tau)^2$, respectively, agreeing on the boundary. The sum of the $b$ smallest gradient components does minimize the tangent plane over the fixed-size allocation polytope. The original sparse/dense constants are conservative but valid, with $4+(2\sqrt3+40/3)^2<300$.

## Reproduction

Run `python3 -B -m unittest rank2.test_label_audit -v`. These are synthetic checks of the new inequalities and constructions. They do not measure performance on any archived labels.
