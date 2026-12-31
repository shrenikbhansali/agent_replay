# When choosing a judge needs fewer labels than estimating every contrast

**Answer.** Adaptivity can save a factor of order $\log J$ when many judges compete. A label set fixed before observing grades has the same worst-case order for both tasks. At small tolerances relative to the number of judges, even adaptive decisions can require the full contrast-estimation order. The distinction is between joint guarantees over all budgets and a guarantee at one known budget.

## Experiment and result

Take $N$ equally weighted segments, $T$ candidate systems on each, and $2\le J\le T$ judges. All scores and system identities are known. A query reveals one fixed grade in $[0,1]$ on a segment–system slot. The same label can serve all judges and budgets. The cap counts distinct queried slots in the worst case. The uniform subset, frozen ranking and uniform score-tie conventions are as in [the fixed-label note](label_theory.md). Let $F_j(k)$ be the exact empirical mean utility at $k$, integrating subset and tie randomness.

Choose $\widehat j(k)$ for all integer $2\le k\le T$. Require

$$
 \Pr\{\max_k[\max_j F_j(k)-F_{\widehat j(k)}(k)]\le\delta\}\ge1-\alpha .
$$

The probability covers the procedure's randomness. The guarantee must hold for every score array and fixed grade vector. A randomized nonadaptive design may use all scores but chooses its query set independently of grades. An adaptive design can condition on past reads. The contrast task requires simultaneous absolute error at most $\delta$ for all $F_j(k)-F_l(k)$ instead. Counts below denote the least cap sufficient in this worst case, allowing arbitrary estimation and decision rules.

**Theorem.** Suppose $0<\delta\le1/128$ and $0<\alpha\le.05$. For a parameter $D\in[1,J]$ put

$$
 X=T/J,\qquad t_0=\delta^{-2}\log(D/\alpha),\qquad
 L=1+\log_+\min\{X,NX/t_0\},\qquad
 t=\delta^{-2}\log(DL/\alpha)
$$

with $\log_+ x=\max(0,\log x)$. Define $\mathcal B(D)=\min\{NT,JLt\}$. Then up to universal multiplicative constants,

| Goal | Acquisition | Hard cap |
|---|---|---|
| Simultaneous regret | Adaptive | $\mathcal B(\min(J,\delta^{-1/2}))$ |
| Simultaneous regret | Nonadaptive | $\mathcal B(J)$ |
| Simultaneous contrasts | Adaptive or nonadaptive | $\mathcal B(J)$ |

The finite lower proof uses uniform ties and bounded real grades. With $N\ge C\delta^{-2}\log(J(1+\log X)/\alpha)$ for a sufficiently large universal constant, all these orders also hold for strict scores and binary grades. In this regime set $L=1+\log X$ in every expression. At fixed $\delta,\alpha$ and $J=T\to\infty$ with sufficiently many segments, adaptive decision requires order $T$ labels, while the other two costs have order $T\log T$. At fixed $J$ all three orders agree. The constants are conservative and do not determine the empirical best policy for a given score array.

**Main idea.** At one scale, a judge can be screened using a label sample shared by many contenders. It is enough to retain a short list for each plausible deployment budget. Then acquire targeted labels to finish each competition. A lower construction gives different competitors unique opportunities on different parts of the curve. Their baseline utilities are quadratic functions of a location parameter. The moving center of this quadratic sweeps the same interval repeatedly across the log budget axis.

## Upper bounds

The full census is always available. We give a second construction of cost $O(JLt)$. Within each stage we may draw slots independently with replacement and read a human grade only on first use. Conditional on the history the grades remain fixed. Fresh random indices give independent Monte Carlo draws, even if some values are cached. Thus a deterministic bound on draws is a hard cap on new labels. Unused capacity need not be spent.

### Removing expensive high ranks

For a slot at rank $r$ the probability of winning a $k$-subset is
$w_{kr}=\binom{T-r}{k-1}/\binom Tk$. Inside a tie block use the average of these weights. Include the segment factor $1/N$ in the resulting probabilities $P_{jki}$. For any group of budgets $\mathcal K$ and remaining unknown slots $U$, define

$$
 R=\sum_{i\in U}\max_{j,k\in\mathcal K}P_{jki},\qquad
 R_j=\sum_{i\in U}\max_{k\in\mathcal K}P_{jki}.
$$

If $N\ge t$, start with no acquired grades and use all dyadic groups $s\le k<2s$, $s=2,4,\ldots$. Otherwise let $q=\lceil t/N\rceil$. If $q\ge X/2$ a census costs at most $4Jt$, since $q\le 2t/N$. In the remaining case, buy each judge's complete score blocks ending by rank $q$ on every segment, taking their union. This costs at most $NJq\le 2Jt$. Leave a block crossing the cutoff unread unless bought for some other judge. Use a single upper group $k\ge\lceil T/q\rceil$. Below it use dyadic groups truncated at that cutoff.

* In a dyadic group let $w=\min(J,s)$. Then $R_j\le2$ and $R\le 2w$. Indeed $w_{kr}/k$ decreases with $k$ and $w_{kr}\le k/T$. Both inequalities survive averaging inside ties.
* In the upper group take $w=J$. Then again $R_j\le2$ and $R\le2w$. For one judge on one segment, a possible crossing tie block contributes at most one to the sum of maxima before segment weighting. All later ranks exceed $q$, and $w_{kr}$ there decreases for $k\ge\lceil T/q\rceil$ by the consecutive ratio in $k$. Their combined contribution is at most one.

Write $W=\sum_{\mathcal K}w$. The groups with $s<J$ cost a geometric sum $O(J)$. There are $O(L)$ remaining groups since $q\ge t_0/N$ when used and $L=1+\log X$ when $N\ge t$. Thus $W=O(JL)$. Also $\sum_{\mathcal K}w\log(J/w)=O(J)$. Each group can sample from the proposal
$\pi_i=\max_{j,k\in\mathcal K} P_{jki}/R$ on $U$. Zero exposure needs no sample. Known contributions are added exactly.

### Nonadaptive simultaneous contrasts

For one batch of $n$ independent proposal draws, estimate each unknown contribution by the sample mean of $P_{jki}y_i/\pi_i$. For a fixed judge its mean squared maximum error over the group is at most $Cw/n$. Here is a direct maximal argument, including for the upper group.

For each slot $P_{jki}$ is unimodal in $k$. For a score block $[a,b]$ its mass is the difference of two survival probabilities $S_k(a-1)-S_k(b)$, with $S_k(h)=\binom{T-h}k/\binom Tk$. The consecutive change has the sign of $bS_k(b)-(a-1)S_k(a-1)$, which can change from positive to negative only, by the decreasing ratio. Therefore a sampled slot's nonnegative curve, divided by its group maximum, is the expectation of an interval indicator obtained by thresholding with one uniform draw.

Subtract an independent copy of the batch by Jensen's inequality and symmetrize with independent fair signs. By the squared triangle inequality it suffices, at cost a factor four, to bound a signed sum on one batch. Replace each normalized curve by a random interval via Jensen. Conditional on those intervals the signed sum at every $k$ is a difference of two partial sums in the sorted orders of left and right endpoints. For weights $h_i=\max_{k\in\mathcal K}P_{jki}y_i/\pi_i$, counted separately for repeated draws, the $L^2$ maximal inequality for independent signed partial sums gives a bound $16\sum h_i^2$ on the expected squared maximum. One draw has $E h_i^2\le R R_j\le4w$. Divide by $n^2$ to obtain the claim.

Use independent batches of $Cw/\delta^2$ draws with a large enough constant that each judge's entire group curve is within $\delta/2$ with probability at least $3/4$. Coordinate medians of $O(\log(JG/\alpha))$ batches suffice by a binomial tail and a union bound, where $G$ is the number of groups. The number of groups is $O(\log J+L)$, so the total is $O(JL\delta^{-2}\log(JL/\alpha))$. This proves the upper bound for $D=J$. Comparing estimates within $\delta/2$ per judge also suffices for decisions.

### Adaptive simultaneous choices

Use the preceding construction if $J\le\delta^{-1/2}$. Otherwise $D=\delta^{-1/2}$. Assign each group failure budget $\alpha_s=\alpha w/W$. Use one integer representative per nonempty log cell of width $\delta/8$ in the group. Write $M$ for its number of representatives. Deployment curves are 1-Lipschitz in log budget by drawing the smaller subset inside the larger and coupling the tie order. The larger winner survives with probability equal to the ratio of sizes. Thus a $3\delta/4$-optimal choice at a representative is $\delta$-optimal throughout the cell.

**Screen.** Retain the top $h=\max(1,\lfloor w/M\rfloor)$ judges at each representative by shared proposal estimates. Each draw for any judge and representative lies in $[0,2w]$ with mean at most one and second moment at most $2w$. By Bernstein's inequality $Cw\delta^{-2}\log(8MJ/(\alpha_s h))$ draws suffice for the probability of error above $\delta/8$ at a single judge and representative to be at most $\eta=\alpha_s h/(8MJ)$. For a given representative, with failure probability at most $\eta+J\eta/h$, the true best is estimated accurately and fewer than $h$ estimates are inaccurate. This uses Markov's inequality and does not require independence across judges. Even if the best was discarded, at least one retained judge is accurate and outranks its estimate, so the short list contains a $\delta/4$-optimal choice. A union bound across the representatives costs at most $\alpha_s/4$.

**Finish.** If $h=1$ stop for this group. Otherwise on each short list use median elimination with error $\delta/2$ and failure $\alpha_s/(2M)$. A draw for a specific judge and budget samples directly from its $P_{jki}$ and returns the cached or newly queried grade. For completeness, in round $r=0,1,\ldots$ retain the better rounded-up half by fresh estimates each accurate within $\epsilon_r=(\delta/16)(3/4)^r$ except with probability $\eta_r/3$, where $\eta_r=\alpha_s2^{-r}/(4M)$. The same best-arm and inaccurate-count argument loses at most $2\epsilon_r$ except with probability $\eta_r$. The losses and failures sum to the stated limits. Hoeffding's inequality gives total cost $O(h\delta^{-2}\log(M/\alpha_s))$ per list since $(4/3)^2/2<1$. Now $Mh\le w$ whenever this stage is necessary.

**Sum the costs.** Each group costs at most $Cw\delta^{-2}\log(CJM^2/(\alpha_s w))$. In a dyadic group $M\le C/\delta$. In the upper group $M\le C(1+\log q)/\delta$ and $q\le2t$. Thus $\log M=O(\log(DL/\alpha))$ in both cases. Substituting $\alpha_s=\alpha w/W$, the remaining logarithmic sum uses
$$
 \sum_{\mathcal K}w\log\frac{JW}{\alpha w^2}
 =W\log\frac{W}{J\alpha}+2\sum_{\mathcal K}w\log(J/w).
$$
This is $O(JL\log(L/\alpha))$. The procedure therefore respects the claimed worst-case cap.

**Elimination detail.** For a shortlist of $h\ge2$ and requested loss $\varepsilon$ with failure probability $\beta$, start at round $r=0$. Set $\varepsilon_r=(\varepsilon/4)(3/4)^r$ and $\beta_r=\beta/2^{r+1}$. Give each survivor $\lceil 2\varepsilon_r^{-2}\log(4/\beta_r)\rceil$ fresh draws from its winner distribution and retain the empirical top half rounded up. Conditional on the past, Hoeffding bounds the probability that the current best is underestimated by more than $\varepsilon_r/2$ by $\beta_r/4$. Markov bounds the probability that at least half the survivors are overestimated by more than $\varepsilon_r/2$ by $\beta_r/2$. Otherwise the retained set contains an arm within $\varepsilon_r$ of the current best. Sum the losses and failure probabilities over rounds. While active, round sizes are bounded by $2h/2^r$. The geometric factor $8/9$ in total draws makes the resulting cap $O(h\varepsilon^{-2}\log(1/\beta))$ for $\beta\le1/2$. A fresh draw means independent randomness to choose the slot. Reusing a cached grade of that slot preserves independence of draws for each fixed population.

## A shared family of hard rank profiles

Take $T\ge64$. Set $J'=\min(J,\lfloor T/32\rfloor)$ and $B=\lfloor T/J'\rfloor$. Then $2\le J'$, $J/64\le J'\le J$ and $X/2\le B\le64X$. Each active judge gets a disjoint private set of $B$ slots per segment. If a construction uses fewer than $J$ active judges, fill out the roster with duplicates and decode any duplicate as its original. Slots owned by nobody can receive grade $1/2$.

Use $D$ for the lower bound under consideration. Let
$$
 Q=32,\quad u=\min(\lfloor B/Q\rfloor,\lceil t/N\rceil),\quad
 r_\ell=u Q^{2\ell},\qquad c_\ell=Q r_\ell .
$$
Use $\ell=0,\ldots,L'-1$ up to the last $c_\ell\le B$, with $c_{-1}=0$. At scale $\ell$, split the ranks $W_\ell=(c_{\ell-1},c_\ell]$ into an early block $(c_{\ell-1},r_\ell]$ and a late block $(r_\ell,c_\ell]$. Each positive-length block contains at least $u$ ranks, hence at least $M=Nu\ge\min(t,NX/128)$ physical slots across segments. Also $L'\asymp L$. Indeed $B/u$ is within constant factors of $\max(1,\min(X,NX/t))$, and $L'$ is comparable to $1+\log(B/u)$. Replacing $t_0$ by $t$ reduces the positive logarithm by at most $\log(t/t_0)\le\log(1+\log L)$.

Each judge ranks its own private slots first and ties each early and late block separately. The remaining private ranks may form one more tie block. All foreign slots form a single bottom tie. Write $w_{kr}$ for the raw winner-rank mass (without $1/N$), $q=\binom{T-B}k/\binom Tk$ and
$$
 \phi_{kr}=w_{kr}-\frac q{T-B}\quad (r\le B),\qquad
 P_k=\sum_{r\le B}\phi_{kr}=1-\frac{qT}{T-B}.
$$
These effective weights are nonnegative since raw weights decrease with rank and $q/(T-B)$ is their average on the tail. With $\mu_{j,r}$ the empirical mean grade in the private block containing rank $r$ over all segments, utility equals
$$
 C_k+\sum_{r\le B}\phi_{kr}\mu_{j,r}.
$$
Here $C_k$ is $q/(T-B)$ times the sum of all slot grades divided by $N$. It cancels between judges, including when the grades of other private slots carry information.

Consider the integer range
$$
 I_\ell=[\lceil 3T/c_\ell\rceil,\ \min(T,\lceil 3T/r_\ell\rceil)] .
$$
We have $q\le e^{-3}$ and $P_k\ge1-2e^{-3}>.9$. The effective mass on $W_\ell$ exceeds $.79$ throughout. At the low endpoint the same holds on the late block alone and at the high endpoint on the early block alone. To see this, missing a prefix of $b$ ranks costs probability at most $\exp(-kb/T)$. Hitting an unwanted prefix of size $b/Q$ costs at most $kb/(TQ)$. For the endpoint assertions take $b=c_\ell,r_\ell$ respectively and use $kb/T\le3+B/T\le3.5$. If $k=T$ due to truncation with $r_\ell<3$, the first rank lies in the early block with certainty. For intermediate $k$, use the low endpoint for missing the entire scale prefix and the high endpoint for hitting the previous scale. Subtracting the foreign contribution loses at most $qB/(T-B)\le e^{-3}$. This leaves at least $1-3.5/32-2e^{-3}>.79$.

### Simultaneous decisions on the same scale

Use $D=\min(J,\delta^{-1/2})$. Put
$$
 d=1+\left\lfloor\min\left(\frac{J'-2}{32},\frac1{32\sqrt\delta}\right)\right\rfloor,
 \qquad m=\lfloor J'/d\rfloor-1 .
$$
Then $d\asymp D$, $1\le d\le J'/2$, $m\ge1$ and $dm\asymp J$. Form $d$ groups, each with one default and $m$ challengers. Label groups by $d$ locations $z$ equally spaced from $.25$ to $.75$ if $d>1$. Their separation $\Delta=1/(2(d-1))$ is at least $16/J'$ and $16\sqrt\delta$. For $d=1$ take $z=.5$.

Let $h_r$ indicate early membership at any scale. Define
$$
 H(k)=P_k^{-1}\sum_{r\le B}\phi_{kr} h_r .
$$
At the low endpoint of $I_\ell$ we have $H(k)\le .21$ and at the high endpoint $H(k)\ge .79$. Within this interval consecutive values differ by at most $5/(k+1)$. Indeed, adding the last element of a random permutation prefix changes the winning rank with probability $1/(k+1)$. This bounds the change of each raw event probability, including $q$. The changes of the numerator and denominator are each at most $2/(k+1)$, and $P_k>.9$. Since $k\ge3T/B\ge3J'$, every location has a representative integer $k_{\ell,z}$ with $|H(k_{\ell,z})-z|\le\Delta/8$. This argument needs only the endpoint and step bounds. A single location can use any $k$ in the interval.

For each judge of group $z$, start with private block means
$$
 v_{z,r}=\frac12+\frac{2zh_r-z^2}{8}.
$$
They lie in $[.429,.618]$. Baseline utility up to a common offset is $P_k[1/2+(2zH(k)-z^2)/8]$. Completing the square shows that at $k_{\ell,z}$ the baseline gap to any other location is at least $P_k(3/4)\Delta^2/8\ge21.6\delta$. The construction makes the best location vary with $k$ even within one geometric range.

There are $G=dL'$ independent tasks indexed by $g=(\ell,z)$. For each, put mass $1/2$ on state $0$ and $1/(2m)$ on each state $\nu=1,\ldots,m$. Set $a=8\delta\le1/16$. In both blocks of this scale add $a$ to the default's means. Add $2a$ to challenger $\nu$ in its own state only. At $k_{\ell,z}$ the intended winner (default under $0$, challenger $\nu$ under $\nu$) has a gap at least
$$
 .79a-.21(2a)=.37a>2.9\delta
$$
against its own group after allowing interference from every other scale. Other locations can close the baseline gap by at most $2a=16\delta$. Therefore simultaneous $\delta$-optimal decisions recover all $G$ states. Even a guarantee on the conditional expected regret of a returned mixture would force more than half the mass on the correct answer after merging duplicates.

### Realizing exact block means at finite $N$

Default grades may be deterministic. For a challenger block with $n\ge M$ slots, required means $v$ and $v+2a$ are both attainable on the same two-point alphabet. Set
$$
 k_0=\lfloor n/2\rfloor,\quad e=\lceil4an\rceil,\quad c=2an/e.
$$
Choose a uniformly random subset of $k_0$ or $k_0+e$ slots according to the state. With membership indicator $Z$, assign grade $v+c(Z-k_0/n)$. This gives the desired empirical mean exactly. We have $k_0+e\le n$ and $c\le1/2$. For $n\ge2$, $k_0/n\in[1/3,1/2]$, so grades are in $[0,1]$. For $n=1$, $c=2a$. Subsets are independent conditional on the states. These are priors on fixed populations, with no new label noise on reading a slot.

A challenger at one scale is an arm, possibly spanning two blocks. During its first $h=\lfloor M/16\rfloor$ reads, conditional membership probabilities under both states are in $[.1,.9]$ and differ by at most $5(a+1/M)$. If $M<16$ this assertion is empty. Otherwise after $s<h$ reads in the block with $z'$ observed ones the probabilities are $(k_0-z')/(n-s)$ and $(k_0+e-z')/(n-s)$. Thus one-step log likelihood ratios have magnitude at most $C\rho$ and conditional KL divergences in either direction are at most $C\rho^2$, with $\rho=a+1/M$. The bounds follow from the derivative of the logarithm on this interval and $\mathrm{KL}(p,q)\le (p-q)^2/[q(1-q)]$ for Bernoulli laws.

### Why adaptivity still pays for joint confidence

Consider $G$ independent tasks of the above kind. Each query concerns at most one challenger arm, and observations in an arm depend only on whether that arm's state is active. Write $v_*=\log(G/\alpha)$. The following direct argument forces average decoding error greater than $5\alpha/4$ for every policy with hard cap
$$
 b\le c_* Gm\min(M,\delta^{-2}v_*)
$$
for a sufficiently small universal $c_*>0$. This includes policies interleaving the tasks arbitrarily and using the full query history to choose the next slot.

Include all independent algorithm coins in the transcript $\mathcal H$. Its likelihood factors over arms because conditional on the history the next action is fixed. Posteriors consequently factor over tasks. On a true null task $g$, let $\Lambda_{g\nu}$ be arm $\nu$'s log likelihood under its alternative relative to its null, using the realized read sequence. The posterior probability of the true null on this task is
$$
 \left(1+\frac1m\sum_{\nu=1}^m e^{\Lambda_{g\nu}}\right)^{-1}.
$$
For the purpose of bounding the evidence, stop each null arm's log likelihood after $h$ reads, writing $\bar\Lambda$ for these stopped values. Conditional on the entire true state vector, the sum of expected absolute stopped log likelihoods over arms of null tasks is bounded by
$$
 C(\rho^2 b+\rho\sqrt{Gmb}).
$$
Indeed subtract each increment's history-conditional drift. Absolute drift sums to at most $C\rho^2 b$. The centered martingale sums have total second moments bounded by $C\rho^2 b$ by orthogonality of successive increments and the cap. Cauchy–Schwarz gives the stated square-root term.

As $\rho^2\min(M,\delta^{-2}v_*)\le C v_*$ and $v_*\ge\log20$, Markov's inequality gives
$$
 \sum_{g\text{ null},\nu}|\bar\Lambda_{g\nu}|\le .45Gm v_*/8
$$
with probability at least $.9$ for small enough $c_*$. At most $16b/M\le .05Gm$ arms are heavy, meaning they received more than $h$ reads. With probability at least $1/2$, there are at least $\max(1,G/2)$ null tasks by binomial symmetry. On the intersection, of probability at least $.4$, the number $R$ of light arms on null tasks is at least $.9m\max(1,G/2)\ge .45Gm$. For these arms $\Lambda=\bar\Lambda$, so their average absolute log likelihood is at most $v_*/8$.

Denote the posterior by $\pi$. Ignore the factors for non-null tasks and drop heavy arms from the denominators for null tasks. Using $\prod(1+x_i)\ge1+\sum x_i$ for nonnegative terms and Jensen's inequality gives
$$
 \pi(\theta_{\rm true}\mid\mathcal H)
 \le(1+U)^{-1},\qquad
 U=\frac Rm e^{-v_*/8}\ \ge\ .9(\alpha/2)^{1/8}=u_* .
$$
The inequality uses the posterior of the true vector, which need not be the maximum posterior. Conditional on $\mathcal H$, $1-\sum_\theta\pi_\theta^2\le 2(1-\max_\theta\pi_\theta)$. Thus the Bayes decoding error is at least
$$
 \tfrac12 \mathbb E[1-\pi(\theta_{\rm true}\mid\mathcal H)]
 \ge .2u_* /(1+u_*)>5\alpha/4 .
$$
For the last inequality the ratio to $\alpha$ is smallest at $\alpha=.05$. A prior-average lower bound refutes any all-population success guarantee below that cap. The same proof with $h=\infty,\rho=a$ and no heavy arms gives the bound $c_*Gm\delta^{-2}v_*$ for independent Bernoulli observations with means separated by $2a$ bounded away from zero and one.

Substitute the decision construction. Since $Gm\asymp JL$, $\log(G/\alpha)\asymp\log(DL/\alpha)$ and $M\ge\min(t,NX/128)$, the required cap is at least a constant times
$$
 JL\min(NX,t)\ \ge\ \min(NT,JLt).
$$
This proves the adaptive decision lower bound.

## Contrasts and nonadaptive decisions

**All contrasts.** Now choose $D=J$ and the scales associated with this value. Give every private block baseline $1/2$. Use one default, boosted by $a$ on every scale. Each of the other $J'-1$ judges independently receives a boost of either zero or $2a$ with equal probability on each scale. The signs of their contrasts against the default at each high endpoint reveal the respective bits with gaps at least $(.79-.21)a>2\delta$. The preceding argument with $G=(J'-1)L'$ and $m=1$ gives $\Omega(\mathcal B(J))$, even for adaptive labels. Estimating just this star of contrasts suffices for the lower bound.

**Nonadaptive decisions.** Still take $D=J$. The adaptive lower bound already supplies $\Omega(\min(NT,JL\delta^{-2}\log(L/\alpha)))$ because $L$ can only increase when $D$ decreases. To force the remaining $\log J$ term, draw a uniform scale $\ell$ and independent uniform judge $j\le J'$. Add $2a$ to the baseline $1/2$ only for that judge in that scale. For every judge and scale use the finite random subset implementation under the appropriate state, so that the null alphabet is the same. At the high endpoint in question the winner has margin at least $.79(2a)$. Reveal the drawn scale to the decoder after the label set has been chosen independently of grades.

For the arm $(\ell,j)$ define an artificial experiment that switches to the null conditional probabilities after $h$ reads. The prefix is supported under the null. Averaged over $\ell,j$ and the policy coins, the total variation distance to the real experiment is at most $16b/(MJ'L')$ by the fraction of heavy arms. Average KL from this artificial experiment to the all-null experiment is at most $C\rho^2 b/(J'L')$ by the chain rule. These bounds use nonadaptive query counts. The latter also bounds the conditional mutual information between the drawn judge and transcript given the scale, since the null law is independent of the judge.

Suppose $J'\ge4$ and $b\le c_*J'L'\min(M,\delta^{-2}\log J')$. For small enough $c_*$ the variation distance is below $.05$ and the information is below $.2\log J'$. Fano's inequality forces error at least $1-.2-\log2/\log J'\ge .3$ in the artificial experiment. This contradicts the claimed guarantee on the real experiment. As above $M\ge\min(t,NX/128)$. Combining the two necessary bounds using $\max(x,y)\ge(x+y)/2$ gives $\Omega(\mathcal B(J))$. When $J'<4$, $J$ is bounded by an absolute constant and the adaptive lower bound already has the required order.

**Small slates.** For $T<64$ use just two active judges selecting distinct top slots at $k=T$. The default's top slots have grade $1/2+a$. The challenger's $N$ top slots have mean either $1/2$ or $1/2+2a$, using the subset construction. Other slots can be fixed. Taking $G=m=1$ and $M=N$ proves $\Omega(\min(N,\delta^{-2}\log(1/\alpha)))$. All omitted factors are bounded by constants in this regime.

## Strict orders when segments are plentiful

In the lower constructions, independently permute each nominal tie block within each segment and judge, publishing the resulting strict scores before any labels are requested. Keep these permutations independent of the states. Give each slot an independent Bernoulli grade conditional on the states, with the specified mean for its owner's block. Every judge still uses the same realized grade for that slot. Expectations over grades and permutations reproduce the tied utilities. The utility for each active judge at each designated budget is the average of $N$ independent segment quantities in $[0,1]$. Hoeffding's inequality and a union bound over at most $C J^2(1+\log X)$ such quantities give simultaneous deviations at most $\delta/4$ except with probability $\alpha/4$ when
$$
 N\ge C\delta^{-2}\log\big(J(1+\log X)/\alpha\big).
$$
All stated decoding margins survive. The independent-observation version of the posterior proof applies conditional on the published permutations. The nonadaptive information argument uses the same conditioning without truncation. The $\alpha/4$ deviation allowance fits within the decoding lower bounds. For small slates the corresponding two top slots give the same argument. This proves the strict-score, binary-grade version in that regime. The finite-$N$ lower proof used both ties and bounded real grades. It does not imply an identical finite-$N$ theorem under a simultaneous ban on both.

## Finite binary populations with uniform ties

In fact the finite-$N$ rates survive restricting every grade to zero or one if the score tables may contain ties. The following modifications sacrifice constants.

1. For $T\ge16384$ replace the cap $\lfloor T/32\rfloor$ in $J'$ by $\lfloor T/8192\rfloor$ and impose $u\ge256$ by taking the maximum with $256$. Now $B\ge8192$ and $256\le\lfloor B/32\rfloor$. All order comparisons remain valid with larger absolute constants. Extend the last late block to rank $B$, so every private rank belongs to a block with $n\ge M=Nu\ge256$. All earlier effective mass inequalities remain valid because the extension only adds mass to the last scale and to its late block. Keep the original budget intervals.
2. Choose the scales using the original $\delta$ and $D$. For the grade perturbations take $\delta'=\max(\delta,2/M)$, $a'=8\delta'\le1/16$. In the adaptive decision construction, use $\delta'$ to choose $d$ and set location spacings. For every prescribed block mean $\mu$, use a uniformly randomized subset of $\lfloor n\mu+1/2\rfloor$ ones among $n$ slots. Choose zero for slots owned by nobody. Publicly fixed averages of defaults can equally be implemented by deterministic binary assignments. All realized block means are within $1/(2M)$ of the targets. The common offset still cancels. Any pairwise gap can lose at most $1/M\le a'/16$. Even the smallest decision margin is at least $(.37-1/16)a'>2\delta$. The alternative and null counts for a challenger differ by at most $2a'n+1$. With all target means in $[.429,.743]$, the first $\lfloor M/16\rfloor$ reads again obey the conditional probability and likelihood bounds with $\rho=a'+1/M$.
3. When $\delta'=\delta$, the proof is unchanged. Otherwise $\delta'^{-2}=M^2/4\ge M$. Consequently the minimum in the adaptive lower bound is $M$ even with $G=1$, and $Gm\asymp JL$ still holds. A reduction in $d$ is immaterial in this regime. The same argument applies to contrasts and to the nonadaptive information term when needed.
4. For $T<16384$ every factor depending only on $T,J$ is bounded by an absolute constant. If $N\ge256$, apply the two-top-slot construction with $M=N$ and the above rounded means. If $N<256$, one label is necessary by two equally likely populations with opposite deterministic binary top grades on all segments and duplicated inactive judges. This suffices since $NT$ is bounded in this last case.

This refinement concerns worst-case complexity only. The large constant in the construction precludes interpreting the lower bound as a numerical recommendation for small slates.

## Interpretation and boundaries

- With large $N$, $J=T$ and fixed small $\delta,\alpha$, the adaptive decision cap grows as $\Theta(J)$ and both alternatives cost $\Theta(J\log J)$. A shared shortlist followed by adaptive sampling matters in this regime. If $\delta\le J^{-2}$ or $J$ is fixed, all three guarantees have the same minimax order. Census saturation can also erase a saving.
- The proof determines logarithmic dependence up to universal constants. In particular the exponent $1/2$ in $D$ is convenient. The upper argument uses a covering of order $1/\delta$ per ordinary scale and the lower embeds order $1/\sqrt\delta$ tasks there. Their logarithms match up to constants. The result does not identify a sharp transition in the number of judges or a sharp expected-label constant.
- The rates are worst case over **known** score tables. Duplicate rankings may have zero decision cost. Rank overlap, observed quality gaps, and physically repeated outputs can make the worst-case cap uninformative for any one archive. Unequal segment weights, allowing the user to specify only one future budget, paying again for previously read labels, and estimating regret in expectation define different problems.
- For six or eight judges and $\delta=.005$ on a unit scale, $D=J$. The result gives no order-level justification for assuming decision-only annotation saves labels on such a panel. At those sizes prioritize instance-specific overlap, paired residual estimates, a uniform slot baseline, and direct measurement of how often adaptive screening helps. Do not change a frozen protocol on the strength of the asymptotics.
- PAC median elimination (Even-Dar, Mannor and Mansour), Fano's inequality, importance sampling for evaluating multiple rankings and union or concentration bounds are prior tools. Compare the related work collected in label_prior.md, including the ranking-evaluation and recent label-efficient evaluation literature. Any novelty claim should concern the all-budget finite-population reduction, shared screening and matching worst-case constructions together. Check especially simultaneous or multiple-instance best-arm identification, quantile and contextual pure exploration, and transductive experimental design before asserting priority. The argument does not establish a sharper practical method than every design for a given score table.
