# Choosing from more judges than candidates

## Result

Use the experiment in [the decision note](label_decision.md), now with $J\ge T\ge2$. Every one of $N\ge1$ segments has equal weight and $T$ candidates. Judges' scalar scores are known. One query reveals a fixed grade in $[0,1]$ for one segment–candidate slot, reusable by every judge. Utility averages the winning grade over segments, uniform subsets of size $k$ without replacement and uniform score ties. The task is to output a judge within $\delta$ of the best at every specified width, jointly with probability at least $1-\alpha$ for every fixed population and score table. A nonadaptive policy fixes its possibly randomized query set before observing grades. An adaptive policy may use previous grades. The cost is a hard cap on distinct slots read.

Let $0<\delta\le1/128$, $0<\alpha\le.05$, $R=J/T$, $D=\min(T,\delta^{-1/2})$ and
$$
 B(x)=T\min\{N,\delta^{-2}\log(x/\alpha)\}.
$$

**Theorem.** The minimax costs below hold up to universal multiplicative constants, including at finite $N$.

| Target | Adaptive | Nonadaptive |
|---|---:|---:|
| Winner at $k=T$ | $B(R)$ | $B(J)$ |
| Winners for all $k=2,\ldots,T$ | $B(RD)$ | $B(J)$ |
| All pairwise contrasts to absolute error $\delta$, all $k$ | $B(J)$ | $B(J)$ |

The contrast row is from [the all-judge audit](label_audit.md). Every lower bound here permits **strict rankings and fixed binary grades, exactly half passing per segment for even $T$**. Duplicated rankings are allowed. The upper bounds cover arbitrary ties and bounded real grades.

The two adaptive logarithmic penalties have different sources. Many competitors per available candidate can force a $\log R$ cost even if only the full slate matters. A separate $\log D$ cost comes from simultaneous decisions at several widths within the top half of the range. Lower bounds on each separately suffice since the maximum of positive terms is within a factor two of their sum.

With enough segments and fixed small tolerance and failure probability, $J$ proportional to $T$ gives an order-$\log T$ saving from adaptive decisions. If $J/T$ grows as a positive power of $T$, both decision designs have the same order for that growth regime. If $\delta\le T^{-2}$, requiring the whole curve already removes the order advantage, even at $J=T$. These are worst-case orders. They do not compare constants on a given score panel.

**One expression for both regimes.** For any $J,T\ge2$, combine this theorem with [the decision note](label_decision.md). Define $M=\min(J,T)$. For adaptive all-width decisions put $E=(J/M)\min(M,\delta^{-1/2})$. For nonadaptive all-width decisions or either contrast design put $E=J$. With $\log_+(u)=\max(0,\log u)$, let
$$
 L=1+\log_+\left(\frac{T}{M}\min\left(1,\frac{N\delta^2}{\log(E/\alpha)}\right)\right).
$$
Then the common form of the worst-case cap is
$$
 \Theta\left(\min\{NT,\ ML\delta^{-2}\log(EL/\alpha)\}\right).
$$
Here $L=1$ whenever $J\ge T$. For $J<T$ the finite decision lower bound in that note permits uniform ties. The strict-order finite construction below covers $J\ge T$.

## Upper bounds

Always take a census if cheaper. Write $P_{jki}$ for the probability the selected slot is $i$ under judge $j$ at width $k$, including the random segment. A uniform slot $i$ gives an unbiased observation $NT P_{jki}y_i$ for utility. This lies in $[0,k]$ since the slot must be included. Its second moment is at most $k$. Independent draws with replacement use the cache. Bernstein's inequality and a union bound over at most $JT\le J^2$ estimates give the nonadaptive bound, using per-utility tolerance $\delta/2$.

For adaptive decision use the screening and median elimination in [the decision note](label_decision.md). Group widths by $s\le k<2s$ for dyadic $s=2,4,\ldots$. Put $W=\sum s\le2T$ and $\alpha_s=\alpha s/W$. Choose one integer per nonempty log-budget cell of width $\delta/8$ in each group. There are $M_s\le\min(s,C/\delta)\le C D^2$ representatives. A shared random permutation with random tie priorities couples nested subsets. The larger winner belongs to the smaller subset with probability equal to the size ratio. Hence every utility is 1-Lipschitz in log width, and a $3\delta/4$-optimal representative choice suffices on its cell.

For one group retain the empirical top $h=\max(1,\lfloor s/M_s\rfloor)$ at each representative after $C s\delta^{-2}\log(8M_sJ/(\alpha_s h))$ shared uniform slot draws. For each estimate, error above $\delta/8$ has probability at most $\alpha_s h/(8M_sJ)$ by Bernstein. At a representative the true best is accurate and fewer than $h$ estimates are inaccurate except with probability at most $\alpha_s/(4M_s)$ by Markov and a union bound. Thus some retained judge is within $\delta/4$. If $h>1$, use median elimination separately on each shortlist with fresh random draws from each surviving judge's winner distribution, tolerance $\delta/2$ and failure budget $\alpha_s/(2M_s)$. This costs $O(h\delta^{-2}\log(M_s/\alpha_s))$ per representative. Then $M_sh\le s$.

The combined cap in a group is $O(s\delta^{-2}\log(CJM_s^2/(\alpha_s s)))$. Since $\sum s\log(T/s)=O(T)$ and $W\le2T$, summing costs $O(T\delta^{-2}\log(RD/\alpha))$. For just $k=T$ take one group $s=T$, $M_s=1$, giving $O(T\delta^{-2}\log(R/\alpha))$.

## First lower bound, at most $T$ active judges

This part forces $B(1)$ adaptively at $k=T$, $B(D)$ adaptively over all widths and $B(T)$ nonadaptively already at $k=T$. Duplicate active judges to fill unused positions, merging copies when decoding.

**Private slots with exactly zero interference.** First suppose $T\ge32$ and $N\ge256$. Take at most $p=\lfloor T/8\rfloor$ active judges. Each gets two private candidates and two complements per segment, with complementary binary grades. Rank the private candidates first and second. Put the same $T-4p$ filler candidates next in the same order for every judge, reserving unused private sets if necessary. Fill remaining ranks arbitrarily to make orders strict. Filler grades can be fixed to balance even segments. At $k\ge k_0=\lfloor T/2\rfloor+1$ the deepest possible winning rank is $T-k+1\le\lceil T/2\rceil$. Thus every other private candidate and every complement has zero probability. Write $v_{j1},v_{j2}$ for the two private empirical grade means. Utility, up to a term common across judges, is
$$
 W_k[H_k v_{j1}+(1-H_k)v_{j2}],\qquad
 W_k=\frac kT\left(1+\frac{T-k}{T-1}\right),\quad
 H_k=\frac{T-1}{2T-k-1}.
$$
Here $W_k\ge.75$, $H_{k_0}<.7$, $H_T=1$ and $H_k$ increases in steps at most $1/(T-1)$.

**Multiple tasks.** Put $\delta'=\max(\delta,2/N)$, $a=8\delta'\le1/16$,
$$
 d=1+\left\lfloor\min\left(\frac{p-2}{128},\frac1{128\sqrt{\delta'}}\right)\right\rfloor,\qquad
 m=\lfloor p/d\rfloor-1.
$$
Use $d$ groups, each containing one default and $m$ challengers. We have $dm\asymp T$ and $d\asymp\min(T,\delta'^{-1/2})$. For $d>1$ choose group locations $z$ equally spaced in $[.7,.9]$ with spacing $\Delta=.2/(d-1)$. Then $\Delta\ge25.6\sqrt{\delta'}$ and $\Delta\ge25.6/p$. Pick an integer $k_z\ge k_0$ with $|H_{k_z}-z|\le\Delta/8$. If $d=1$ use $z=.8$ and $k_z=T$. Start each group at private means
$$
 v_{zr}=\frac12+\frac{2z\mathbf1_{\{r=1\}}-z^2}{8},\qquad r=1,2 .
$$
Completing the square shows the baseline advantage at $k_z$ over all other groups is at least $.75(3/4)\Delta^2/8\ge46\delta'$.

Independently per group choose state zero with probability $1/2$ or challenger $\nu$ with probability $1/(2m)$ each. Add $a$ to both default means. Add $2a$ to both means of the named challenger if present. For each target mean $v$, assign $\lfloor Nv+1/2\rfloor$ ones uniformly at random across segments, independently per private candidate conditional on the states. Reading either partner of a complementary pair determines both grades. Rounding changes any gap by at most $1/N\le\delta'/2$. Within a group the winning gap at its designated width is at least $.75a-1/N$. Other groups can close the baseline gap by at most $2a+1/N$. Thus $\delta$-optimal choices decode all states.

The adaptive direct-product argument in [the decision note](label_decision.md#why-adaptivity-still-pays-for-joint-confidence) applies with $G=d$, $M=N$. For clarity, assign each informative query to its challenger, ignoring known complements. During the first $\lfloor N/16\rfloor$ distinct informative reads per challenger, membership probabilities lie in $[.1,.9]$ and differ between active and inactive by at most $C(a+1/N)$ by sampling without replacement. Indeed private target means lie in $[.398,.75]$. The two private slots are independent conditional on the state. These are precisely the likelihood and factorization hypotheses in that argument, conditional also on all default grades. It forces
$$
 \Omega\left(dm\min\{N,\delta'^{-2}\log(d/\alpha)\}\right)=\Omega(B(D)).
$$
If $\delta'>\delta$ the inner minimum equals $N$, so the reduction in $d$ is harmless. For the one-width bound run the same construction with $d=1$ irrespective of tolerance, forcing $\Omega(B(1))$.

**Nonadaptive information.** Choose the best judge uniformly among $p$ instead. Its rank-one mean is $1/2+2a$, others $1/2$, with the same rounding and uniform assignment. At $k=T$ the choice identifies that judge. Fix all other grades except the required complements. Compare to the all-$1/2$ target law. In an artificial experiment switch the best judge's informative observations to null conditional probabilities after $\lfloor N/16\rfloor$ informative reads. The prefix is supported under the null. Given a nonadaptive cap $b$, average total variation from the real alternative is at most $16b/(Np)$ by counting arms read beyond the cutoff. Average KL to the null is at most $C(a+1/N)^2 b/p$ by the chain rule, which also bounds the mutual information with the best judge. If $b\le c p\min(N,\delta^{-2}\log p)$ for small enough $c$, the two bounds are respectively below $.05$ and $.2\log p$. Fano's inequality gives error at least $1-.2-\log(2)/\log p\ge.3$ in the artificial experiment, contradicting the real success guarantee. Combine with $B(1)$ for $\Omega(B(T))$.

**Small sizes.** If $N<256$, use $\lfloor T/2\rfloor$ complementary pairs repeated identically across all segments. Give each active judge a distinct pair's first member as its top choice, with exactly one uniformly chosen first member passing. When there are $m\ge2$ pairs, a policy reading $b$ labels can identify the passing member with probability at most $(b+1)/m$ by following its all-misses path conditional on its coins. With one pair use both orientations as judges and a fair hidden orientation. This forces $\Omega(T)$, sufficient for all three bounds in this part. If $N\ge256$ and $T<32$, use one complementary pair with first member's target mean $1/2\pm a$ rounded as before. Two active judges choose opposite members. Up to $N/16$ reads the transcript KL between signs is bounded by $Ca^2 b$ by the same conditional probability bounds. Error $\alpha$ under both signs requires KL at least $\mathrm{kl}(1-\alpha,\alpha)\ge.8\log(1/\alpha)$ by data processing. This gives $\Omega(\min(N,\delta^{-2}\log(1/\alpha)))$, sufficient since $T$ is bounded.

## Second lower bound, many judges per candidate

The harder step is to force $\Omega(T\min(N,\delta^{-2}\log R))$ for **adaptive selection at the full width**. In the [contrast construction](label_audit.md#more-judges-than-candidates) one decodes all candidate pairs' sign patterns by inspecting many estimated contrasts. A single winner does not reveal those patterns. We instead hide one winning pair among many. A losing pair and a winning pair both show strong, locally similar preferences. Their sign patterns differ in a global property that is hard to detect even with adaptive labels.

Put $\ell=\min(N,1+\lfloor\log_2 R\rfloor)$. The argument works even at $\ell=1$.

### Two separated sets of sign patterns

Set $r=\lfloor\ell/2\rfloor$ and $d=\lceil\ell/12\rceil$. There are two public sets of sign patterns $\mathcal C_0,\mathcal C_1\subset\{-1,1\}^\ell$, each of size at most $2^r\le R$, such that

1. Every cross-set pair of patterns differs in at least $d$ positions.
2. For either uniform set law and each nonempty coordinate subset $S$ of size below $d$, $\mathbb E\prod_{g\in S}z_g=0$.

To see this in binary coordinates, let $V=\sum_{i<d}\binom\ell i$. For $\ell>12$ the binomial volume bound gives $V\le 2^{\ell h_2(1/12)}<2^r$ where $h_2$ is binary entropy in bits and $h_2(1/12)<5/12$. For $\ell\le12$, $V=1$. Take the span of $r$ independent uniform binary vectors. Each specified nonzero vector of weight below $d$ is orthogonal to all of them with probability $2^{-r}$. Since $(V-1)2^{-r}<1$, choose a span with no such vector in its dual. Its size is at most $2^r$. The union of radius-$(d-1)$ balls around the span has size at most $2^r V<2^\ell$, so translate by a point outside this union to obtain a distant coset. Use the span and that coset, converting bits $x$ to signs $(-1)^x$. For a nonempty $S$ of size below $d$, addition of some span vector flips the product on $S$ and preserves each set. This proves both properties.

### Fixed population and judges

Use $m=\lfloor T/2\rfloor$ disjoint complementary candidate pairs. Partition $n\ell$ segments into $\ell$ groups of equal size $n=\lfloor N/\ell\rfloor$. On remaining segments every judge selects the same top slot. Fix complementary grades there. The fraction $n\ell/N$ is at least $1/2$.

For each pair take a hidden sign pattern $z$. In group $g$ the empirical average of the first member's grade minus its complement is exactly $\mu z_g$. If $n<64$, use $\mu=1$. Otherwise put
$$
 \mu_0=\max(32\delta,1/\sqrt n),\qquad
 \mu=2\left\lceil n(1+\mu_0)/2\right\rceil/n-1.
$$
Thus the required pass counts are integers, $\mu\ge32\delta$, $\mu^2\asymp\delta^2+1/n$, and $\mu\le.282$ when $n\ge64$. Draw the prescribed subsets of passing first members uniformly, independently across pairs and groups conditional on the signs. Keep each second member complementary. Any unused candidate may have fixed grade.

For $m\ge2$ each pair has one judge per word $y\in\mathcal C_1$, selecting the first member on group $g$ when $y_g=1$, the second otherwise. Complete strict rankings arbitrarily. Each pair independently draws a uniform word from $\mathcal C_0$ under the null. Under alternative $t$ only pair $t$ instead draws a uniform word from $\mathcal C_1$. The entire population is drawn before any queries. At $k=T$, judge $y$'s contribution on the grouped segments, weighted by their share, is
$$
 \frac{n\ell}{2N}\left(1+\frac{\mu}{\ell}\sum_{g=1}^\ell y_g z_g\right).
$$
The perfect pattern of pair $t$ beats every other pair by at least $(n\ell/N)\mu d/\ell\ge\mu/24>\delta$. A valid choice identifies $t$. For $m=1$ use judges for both $\mathcal C_0$ and $\mathcal C_1$ on the sole pair. A valid choice distinguishes the sign-pattern laws by the same gap. There are at most $T\,2^r\le J$ active judges in either case. Fill unused positions by duplication.

### A short adaptive transcript cannot distinguish the laws

Fix pair $t$. Keep all other pairs at their null laws, independent of $t$. Compare three possible laws for its signs, uniform on $\mathcal C_0$, uniform on $\mathcal C_1$, or uniform on the entire cube. Call the latter reference law $Q$. Include all algorithm coins in the transcript $\mathcal H$. Stop just before the policy would read label $b_0+1$ on pair $t$, recording any such attempted overflow, with
$$
 b_0=\lfloor c_0\ell/\mu^2\rfloor
$$
for a sufficiently small universal $c_0$. There is no restriction here on reads of other pairs. Under $Q$ let $x_g=\mathbb E_Q[z_g\mid\mathcal H]$.

**Information under the reference law.** We claim
$$
 I_Q(z;\mathcal H)\le C\mu^2 b_0,\qquad
 \mathbb E_Q\sum_g |x_g|\le\sqrt{2C\ell\mu^2 b_0}.
$$
Conditional on the observed history and coins the next action is fixed. Likelihoods factor over pairs, and within the reference pair over its coordinate groups. Hence reads outside the pair supply zero conditional information about $z$. For $n<64$ each in-pair read supplies at most $\log2$ and $\mu=1$. For $n\ge64$, during the first $\lfloor n/16\rfloor$ novel informative reads in one group, the two conditional Bernoulli parameters stay in $[.1,.9]$ and differ by at most $(16/15)\mu$. This follows from sampling the two counts without replacement. Conditional information per read is at most $C\mu^2$ by bounding divergence to either parameter. Repeated or complementary observations give zero.

For groups exceeding this threshold, augment the transcript by revealing that group's sign just before the first excess informative read. Charge at most $\log2$ once, after which that group gives zero extra information about the signs. There are at most $16b_0/n$ such groups and $1/n\le\mu^2$. The policy ignores the extra revelations. The chain rule and data processing prove the first inequality. For the second use posterior KL to independent fair signs, which is at least $\sum_g x_g^2/2$ by the binary KL inequality and entropy subadditivity. Apply Cauchy–Schwarz. The posterior here concerns the original stopped transcript.

**Changing the prior.** Under $Q$ the posterior sign coordinates conditional on the stopped transcript are independent. Indeed the probability of the realized query path given signs and coins is the product of the conditional sampling probabilities, grouped by coordinate. Additional factors from independent outside pairs are independent of $z$, and stopping is determined by the same history. Thus for either set $\mathcal C=\mathcal C_0,\mathcal C_1$ the density ratio relative to the reference transcript law is
$$
 L_{\mathcal C}=\mathbb E_{z\sim\mathrm{Unif}(\mathcal C)}
      \prod_{g=1}^\ell (1+x_g z_g).
$$
Expand the product. By the vanishing moments only terms of degree at least $d$ contribute to the deviation from one. Write $A=\sum_g |x_g|$. For $u\ge1$,
$$
 |L_{\mathcal C}-1|
 \le \sum_{|S|\ge d}\prod_{g\in S}|x_g|
 \le u^{-d}\prod_g(1+u|x_g|)
 \le u^{-d}\exp(uA).
$$
If $0<A<d/e$, take $u=d/A$ to bound this by $(eA/d)^d\le eA/d$. At $A=0$ the deviation is zero. For larger $A$, $(1-L_{\mathcal C})_+\le1\le eA/d$. Thus each set law on the stopped transcript is within total variation
$$
 \mathbb E_Q[(1-L_{\mathcal C})_+]\le\frac e d\mathbb E_Q A
 \le 12e\sqrt{2Cc_0}<.05
$$
of $Q$ for small enough $c_0$. This one-sided expression avoids any bound on the likelihood of exceptional histories. In particular the two stopped laws have total variation distance below $.1$.

### Charging the search over pairs

For $m\ge2$, let $A_t$ be the event that the policy overflows on pair $t$ or that it finishes without overflowing and chooses a judge of that pair at $k=T$. It is measurable in the stopped transcript. In the full alternative $t$ success implies $A_t$. Under the all-null law, at most $b/(b_0+1)$ pairs can overflow on a common full run with hard cap $b$, and exactly one pair can be output. Thus the success probability averaged over alternative $t$ is at most
$$
 .1+\frac1m\sum_t \Pr_{\rm null}(A_t)
 \le .1+\frac1m+\frac{b}{m(b_0+1)} .
$$
The comparison uses a different stopping rule for each $t$, with the same uncensored null run to count the events. Success at least $.95$ forces $b=\Omega(m\ell/\mu^2)$. For $m=1$, if $b\le b_0$ there is no overflow and total variation below $.1$ rules out correct discrimination with probability $.95$ under both laws. This gives the same order. Since $n\ell\asymp N$ and $\ell=\min(N,1+\lfloor\log_2 R\rfloor)$,
$$
 m\ell/\mu^2\asymp T\min(N,\delta^{-2}(1+\log R)).
$$
All priors used here are supported on fixed grade vectors. Their average-error bounds apply to any randomized adaptive rule claiming uniform success. Combining with the first lower bounds proves the theorem.

## Scope and cautions

The code argument fixes the finite counts exactly, so it needs no union bound over empirical utility errors and no assumption that there are more segments than judges. Its constants are conservative, and the construction is no claim that realistic judges resemble codewords. The theorem concerns the worst case over score tables. Near-duplicate judges, repeated outputs, unequal segment weights, and pilot predictions warrant separate analysis.

This argument uses standard tools including PAC median elimination, finite-population testing, linear codes and their duals, the Walsh expansion on the discrete cube and information bounds for adaptive transcripts. The local references above establish the related reductions. Priority relative to active policy selection, transductive bandits or adaptive testing of codes has not been checked here.

Run `python3 -B -m unittest rank2.test_label_many rank2.test_label_decision -v` for synthetic checks. The small adaptive tree compares exact rational probabilities of all terminal histories under each coset law with the density-ratio formula.
