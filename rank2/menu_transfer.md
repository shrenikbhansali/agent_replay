# What audit menus certify about deployment

A judge makes decisions on menus of systems. An audit can use smaller, cheaper menus, and can support deployment even if no exact menu occurs under both laws. The sharp transfer factor depends on **which pairs can win together with which alternatives absent**. It is a distributional statement. Evaluating only a finite sample of audit draws introduces estimation error beyond this result.

## 1. Setup and exact factor

Fix $T\ge2$ systems, a finite prompt law $\alpha$, and any finite, menu-independent grades $Y_{is}$. A judge selects the first available system in a prompt-specific strict order. The distribution of the order can depend on the prompt, but is fixed across laws and independent of the menu conditional on that prompt. A frozen scalar score with a uniform tie priority qualifies. Slate-dependent scores can violate the conclusion. Audit law $\nu$ and deployment law $\eta$ draw nonempty menus independently of the prompt. Only these laws change.

For law $\rho$, write $q_\rho,V_\rho$ for the judge's aggregate system shares and mean grade, $O_\rho$ for expected maximum grade, and $A_\rho(q)$ for the maximum expected grade of any randomized available choices at shares $q$. Define targeting regret $L_\rho=A_\rho(q_\rho)-V_\rho$ and share cost $M_\rho=O_\rho-A_\rho(q_\rho)$. Each benchmark holds fixed the shares observed under **its own** law.

For pair $P=\{a,b\}$ and $D$ with $P\subseteq D\subseteq[T]$, set
$$
E(P,D)=\{A:P\subseteq A\subseteq D\},\qquad
C(\eta,\nu)=\max_{P,D}\frac{\eta(E(P,D))}{\nu(E(P,D))},
$$
with $0/0=0$ and positive over zero equal to infinity.

**Sharp transfer theorem.** $C(\eta,\nu)$ is the least nonnegative constant such that $L_\eta\le C L_\nu$ universally over panels and frozen judges. The same least constant holds for total regret $O_\rho-V_\rho$. If $C=\infty$, zero audit regret can coexist with positive deployment regret. Sharpness for both losses holds simultaneously on two equally weighted prompts with binary grades and strict judges.

**Proof.** Finite LP duality gives
$$
L_\rho=\min_p D_\rho(p),\qquad
D_\rho(p)=\mathbb E_{i,A,R}\big[\max_{s\in A}(Y_{is}-p_s)-(Y_{i,R(A)}-p_{R(A)})\big].
$$
The dual uses one common price per system, and the menu maximum eliminates the row-menu simplex. Total regret is $D_\rho(0)$. Condition on the prompt and realized judge order. Fix a strict refinement of the ranking by adjusted grades $Y_i-p$. A disagreement in which the judge wins with $a$ and the adjusted ranking wins with $b$ occurs exactly on $E(\{a,b\},D)$, where $D$ deletes every system above $a$ under the judge or above $b$ under adjusted grades. Ignore impossible pairs with a deleted endpoint. This event incurs a **constant** nonnegative adjusted grade gap. Hence $D_\rho(p)$ is a nonnegative linear combination of these event probabilities with coefficients independent of $\rho$. Compare at any fixed prices, then use a minimizing price for $\nu$ and minimize for $\eta$.

Conversely, isolate any one event. On the first prompt rank $[T]\setminus D$ first, then $a,b$, then $D\setminus P$. The good systems are exactly $([T]\setminus D)\cup\{b\}$. On the second prompt interchange $a,b$ throughout, including their grades. Each prompt incurs loss one exactly on $E(P,D)$. On that event change each choice to the other endpoint. The two changes cancel in aggregate shares, even conditional on the menu. This repair is optimal everywhere. Thus $M_\rho=0$ and $L_\rho=\rho(E(P,D))$ for **every** law at once. A maximizing event proves sharpness. $\square$

* For finite positive $C$, equality holds in the targeting bound iff some common minimizing price puts positive gap only on events with $\eta(E)=C\nu(E)$, up to null prompt/order events. Necessity follows by taking **any** audit minimizer and checking equality at both steps of the proof. Sufficiency follows by substitution.
* Finite transfer is equivalent to the following support test. For every deployment menu $B$ and pair $P\subseteq B$, there is a positive-probability audit menu $A$ with $P\subseteq A\subseteq B$. Necessity takes $D=B$, sufficiency uses any deployment witness in $E(P,D)$.
* The upper bound extends to prompt-dependent laws by taking the maximum conditional ratio over prompts. Sharpness above uses freedom to include the two balanced prompts with the same menu laws. For prescribed heterogeneous prompts the conditional maximum need not be necessary.
* The theorem excludes $M_\rho$. The three never-good systems construction in [transport.md](transport.md) has $M_2=0$ and $M_T=1$ even under complete uniform audits. The zero targeting transfer conclusion is specific to transferable frozen orders and the priced regret objective.
* With uniform $k$- and $m$-subsets, $2\le k\le m$, the ratio is maximized at $D=[T]$. Given the focal pair, avoiding excluded alternatives is weaker at the smaller width. Thus $C=\binom m2/\binom k2$. The two-row case $D=[T]$ simultaneously attains every comparison of widths. With $k>m\ge2$, the support test fails.

## 2. Minimax choice of the audit law

Suppose each audit uses exactly $k\ge2$ systems. Write $W=\mathbb E_{\eta}\binom{|B|}{2}$. If $W=0$, every audit certifies zero deployment regret. If any deployment mass lies on sizes $2,\ldots,k-1$, no finite factor is possible. In the remaining case,
$$
\min_{\nu:\ |A|=k}\ C(\eta,\nu)=\frac{W}{\binom k2}=:C_* .
$$

**Proof.** Take $D=[T]$ in the event inequalities and sum over pairs. The two sides count $W$ and $C\binom k2$. To attain the bound, draw $B$ with probability $\eta(B)\binom{|B|}{2}/W$ and then a uniform $k$-subset $A\subseteq B$. Any conditional design with inclusion probability $\binom k2/\binom{|B|}{2}$ for every pair in $B$ works. For $B\in E(P,D)$, retaining $P$ suffices for $A\in E(P,D)$. Therefore $\nu(E)\ge\eta(E)/C_*$. $\square$

**All minimizers.** The summed inequalities force $\Pr_\nu(P\subseteq A)=\Pr_\eta(P\subseteq B)/C_*$ for each pair, including zeros. Subject to this, the necessary and sufficient condition for each pair of positive probability is
$$
\Pr_\nu(A\subseteq D\mid P\subseteq A)\ \ge\
\Pr_\eta(B\subseteq D\mid P\subseteq B)\qquad\text{for every }D\supseteq P.
$$
At $k=2$ the unique minimizing audit draws pairs proportional to deployment co-occurrence. With varying deployment sizes, first drawing an unweighted deployment menu and then a pair need not be optimal. For example take equal masses on $\{1,2\}$ and $\{1,2,3\}$. The optimum draws the pairs $12,13,23$ with probabilities $(1/2,1/4,1/4)$ for factor 2. Unweighted sampling gives $(2/3,1/6,1/6)$ for factor 3.

For a restricted catalog of audit menus, the exact design problem is a fractional covering LP. Minimize $\sum_A z_A$ for $z_A\ge0$ subject to $\sum_{A\in E}z_A\ge\eta(E)$ for every event. Normalizing a finite optimizer of positive mass yields an optimal audit distribution, and conversely $z=C\nu$ is feasible. A dual lower certificate assigns $u_E\ge0$ with $\sum_{E\ni A}u_E\le1$ for each allowed audit and earns $\sum_Eu_E\eta(E)$. Unit weight divided by $\binom k2$ on all $D=[T]$ constraints recovers the preceding bound. These optimizations concern the worst-case multiplier. They do not minimize sampling variance.

### A mean budget differs from a hard cap

Suppose every draw uses a nonempty menu and all menus are eligible. Let $a=\Pr_\eta(|B|\ge2)>0$, $b=\mathbb E_\eta(|B|-1)$ and impose $\mathbb E_\nu|A|\le u$ with $u>1$. Then
$$
\min_\nu C(\eta,\nu)=C_0=\max\left(a,\frac{b}{u-1}\right).
$$
Every minimizer puts mass $\eta(B)/C_0$ on each nonsingleton $B$. Put the remaining mass anywhere on singleton menus. In particular, for deployment on width $m$ and $1<u<m$, retaining whole deployment menus on a fraction $(u-1)/(m-1)$ of draws and using a singleton otherwise is optimal. Replacing every menu by a smaller one cannot match this guarantee.

**Proof.** For each pair $P$ include the pair in $D$ and independently include each remaining system with probability $p$. Sum the inequalities $\eta(E(P,D))\le C\nu(E(P,D))$ over all pairs and average over $D$. At a menu of size $j\ge2$ the resulting weight is $\binom j2 p^{j-2}$. Integrate over $p\in[0,1]$ against $2(1-p)\,dp$ and $2p\,dp$ in turn. The weights are respectively $1$ and $j-1$. Singleton weights are zero. This gives $a\le C\Pr_\nu(|A|\ge2)\le C$ and $b\le C\,\mathbb E_\nu(|A|-1)\le C(u-1)$. The proposed law is feasible and equalizes every event inequality. Conversely, whichever of the two bounds binds, every event inequality must be tight, since every $D\supseteq P$ receives positive integrated weight. Starting from $|D|=2$ and subtracting proper subsets inductively gives $\eta(D)=C_0\nu(D)$ for every $|D|\ge2$. $\square$

The argument extends to unequal additive costs $c_s\ge0$. Write $c(A)=\sum_{s\in A}c_s$, $c_*=\min_s c_s$, and let $\mathbb E_\nu c(A)\le u$ with $u>c_*$. Replace $b$ by $\mathbb E_\eta[(c(B)-c_*){\bf1}_{|B|\ge2}]$ and $u-1$ by $u-c_*$. Use a cheapest singleton for remaining mass. Indeed, averaging each pair's inequality against $(c_s+c_t-2c_*)\,dp$ gives total weight $\sum_{s\in A}(c_s-c_*)$ for $|A|\ge2$. Add the previous $2p\,dp$ calculation scaled by $c_*$. This proves optimality. Proportionality holds for every optimizer when $c_*>0$. If singleton cost is zero it need not be necessary.

**Adding a hard cap.** When $|A|\le k$, $2\le k\le T$, and each deployment menu has size one or at least $k$, the optimal factor under the same mean width constraint is
$$
\frac{\mathbb E_\eta[|B|(|B|-1)]}{k(\min(u,k)-1)}.
$$
Sum the pair inequalities at $D=[T]$ and use $|A|(|A|-1)\le k(|A|-1)$. To attain the bound, mix the fixed-width optimal audit above with singletons, using the former with probability $(\min(u,k)-1)/(k-1)$. This comparison concerns the deterministic transfer factor. It gives no guarantee about the number of prompt samples needed to estimate audit regret.

## 3. Minimum support for uniform deployment

Fix $3\le k\le m\le T$, uniform deployment on $m$-subsets, and let $\mathcal A$ be the **distinct** supported $k$-subsets of an audit. Set $\lambda=T-m+1$. Finite transfer requires
$$
|\mathcal A|\ \ge\ \lambda\binom T2/\binom k2 .
$$
Equality is possible iff there exists a super-simple $2$-$(T,k,\lambda)$ design, meaning every pair occurs $\lambda$ times and no two blocks share more than two systems. Uniform sampling on any such design also attains the **optimal** multiplier $\binom m2/\binom k2$.

**Proof.** For each pair $P$ consider the residual sets $A\setminus P$ of its audit blocks. No $T-m$ systems can hit them all, since the remaining $m$ systems would violate the support test. Each residual is nonempty, so there are at least $\lambda$ of them. If there are exactly $\lambda$, they are pairwise disjoint, as a shared point could hit two at once. Conversely $\lambda$ disjoint residuals suffice. Counting pair incidences gives the bound and equality characterization.

For a uniform design attaining this count, the pair probabilities are correct. Excluding $u=|[T]\setminus D|$ systems eliminates at most $u$ of the $\lambda$ disjoint residuals, so the conditional audit probability is at least $(1-u/\lambda)_+$. The deployment probability is
$$
f(u)=\binom{T-2-u}{m-2}/\binom{T-2}{m-2}.
$$
It is discretely convex by Pascal's identity, with $f(0)=1$, $f(\lambda)=0$ and zero thereafter. Thus it lies below the chord between the endpoints. This verifies all conditional inequalities. $\square$

Here the support requirement is the classical constant-row-weight $(2,T-m)$ cover-free property when $m<T$. The coverage bound, its equality structure, and the designs have strong precedents. The quantitative step is that the same construction minimizes the regret multiplier, which requires probabilities for **all** exclusions.

* For triples, the bound uses only the condition that every pair belongs to $\lambda$ distinct triples. A uniformly sampled simple design suffices whenever it exists. Ordinary pair balance at a lower index is inadequate. For the seven cyclic translates of $\{0,1,3\}$ modulo seven every pair occurs once. Against uniform 4-subsets the factor is infinite. A deployment menu can include a given pair while omitting its unique audit third.
* For $k=4$ and $T=2^r\ge8$ label the systems by distinct $r$-bit strings and audit all quartets whose bitwise XOR is zero. Every triple extends uniquely, so each pair occurs $(T-2)/2$ times. At $m=T/2+2$ this attains the support lower bound and the minimax factor. At $T=32$, uniform sampling on **1,240** quartets suffices in place of all **35,960** for the same sharp multiplier $25.5$ at $m=18$. These counts concern distinct menu support. Frozen scores already available for the whole pool allow exact evaluation by rank weights, so the example alone implies no inference speedup.

## 4. A stronger quartet bound for smaller deployment menus

For $k=4$ put $n=T-2$, $b=m-2\ge2$ and $p=b-1$. Let $g(d)=p\binom{a}{2}+a r$ when $d=pa+r$, $0\le r<p$. Finite transfer implies
$$
|\mathcal A|\ \ge\ g(n)\binom T2/6.
$$
Equality holds exactly when every pair's graph of residual edges is a disjoint union of $p$ cliques with sizes differing by at most one. Whenever this is attained, uniform audit on the blocks is minimax. The count equals the preceding bound when $p\ge n/2$, and can be larger otherwise.

**Proof.** The graph on the $n$ other systems must have an edge in every $b$-set. By [Turán's theorem](https://mathweb.ucsd.edu/~jverstra/261B-Lecture2-2017.pdf) applied to the complement, the minimum edge count is $g(n)$ with exactly the given extremal form. Sum over pairs. At equality, each $d$-subset of the other systems contains at least $g(d)$ edges by the same theorem. This lower bounds the conditional audit probability by $g(d)/g(n)$. For $d\ge b$, $g(d)/\binom db$ is nonincreasing. Indeed $g(d+1)-g(d)=a$ and $b g(d)\ge a(d+1-b)$ since $g(d)=a[p(a-1)/2+r]$. Thus $g(d)/g(n)\ge\binom db/\binom nb$, the conditional deployment probability. For $d<b$ the latter vanishes. $\square$

A Steiner system $S(3,\ell,T)$ with $\ell\ge4$ has each triple in exactly one block. Audit all quartets inside its blocks. Blocks through a fixed pair partition the other systems into groups of $\ell-2$ and induce exactly disjoint cliques, attaining the quartet theorem at $m=3+(T-2)/(\ell-2)$. For example the classical [inversive plane](https://doi.org/10.1007/s10623-026-01888-w) $S(3,5,17)$ gives 340 quartets for width 8, compared with all 2,380. No assertion is made that extremal designs exist at every parameter.

## 5. Where the contribution starts

[Gilbert, Portoleau & Spanjaard, AAAI 2020, p. 3](https://cdn.aaai.org/ojs/5569/5569-13-8794-1-10-20200512.pdf#page=3) already count top disagreements by the two winners and the alternatives below both, for a cumulative distance over menu sizes. [Baldiga & Green, 2013](https://doi.org/10.1007/s00355-011-0614-6) measure disagreement under random availability. The [posted manuscript, transpositions and Prop. 4](https://micro.econ.kit.edu/downloads/Baldiga_Assent-Maximizing_Social_Choice_8.30.11.pdf) identifies $E(P,D)$ for an adjacent swap and counts disagreements over arbitrary exchangeable widths. [Aveni, Crippa & Principi, Eq. 1](https://arxiv.org/pdf/2403.15198#page=5) allow menu-size and alternative weights. [Lanier, Polisson & Quah, Thm. 3.2](https://arxiv.org/pdf/2404.04843v3#page=25) give a fixed-marginal transport interpretation of minimum average regret. See [transport_prior.md](transport_prior.md) for the reduction.

[Kim, Lebedev & Oh](https://doi.org/10.1002/jcd.20029) construct cover-free arrays from super-simple designs and prove uniqueness for size 14-by-8, including the $T=8$ XOR example. [Park, Thms. 3.3, 3.7 and Example 3.4](https://oak.chosun.ac.kr/bitstream/2020.oak/16382/2/%ED%96%89%EC%9D%98%20%EB%AC%B4%EA%B2%8C%EA%B0%80%20%EC%9D%BC%EC%A0%95%ED%95%9C%20%EC%9D%B4%EC%A7%84%20%28w%2Cr%29-%EC%A4%91%EC%B2%A9%20%EB%B6%80%ED%98%B8%20%EC%97%B0%EA%B5%AC.pdf#page=20) gives the $r+1$ bound per group, the **same support lower bound** by counting incidences, and its attainment for 14-by-8. The $k=4$ graph count directly applies Turán's theorem. I found no primary source stating the sharp event-ratio characterization for fixed-share regret, its minimax audit law, or the probability guarantees for support-optimal designs. The step connecting these lines of work is the common price argument plus the two-row construction making a single witness event the entire fixed-share regret simultaneously under every law.

[menu_transfer_examples.py](menu_transfer_examples.py) checks the examples and compares exact finite enumeration of constrained optima with transfer for small inputs. Run it with ordinary Python 3, without optimization flags.
