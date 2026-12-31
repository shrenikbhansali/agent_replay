# Independent mathematical audit of the schedule game

The stated diameter, regret upper bound and both affine constructions check out. The **simultaneous attainment under exact pair constraints** carries the main mathematical content. The minimax step alone is an elementary decision-theoretic consequence of bounded utility ranges. A finite roster need not support the extremal payoff vectors, and ordinary pair exposure does not force any positive regret on a particular dataset.

Two scripts require only the standard library. Run `python -B -m rank2.game_audit` for independent example checks and numerical certificate tests, and `python -B -m rank2.size_game` for additional exact-size constructions. The latter includes four-judge examples at 20 and 31 systems. The checks use synthetic inputs only.

## Regret, equality and prior work

Let the feasible schedule set be compact, independent of questions, and let the judge use a fixed total order on each question for every menu. The challenger observes the distribution of menus and chooses one judge for the distribution. A fixed mixed strategy is chosen without that information. The schedule maximizer can know the probabilities assigned to judges but must act before seeing the realized judge. If the judge could vary with a menu, or if a listwise model's ordering changed with the menu, the following certificate would require a separate argument.

Write $a_i=\min_d V_i(d)$ and suppose each judge has range at most $\Delta>0$. The threshold argument in [sharp_game.md](sharp_game.md) is valid. The same proof needs only a known interval $[a_i,a_i+\Delta]$ for each judge. In particular one can obtain $a_i$ **without an LP** by averaging the grade-weighted guaranteed masses $[p-(r-1)b]_+$ from [exposure.md](exposure.md), with $p=k/t$ and $b=k(k-1)/(t(t-1))$. The remaining mass is exactly $\tau(t,k)$, so these lower endpoints give the same universal guarantee using $\Delta=\tau$. A judge with uniformly great utility and a second uniformly poor one show why a uniform mixture need not give the guarantee. For example, put all eight good names before all eight failures for the first judge and reverse this order for the second. At the uniform distribution of quartets the gap is $1-2\binom84/\binom{16}4=12/13$, so the uniform judge mixture can lose $6/13$.

**Alternative proof and equality criterion.** Finite minimax over vertices gives $R=\max_q[\mathbb E_q V_J(D)-\max_i\mathbb E_q V_i(D)]$ for a joint law of recommendation $J$ and schedule $D$. Write $p_i=\Pr(J=i)$, $v_i=\mathbb E V_i(D)$, and $m$ for the number of judges. Compare the best fixed judge with an independent draw from $p$. This gives
\[
R \le \sum_i\mathbb E[(1_{J=i}-p_i)(V_i-a_i)]
\le \Delta\sum_i p_i(1-p_i)
\le \Delta(1-1/m)
\]
at an optimal $q$. For $m>1$ equality holds **iff** all $a_i$ coincide and for each $i$ there exists a feasible $d_i$ with $V_i(d_i)=a_i+\Delta$ and $V_j(d_i)=a_j$ for every $j\ne i$. Indeed the last equality requires $p$ uniform. The middle equality forces the indicated simultaneous endpoints almost surely conditional on each recommendation. The first forces $v_i=a_i+\Delta/m$ equal across $i$. Conversely mix these schedules uniformly with their indicated recommendations. In particular obtaining large marginal ranges for many judges is insufficient on its own.

There is an exact diagnostic of proximity to the bound. For any joint law, put $L=\mathbb E V_J-\max_i v_i$, $u_i=1/m$. Then
\[
\Delta(1-1/m)-L=\Delta\|p-u\|_2^2+
(\max_i v_i-p^\top v)+
\sum_i\mathbb E\!\left[
1_{J=i}(1-p_i)(a_i+\Delta-V_i)
+1_{J\ne i}p_i(V_i-a_i)\right].
\]
All three terms are nonnegative. This identifies the cost of a concentrated recommendation distribution, the gap to the best fixed comparator, and slack at the required simultaneous extrema. A nearly maximal result requires all three to be small. For two judges an even simpler check is available. If $A=\sup(V_1-V_2)_+$ and $B=\sup(V_2-V_1)_+$, then $R=AB/(A+B)$, interpreted as zero at $A=B=0$, by balancing the two losses.

**Prior art.** [Stoye, Econometric Theory 23 (2007), 190–199](https://doi.org/10.1017/S0266466607070089), [author manuscript pp. 3–5, Proposition 1](https://stoye.economics.cornell.edu/docs/ManyTreatments.pdf#page=3), studies exactly the interval decision problem when each action can reach its upper endpoint simultaneously with all other lower endpoints. His threshold candidate specializes to the formula in the note under equal interval lengths. His proposition distinguishes other cases, so do not call that candidate the minimax strategy for arbitrary shifted intervals. For example, take unit widths and lower endpoints $(0.6,0,0)$ and rescale all payoffs by $1/2$ to fit $[0,1]$. The threshold mixture has positive weight on the last two actions and loses more against their high states than the pure first action's worst loss. At equal endpoints symmetry gives the value immediately. [Mastin, Jaillet and Chin, pp. 2–6](https://web.mit.edu/jaillet/www/general/rand_mmr_final.pdf#page=2) already treat randomized minimax regret, linear programming, separation and an adversary who sees the strategy distribution. The LP formulation is standard once the uncertainty polytope is specified.

The one-judge lower mass is a union bound, and the two-moment count laws are instances of the classical moment problem for the probability of a union, e.g. [Kwerel (1975)](https://www.cambridge.org/core/journals/advances-in-applied-probability/article/abs/bounds-on-the-probability-of-the-union-and-intersection-of-m-events/9D7D1A574FA41363128F22C6F32737E7). The distinguishing question asks whether the extreme states coexist under **one shared grade table and roster with exact exposure of every named pair**. The affine examples achieve this even with resolvable schedules and extra rank or contingency controls. The additional witnesses below apply at the observed roster sizes with fractional designs. I found no prior matching that constrained realization.

## Exact-size constructions

All schedules here are fractional distributions over four-name menus. Uniformly and independently pick distinct elements inside each class, conditional on the class counts. Label the classes $i$ with sizes $n_i$, and write $N_i$ for the count in a menu. The exact check is
\[
 E N_i=4n_i/t,\qquad
 E[N_i(N_j-1_{i=j})]=12n_i(n_j-1_{i=j})/[t(t-1)].
\]
These equations are sufficient for the desired named exposures. They do not imply a decomposition into five-round schedules. The constructions below use deterministic strict orders inside the indicated groups.

| Systems | Judges | Utility on own schedule | Utility on another schedule | Minimax regret |
|---|---:|---:|---:|---:|
| 16, affine, [sharp_game.py](sharp_game.py) | $m=2,\dots,7$ | $19/20$ | $14/20$ | $(1-1/m)/4$ |
| 20, fractional, two binary items | 2 | $12/19$ | $7/19$ | $5/38$ |
| 31, fractional, two binary items | 2 | $20/31$ | $11/31$ | $9/62$ |
| 20, fractional, one binary item | 4 | $1$ | $14/19$ | $15/76$ |
| 31, fractional, one binary item | 4 | $83/155$ | $38/155$ | $27/124$ |

Every row uses identical ranked grade words across judges on each item. Uniform subsets at every width therefore offer the same mean utility across judges. Subfamilies of the four-judge witnesses also suffice for two and three judges. Separate three-judge tables provide additional realizations.

### A common two-judge family

Divide the roster into four classes $(C,A,B,F)$ of sizes $(a,b,b,r)$. On item one the first three classes succeed. The orders are $C,A,F,B$ and $C,B,F,A$ with a common ordering inside each class. Start from a law that always hits $C\cup A$, takes at most two from $C\cup B$, and takes some $F$ whenever missing $C\cup B$. Exchange $A,B$ to obtain the second schedule. Both judges then have identical full winners. The first judge scores one in its favored schedule. The second loses exactly the probability of missing its band. For item two swap the orders between judges and complement all grades. This preserves the gap, gives every system mean grade $1/2$, and puts full and all uniform-width utilities at $1/2$. It also creates opposite sharp scaling gains. The affine example's equality of the grade-conditioned pair tables between judges is an additional property that this swap need not satisfy.

The following algebraic recipe covers $t\in\{13,16,17,18,19,20,21,22,23,25,26,28,29,31,32,34,37,40\}$. Let
\[
 u=(t-1)/3,\quad s=\lfloor u\rfloor+1,\quad e=u-s+1,\quad
 a=\lceil(t+2)/9\rceil,\quad b=s-a,\quad r=t-a-2b.
\]
In units of $1/D$ where $D=t(t-1)/12$, define
\[
 P=D-se-\binom{s}{2},\quad
 y=b(1-e),\quad w=b(u-b)/2,\quad
 z=\{b(u-1)/2-P\}/2,\quad h=\{b(b-1)-6z-w\}/2 .
\]
Each word lists the counts of $C,A,B,F$ in that order. Omitted words have mass zero.

| Pattern | Unnormalized mass | Pattern | Unnormalized mass |
|---|---:|---|---:|
| 0103 | $P-z$ | 0301 | $z$ |
| 0112 | $be$ | 0121 | $\binom b2$ |
| 1003 | $ae$ | 1012 | $ab-y+h$ |
| 1111 | $y-2h$ | 1210 | $h$ |
| 2002 | $\binom a2-w/2$ | 2200 | $w/2$ |

To derive this table, force $N_C+N_B\le2$. In the stated units, the count pairs $(N_C,N_B)=(2,0),(1,1),(0,2)$ must have masses $\binom a2,ab,\binom b2$. The two singleton patterns have masses $ae,be$, leaving $P$ at zero. Fill $N_A$ as follows. On $(1,0)$ and $(0,1)$ use zero and one, on $(0,2)$ use one, on $(2,0)$ use zero or two, and on $(0,0)$ use one or three. On $(1,1)$ allow zero through two. The mixed moments with $B,C$ force total $A$ counts $y,w$ on $(1,1),(2,0)$ respectively. The first moment for $A$ fixes $z$, and its second factorial moment fixes $h$. Moments involving $F$ follow by fixed size. Feasibility requires nonnegative masses and enough members of each class, checked exactly for each stated $t$ in [size_game.py](size_game.py). The miss probability $P/D=1-4s/t+\binom{s}{2}/D=\tau(t,4)$ because $s$ is a maximizing band size for the summed common mass. When $u$ is integral the two adjacent sizes tie. The formula need not work for larger rosters.

For a shorter stand-alone witness at 31, take $(6,5,5,15)$ and unnormalized masses $(3,3,12,1,3,9)$ on $(2200,2002,1012,0220,0121,0103)$, divided by 31. This is an alternative to the algebraic recipe.

### Four judges at each size

The class labels are the six pairs, four triples and four singletons of $\{0,1,2,3\}$ in lexicographic order within each size, then the empty label. A judge's band consists of names whose label contains its index. The favored judge is index 0 in the stored table. To obtain a distribution favoring any specified index, uniformly permute all labels subject to sending 0 to that index. The same grades and rankings serve every schedule. The [exact verifier](size_game.py) checks each resulting probability, every pair of classes and all 16 utilities per size. The compact count tables were discovered using small linear feasibility problems over synthetic class patterns. Their validity is independent of any optimization software.

* At $t=20$, each nonempty class is a singleton success, and the empty class contains six failures. Rank the seven members of the band first, then failures, then remaining successes. For the favored judge, a band member is always present. Each other judge sees at most two band members and encounters a failure whenever its band is absent. Each such judge misses its band with probability $5/19$ by the moment equations.
* At $t=31$, each pair class has two failures, each triple class has one failure, each singleton class has two successes, and the empty class has seven successes. Rank one's own two private successes first, then one's nine band failures, then all remaining successes, then the remaining failures. The first two positions always contribute $2(4/31)-2/155=38/155$. The **favored judge** now sees at most two band members, missing its band with probability $9/31$. Such menus always contain a success. Every other judge always hits its band. This reverses which band property favors a judge. All four grade words equal $1^2 0^9 1^{13}0^7$ in run notation.

In both cases each utility range reaches the universal diameter for that size, forcing the exact lower and upper endpoints. The conditional schedule table gives the simultaneous extrema required by the equality criterion. The single-item examples make some historical systems perfect, so they concern only the price of missing schedule information within the fixed judge roster. The numerical sizes are algebraic examples independent of the questions or measured utilities on any real panel.

### General fractional diameter, one judge

The count construction in [exposure.md](exposure.md) §5 extends to nonintegral $u=(t-1)/(k-1)$. Take $s=\lceil u\rceil$, $\ell=\min(s,k)$, $\mu=sk/t$ and $\nu=s(s-1)k(k-1)/[t(t-1)]$. Assume $s,k\ge3$, $t-s\ge k$, $\nu\le \ell(\mu-1)$. With $\tau=1-\mu+\nu/2$, take the two laws

* $N=0,1,2$ with probabilities $\tau,\mu-\nu,\nu/2$.
* $N=1,2,\ell$ with probabilities $1-y-x,y,x$ where $x=2\tau/[(\ell-1)(\ell-2)]$ and $y=\mu-1-(\ell-1)x$.

Both have mean $\mu$ and factorial moment $\nu$. The display assumptions imply $y\ge0$, and $\nu\le\mu$ follows from $s-1\le u$, so $\mu\le2$ by $\tau\ge0$ and $1-x-y\ge0$. The moment inequality holds automatically for $s\ge k$ by $(t-s)((k-1)s+1-t)\ge0$. For $s\le k$ it is equivalent to $(s-1)k\ge t-1$. When $u$ is integral one can use $s=u+1$ as in the original note. For quartets this proves exactness for **every** $t\ge7$, using $s=3$ at $t=7,8,9$, $s=4$ at $t=10$ and $\lceil u\rceil$ thereafter. At $t=4,5,6$ the pair equations already determine the menu law by looking at excluded sets of size at most two, making regret zero. In particular the simple bound is loose at $t=6,k=4$.

## Proof and implementation checks

* **Affine examples.** I generated lines using the span of each pair of points in $\mathbb F_4^2$, independently of the row formulas. The one-question counts, 64 translated winner frequencies and two multi-judge payoff tables check out. In the four-judge family the bad names are fixed. Equal counts of pair preferences therefore suffice for equality of their grade-conditioned pair histograms. Cycling the first row makes each good name a top-four choice on a third of items. Reversal fixes the average ordering of a pair in the same tier. For good names in different rows the two choices of those rows as the first one cancel in pair counts. No claim about maximality of the seven-judge example is warranted. The general parabola construction also works in characteristic two because any nonvertical line gives a nonzero quadratic equation.
* **Exposure and immunity.** The first two rank weights are fixed. Equation (2) follows by summing the positive linear lower masses and using total variation. In §1 explicitly assume singleton balance where pair balance has yet to be imposed. Use $p_r$ for a nonuniform exposure vector. The replacement conditional expectation requires $k<t$. The local eight-layout placement does isolate one line. The other two original endpoints force the horizontal line when selected, and the three cases with two partners are excluded as stated. The nullspace induction has the required unused point when $t-k>d$. The adjacent-rank construction uses exactly $k-1$ names after rank $r+1$ and hence works through $r=t-k$. These implications require a single menu-consistent total order.
* **Variance.** The size-four intersection classes of a second menu against a fixed first one have sizes $495,880,396,48,1$. Taking the second line with replacement gives weights $(3,16,0,0,1)/20$. Binomial inversion gives the centered unprojected coefficients $(2,-5,8,154)/(3300N)$ at orders 1 through 4. After projection the first two vanish. The pair Gram entries $91,13,1$ give the implemented factors $66,12,78$. The triple-load eigenvalue on the residual is 10, so the two exact constants are $154/3300$ and $234/3300$. Products of three and four disjoint coordinate differences give the stated equalities. The broader invariant subspace machinery is standard, see [Filmus on functions on a slice](https://www.ias.edu/sites/default/files/math/csdm/14-15/Filmus2015.pdf#page=1). The random two-layout rule requires a positive bound $B$. If variation is identically zero use either layout.
* **Computation.** The stable order and the historical-position coordinates in [round_variance.py](round_variance.py) match [round_fit.py](round_fit.py). Independent redraw per item uses squared item weights, distinct from sharing one permutation. Summing group influences before computing the norm handles repeated group IDs across panels. The linked standard error pertains only to the uniform-menu mean with policies fixed. The reported analytic transfer is conditional on two empirical payoff tables, with no inference about the population covariance or the selected extremes. A common permutation across panels acts on historical positions, which can refer to different names.
* **Checks run.** The original sharp-game and exposure scripts, all five synthetic variance tests, and the two independent scripts passed. I also tested the isolated numerical routines from [gap_game.py](gap_game.py) against the exact checker on small synthetic $(t,k)=(4,4),(6,3),(8,4),(6,2)$. No archive reader, promoted result, private row or actual optimization job entered this exercise.

## Exact interpretation of LP witnesses

The LP sign conventions, row generation, adversarial recommendation mix and per-judge dual violation correction in [gap_game.py](gap_game.py) are valid. Its verifier accepts approximate feasibility. Even a tiny pair imbalance on a nominally feasible lower witness does not logically imply a lower bound for exactly feasible laws. Similarly, a mixed strategy or dual accepted within tolerance benefits from exact rechecking. This matters if a paper uses the word *certificate*.

Call `rank2.game_audit.certify(U, z)` on the very same menu-by-judge matrix and `z = solve(U,t,k)`. The function checks the input digest, interprets the represented numbers as exact rationals, normalizes the probabilities, repairs each schedule and recomputes both endpoints with integer arithmetic. Its lower and upper output floats round outward. String fields preserve the exact rational values. `joint_l1_bound` bounds the effect of the repair on any fixed held-out recommended-minus-comparator payoff in $[-1,1]$. It includes normalization of the recommendation masses. This is a worst-case allowance for probability correction only. It does not cover the arithmetic used to create $U$, floating evaluation of the original held-out contrast, sampling variation or performance of a newly fitted game. The ordinary float verifier remains useful for checking the trace and stored diagnostic fields.

**Why repair works.** Let $A$ be the pair-by-menu inclusion matrix, $w$ a normalized probability vector and $r=b-Aw$, so $\sum r=0$. Set $R_i=\sum_{j\ne i}r_{ij}$,
\[
 \alpha=\binom{t-4}{k-2},\quad \beta=\binom{t-4}{k-3},\quad
 \gamma=\alpha+(t-2)\beta,\qquad
 x_{ij}=\big[r_{ij}-\beta(R_i+R_j)/\gamma\big]/\alpha .
\]
This formula applies for $3\le k\le t-2$. The star sums of $x$ equal $R_i/\gamma$. On zero-sum vectors $AA^\top$ multiplies a coordinate by $\alpha$ and adds $\beta$ times its two star sums. This follows by counting common supersets of two identical, overlapping or disjoint pairs. Hence $q=w+A^\top x$ is exactly balanced and sums to one. For $h=\max(0,-\min q)$ and $M=\binom tk$, $(q+h\mathbf 1)/(1+Mh)$ is feasible since the added constant is proportional to the uniform distribution. For pairs or complements of size at most one, use the unique uniform law. Recomputing the minimum recommendation advantage against the fixed judges gives the lower bound. Normalizing the deployer's mix and adding the largest positive dual violation to each corresponding objective gives the upper bound, since menu mass sums to one.

Finally, the fractional LP permits schedules that may have no realization as one resolvable design. Its upper bound also applies to any restricted family. To lower-bound regret under a restricted family, every recommended schedule in the witness needs to be legal for that family. In particular a number for the unrestricted LP does not by itself lower-bound the regret of the affine-only game.
