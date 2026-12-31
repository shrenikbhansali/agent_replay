# An audit of targeting regret with two human grades

**Choice of question matters.** Even unlimited independent prompts with partial grades may leave same-share targeting regret unidentified. An exact, preplanned test can still rule out *large* targeting regret. At two grades per draw, the optimal worst-case detection rule below needs only sorted system shares. The share constraints are crucial. Testing total regret instead removes the advantage of focusing on frequent systems.

## Experiment

All systems are available at deployment. The judge winner $W$ is known from scores, with shares $q_a=\Pr(W=a)$. Human grades $Y_s$ are fixed per prompt and system in $[0,1]$. Drop zero-share systems for this target. Let $r$ be the number remaining. The target is
$$
L=\max_{B:\Pr(B=s)=q_s}\mathbb E(Y_B-Y_W),
$$
where the oracle $B$ can use all the grades and randomization. If $r=1$ then $L=0$. Otherwise $0\le L\le\tau_{\max}=\min(1,2(1-\max q))$. At least $(2\max q-1)_+$ mass must stay at the same identity by the union bound. Conversely the smallest possible agreement is achieved by placing the $q_a$ as consecutive intervals on a unit circle and shifting a uniform point by $1/2$. Give the new identity sole grade one on changed rows and grade zero everywhere else.

Take $q$ as known, for example from the complete score table of a fixed evaluation population. Draw independent prompts with replacement, optionally conditional on winner identity. This gives exact **design-based** guarantees for that population, with cached grades allowed. Population statements instead require fresh draws and known population shares. Estimating $q$ from a small pilot, choosing prompts by convenience, or adaptive grading without replacement needs extra analysis. Strict rankings suffice for sharpness. Upper tests also permit an independently randomized tie priority for each draw, including the corresponding probabilities in $q$.

On each draw, grade the winner and $h=k-1$ distinct challengers, $1\le h<r$. Choose stratum $a$ with probability $q_ax_a$, where $x_a\ge0$ and $q\cdot x=1$. Draw a prompt from the original conditional law given $W=a$. A passive stream has $x_a=1$. Let $p_{ab}$ be the probability of including $b\ne a$ given $a$, independent of grades and prompt within that stratum. Any $p_{ab}\in[0,1]$ with row sum $h$ is implementable. For example, use cumulative intervals of lengths $p_{ab}$ on $[0,h)$, place a uniformly shifted unit lattice, and select the intervals hit. Write $z_{ab}=x_ap_{ab}$ and
$$
G=\max_{b\ \mathrm{graded}}Y_b-Y_W\in[0,1].
$$
The maximum includes the winner. No outcome is needed to choose this design.

## Exact detection curve

Let $\mathcal H(q)$ consist of nonnegative off-diagonal arrays $H$ with **both row and column sums at most $q$**. Write $|H|=\sum H_{ab}$. For $0<\tau\le\tau_{\max}$ define
$$
d_z(\tau)=\min_{H\in\mathcal H(q),\,|H|=\tau}\langle z,H\rangle .
$$
Over all prompt populations at the given shares with $L\ge\tau$, the smallest possible $\mathbb E_{\rm audit}G$ and the smallest possible $\Pr_{\rm audit}(G>0)$ both equal $d_z(\tau)$. Equivalently the largest $L$ consistent with $\mathbb E_{\rm audit}G\le g$ is $\max\{|H|:H\in\mathcal H(q),\,\langle z,H\rangle\le g\}$. These are small capacitated transportation problems.

**Proof.** Couple the target population with an optimal reassignment $B$. Charge
$$
H_{ab}=\mathbb E[{\bf1}\{W=a,B=b\}(Y_b-Y_a)_+].
$$
Row and column capacities hold since grades span at most one. The sum is at least $L$. A sampled challenger catches each such gain with probability $p_{ab}$, so $\Pr_{\rm audit}(G>0)\ge\mathbb E_{\rm audit}G\ge\langle z,H\rangle$. Scale down to mass $\tau$ if needed.

For the reverse direction make an $H_{ab}$ mass of rows with winner $a$ and only $b$ worth one. Fill each winner stratum to mass $q_a$ with all-zero rows. Reassign the first rows to their good systems and distribute the zero rows to the remaining column capacities. Both residual totals equal $1-\tau$, with no restrictions on destinations. Thus the oracle attains every available gain, $L=\tau$, and the only positive audits reveal the unique good challenger. Their probability equals $\langle z,H\rangle$. This is simultaneous for all designs on one population. The construction can use one strict ranking per winner. Exact attainment allows arbitrary row masses. For a specified finite panel the guarantee still holds, with attainment dependent on available granularity and rankings. $\square$

**Exact test.** At a fixed $n$ under $L\ge\tau$, the count $C$ of positive gaps stochastically dominates $\mathrm{Bin}(n,d_z(\tau))$. A valid sharp worst-case lower-tail p-value is $\Pr(\mathrm{Bin}(n,d_z(\tau))\le C)$. For finer use of partial credit independently convert each gap into a Bernoulli with success probability $G$ and use that count instead. Choose one statistic in advance. Invert the test for an upper confidence bound. When $C=0$, certify $L<\tau$ if $(1-d_z(\tau))^n\le\alpha$. This is a guarantee on the probability of a false certificate when the prescribed rule is followed. It does not predict how often that certificate will be earned.

**Finite panels without repeated prompts.** For a fixed design and equally weighted finite rows with strict winners, the zero-event rule remains valid when drawing a uniform sample of $n$ distinct rows from the natural stream. Let $u_i$ be the conditional probability of no detection on prompt $i$. With independent challenger randomization the clean probability is the average product of $n$ distinct $u_i$. This is at most $(\mathrm{mean}_i\, u_i)^n$ by the elementary symmetric-mean inequality. One proof smooths any two entries at fixed sum, increasing or preserving every elementary symmetric sum since the product of the two entries increases. For targeted strata one may draw an independent list of winner identities with probabilities $q_a x_a$ and draw distinct prompts within each stratum **when enough rows are guaranteed**, e.g. $n$ does not exceed any sampled stratum size. Apply the same inequality inside each stratum, then average over the independent stratum list. The argument applies to the zero count only. Silently discarding exhausted strata would change the experiment.

**Unknown population shares.** A simple conservative alternative is to get simultaneous upper bounds $q_a\le u_a$ for **all** systems from an independent score-only pilot, with failure probability $\beta$. One option is the empirical share plus $\sqrt{\log(r/\beta)/(2N)}$ clipped at one for a pilot of $N$ iid prompts, with $r$ counting all potential winners. Keep all such systems, even those unseen. In the detection LP replace row and column capacities by $u$, preserving the mass $\tau$. On a natural stream use $z_{ab}=p_{ab}$. For a preselected winner sampling distribution $\rho$ use $z_{ab}=\rho_a p_{ab}/u_a$ whenever the conditional sampler exists, since the true multipliers are at least these large. This relaxed minimum lower bounds the actual detection chance on the pilot coverage event. Testing at level $\alpha$ then costs at most $\alpha+\beta$ overall. Choosing a stratum with zero true probability is infeasible, so use the natural stream if conditional sampling cannot be guaranteed. The closed-form sharp design assumes known shares.

## Which challengers and which prompts?

The optimal design maximizes $d_z(\tau)$ for a **prespecified** threshold. By bilinear minimax it guarantees
$$
d^*(\tau)=\min_{H\in\mathcal H(q),\,|H|=\tau}
\begin{cases}
\sum_a \operatorname{top}_h(H_{a,\cdot}) & \text{natural draws},\\
\max_a \operatorname{top}_h(H_{a,\cdot})/q_a & \text{selectable winner strata},
\end{cases}
$$
where $\operatorname{top}_h$ sums the largest $h$ entries. For fixed $H$ this is the best response, inspecting the largest entries in each row and optionally concentrating on the best stratum. A compact LP obtains a saddle-point design.
$$
\max_{\lambda,u,v,x,z}\ \lambda\tau-q\cdot(u+v),\quad
u,v,x\ge0,\quad q\cdot x=1,\quad
z_{ab}+u_a+v_b\ge\lambda,\quad
0\le z_{ab}\le x_a,\qquad \sum_{b\ne a}z_{ab}=h x_a.
$$
All edge constraints are for $a\ne b$. Set $x=\mathbf1$ for natural draws. This follows by dualizing the minimization defining $d_z$. The gain from oversampling some winner identities uses the **original** $q$ in the target.

**Sharpness against adaptive clean audits.** A least favorable $H^*$ in the minimax display defines binary rows as above, with no informative side variables within a stratum. Before each independent draw, every permissible design has detection chance at most $d^*$ on that population. Even an adaptive challenger sequence can only find the good system if it occurs on its all-zero path of at most $h$ challengers. The chance of seeing only zero grades through $n$ draws is at least $(1-d^*)^n$. Thus no policy in this fresh-prompt experiment that always certifies after $n$ all-zero draws can improve the optimized bound. This statement allows retargeting between draws. It concerns audits that include the winner and deterministic certification on all-zero transcripts. Other power objectives, revisiting the same rows, and arbitrary protocols that can omit the winner differ.

**Uniform benchmark.** Natural prompts with uniform challengers yield $d_z=h\tau/(r-1)$ at any $q$. At uniform shares this is optimal even with selectable strata, by taking $H_{ab}=\tau/[r(r-1)]$. A uniformly drawn $k$-set without anchoring on the winner gives only $\tau k(k-1)/[r(r-1)]$ via the two-winner retention argument in [menu_transfer.md](menu_transfer.md), using the ordinary within-set judge winner and a frozen order. This is worst-case sharp at the given $q$ if rankings may vary. In the binary construction place each sole good system second, so only sets containing it and the first-ranked system yield a gap. If the target changes to **total** regret, a sole good challenger need not respect column quotas. Taking $H_{ab}=\tau q_a/(r-1)$ then establishes optimality of uniform challengers at every $q$.

### Closed form at two grades, with selectable winner strata

Sort $q$ in descending order and put $Q_b=\sum_{j\le b}q_j$. Then
$$
\boxed{\displaystyle d^*(\tau)=\max_{1\le b\le r}
 \left\{\frac{\tau-1+Q_b}{b-Q_b},
 \frac{\tau-2+2Q_b}{(b-1)Q_b}\right\},}
$$
omitting the second expression at $b=1$. Let $D$ be the maximizing prefix of length $b$. For the first expression take $A$ to be all systems. For the second take $A=D$. Draw a distinct ordered pair $(a,s)\in A\times D$ with probability proportional to $q_a$. Then draw a prompt with winner $a$ and grade $a,s$. Computing the rule requires sorting and one scan.

**Proof.** At $h=1$, a bound $d$ on the adversary's best-response exposure means $H_{as}\le d q_a$ on every edge. Route $\tau$ flow from winner rows to challenger columns with these edge capacities and row and column capacities $q$. The max-flow min-cut theorem gives exactly the inequalities
$$
\tau\le 2-q(A)-q(D)+d\big(|D|q(A)-q(A\cap D)\big)
$$
for every source-side set of rows $A$ and sink-side set of columns $D$. Zero denominators impose only feasibility. For fixed $D$ and $b=|D|$, put $y=q(A\cap D)$ and $z=q(A\setminus D)$. The ratio is $(y+z-c)/((b-1)y+bz)$ with $c=2-\tau-q(D)\ge0$. For positive numerators it is nondecreasing in $y$, so include all of $D$. Then the derivative in $z$ has constant sign, so take none or all of the remaining rows. Each resulting expression increases with $q(D)$, so a prefix suffices. Conversely every $H$ must send at least $\tau-2+q(A)+q(D)$ across that rectangle. The stated sampling law exposes each unit there at the common rate $1/(bq(A)-q(A\cap D))$, attaining the bound. $\square$

**An exact synthetic comparison.** Take $q=(.50,.45,.03,.01,.01)$ and $\tau=.20$. At $\alpha=.05$, if every sampled gap is zero, the following designs certify $L<.20$. Numbers count grades requested before caching. The test inspects raw grade gaps throughout.

| Design | Worst detection at $\tau$ | Prompt draws | Grades |
|---|---:|---:|---:|
| Random pair, ordinary within-pair winner | 1/50 | 149 | 298 |
| Winner plus uniform challenger | 1/20 | 59 | 118 |
| Winner plus optimized challenger, natural prompts | 1/8 | 23 | 46 |
| Optimized prompts and challenger | 1/7 | 20 | 40 |
| All five grades | 1/5 | 14 | 70 |

The winning two-grade design uses $A$ equal to all systems and $D=\{1,2\}$. It deliberately ignores rare challengers because only $.05$ of a same-share allocation can go to them. For the natural-prompt optimum take the other leader if a leader wins, and either leader uniformly otherwise. At uniform shares and small $\tau$, full grading can instead win on total grade cost. The advantage of sparse audits is conditional on shares, a threshold, per-prompt grading limits, and access to the requisite conditional draws.

## Prices, fitting, and anytime inference

A positive unadjusted gap need not imply targeting regret. For prices $p\in[0,1]^r$ set $Z=Y-p$, $D(p)=\mathbb E[\max_s Z_s-Z_W]$ and let $G(p)$ be this gap restricted to graded systems. The [transport dual](transport.md) gives $L=\min_p D(p)$ with this normalization at full deployment. For natural prompts and uniform challengers, $a=h/(r-1)$ gives
$$
aL\le aD(p)\le\mathbb E G(p)\le D(p),\qquad 0\le G(p)\le2.
$$
The lower bound follows by retaining one adjusted maximizer. A fixed price learned on independent data is valid. Sequentially choosing a price **before each fresh prompt** is valid too.

* **Upper certificate.** For predictable $p_i$, under $L\ge\tau$, $\mathbb E[G_i(p_i)/2\mid\text{past}]\ge a\tau/2$. More generally take any $X_i\in[0,1]$ with a predictable lower mean bound $d_i$ under this null, for example $G_i$ with the raw design bound above. The product $\prod_i(1+\beta_i(d_i-X_i))$, with predictable $0\le\beta_i\le1/(1-d_i)$ for $d_i<1$, is a nonnegative supermartingale starting at one. Crossing $1/\alpha$ rejects at any stopping time by Ville's inequality. Choosing the largest bet gives the clean test when every gap is zero. For nonzero gaps use smaller bets or a precommitted mixture. A simple predictable price update projects $p_i+\gamma_i(e_{b_i}-e_{W_i})$ onto the box after seeing the draw, with $b_i$ an adjusted winner among graded systems. Its efficiency depends on how well the fitted prices transfer to unobserved challengers.
* **Lower certificate.** For fixed $n$ on the natural stream, $\widehat l=\min_{p\in[0,1]^r} n^{-1}\sum_iG_i(p)$ is a small LP. With probability at least $1-\alpha$, $L\ge\widehat l-\sqrt{2\log(1/\alpha)/n}$. Indeed the empirical minimum lies below the empirical value at the single fixed true minimizer $p^*$, whose mean is at most $L$. Apply one-sided Hoeffding there. No uniform fit penalty enters this direction. A two-sided interval needs a total error allocation.
* **Fitting failure.** With two systems and equally frequent winner identities, let the winner always be worth zero and the other one. Then $L=1$. For a fixed price vector in the box the probability of no adjusted violation in five independent full rows is at most $1/32$. If all five winners are identical, fitting prices to the same draws can price their challenger one unit higher and remove every gap. This happens with probability $2/32>.05$. Using the fixed-price clean threshold after fitting is invalid.

### Exact fixed-price refinement for one challenger

At $k=2$, a stronger lower bound on $\Pr_{\rm audit}(G(p)>0)$ under $L\ge\tau$ is also an LP. For winner $a$, alternative assignment $b\ne a$, and signed raw gain $t=Y_b-Y_a\in[-1,1]$, set
$$
c_{ab}(t)=z_{ab}{\bf1}\{t>p_b-p_a\}
+\sum_{s\ne a,b}z_{as}{\bf1}\{t>1+p_s-p_a\}.
$$
For $a=b$ use $t=0,c=0$. Minimize $\sum f_{abt}c_{ab}(t)$ over nonnegative masses whose $a$ and $b$ marginals each equal $q$ and with $\sum f_{abt}t\ge\tau$. Retain just the endpoints and the displayed jump thresholds within $[-1,1]$. Rounding any $t$ upward to the next threshold preserves its cost by strict comparison.

For each $t$ the largest feasible winner grade is $1-\max(t,0)$, the alternative then has grade $1-\max(-t,0)$, and all other grades can be zero. This simultaneously minimizes violation probability against every challenger. It gives the displayed cost because the price span is at most one. Any feasible population with $L\ge\tau$ supplies a coupling to its optimal assignment. Conversely every LP solution realizes a population by the constructed grades with a feasible reassignment gaining at least $\tau$. Thus this is the exact worst detection probability at the chosen prices. It can replace $d_i$ for predictable designs and prices using the *indicator* of a positive adjusted gap. The raw design proof does not apply unchanged to arbitrary prices.

## Boundaries and related work

[Aslam, Popa & Rivest, §12](https://www.usenix.org/legacy/event/evt08/tech/full_papers/aslam/aslam_html/) already optimize detection against worst-case hidden errors through audit games. [Chou & Yang](https://arxiv.org/abs/2612.38814) give LP designs and rounding for shared evidence. [Waudby-Smith & Ramdas](https://arxiv.org/abs/2010.09686) develop confidence sequences by predictable betting. The differentiating step here is the exact reduction of the worst hidden **share-preserving improvement** to a subcoupling with both endpoint capacities, which yields the two-prefix design. No claim of novelty attaches to minimax duality, max-flow min-cut, or the betting machinery.

See [the limits note](menu_audit_limits.md) for why a clean upper test can work even when precise estimation is impossible. [menu_audit.py](menu_audit.py) verifies the numerical example, primal and dual LP solutions, the two-prefix formula, and small partial-identification cases. It uses SciPy for LP search and checks the small synthetic witnesses by rational arithmetic. Run with ordinary Python, e.g. `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rank2/menu_audit.py`. It is a research example, and rejects a result if its rational recovery fails.
