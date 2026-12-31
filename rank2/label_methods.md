# Finite label costs – priority and mathematical review

## What to claim

Lead with the **cost of making all deployment decisions versus estimating all contrasts on the same finite arrays**. Secondary claims are the exact worst cross-judge envelope and the estimator-independent risk characterization for a given matrix. I found no direct predecessor proving the combined finite $N,T,J$ laws in [the decision note](label_decision.md) or the common-marginal convex bound $\Gamma_*$ in [the design note](label_theory.md). Several subclaims have close or exact predecessors.

* **Simultaneous log cost.** [Fitas, Theorem 2](https://arxiv.org/pdf/2608.21496v2#page=3) has the single-curve $\log T$ label factor with maximum outside expected squared loss. [Sarkar and Baichoo, Proposition 2](https://arxiv.org/pdf/2609.40190v1#page=3) already have the full deterministic-cap simultaneous label rate $\delta^{-2}(1+\log T)\log((1+\log T)/\alpha)$ for fresh questions. Their [Appendix B.1–B.2](https://arxiv.org/pdf/2609.40190v1#page=20) uses the same disjoint scales, product prior, posterior factorization under adaptive sampling and absolute log-odds bound. Attribute explicitly. Their other fixed-list theorems target repeated generation on listed questions. Here the grades on a finite, already-scored pool are fixed and one purchase serves many policies. [Heinrich, Theorem 4.5, (112)](https://arxiv.org/pdf/2306.13471#page=25) at $p=q=\infty$ already gives expected maximum absolute error of order $\min(1,\sqrt{r\log(1+r)/b})$ below a constant census fraction, for $r$ disjoint finite row means, even with adaptive point evaluations. This anticipates the full-budget case. It does not state the all-budget high-confidence theorem.
* **One-budget adaptive advantage.** The factor $\log J$ at constant confidence is classical. See [Agarwal et al., Theorem 4 with one round and one winner, Corollary 2](https://proceedings.mlr.press/v65/agarwal17c.html), [Maiti et al.](https://proceedings.mlr.press/v336/maiti26a.html) for linear bandits, [Liu et al.](https://cdn.aaai.org/ojs/4348/4348-13-7395-1-10-20190706.pdf#page=4) for finite-list median elimination, and [Chen, He and Zhang](https://arxiv.org/abs/2504.11866) for retaining a shortlist. The interesting part here is how joint decisions recover part of the lost logarithm as precision increases. Use the moving quadratic centers and shared screening to explain why. At the claimed order, replacing $\delta^{-1/2}$ inside the logarithm by any fixed positive power changes constants only.
* **Several decisions.** [Gabillon et al.](https://proceedings.neurips.cc/paper/2011/hash/c4851e8e264415c4094e4e85b0baa7cc-Abstract.html) allocate a budget across tasks. [Scarlett et al.](https://doi.org/10.1109/ISIT.2019.8849327) allow overlapping arm sets. [Chen et al.](https://proceedings.mlr.press/v258/chen25b.html) seek a best arm per coordinate from fresh vector observations, with asymptotic fixed-confidence bounds. A single slot here gives a deterministic contribution to all judge-budget values, and the admissible vectors are constrained by rankings.
* **Design and active learning.** With measurement set $\{e_i\}$ and targets $\{P_{jk}\}$ the measurement geometry is a direct specialization of [Fiez et al.](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8ba6c657b03fc7c8dd4dff8e45defcd2-Abstract.html). The objective in $V_*$ is the contrast design norm $a^\top\mathrm{diag}(p)^{-1}a$ minus $\|a\|_2^2$ with $p_i\le1$. Compare [Gaussian-width designs](https://proceedings.neurips.cc/paper_files/paper/2020/hash/75800f73fa80f935216b8cfbedf77bfa-Abstract.html) for controlling joint errors and [ACED](https://arxiv.org/pdf/2105.06499#page=4) for pool-based binary labels. Classification excess loss is itself a signed label sum supported on disagreements. For direct ranking comparisons retain [Schnabel et al.](https://arxiv.org/pdf/1604.07209#page=5). Pivotal rounding is [Deville and Tillé's](https://doi.org/10.1093/biomet/85.1.89) splitting method. See also [Wu et al.](https://arxiv.org/abs/2601.20251v4) for adaptive finite-benchmark inference with historical model information and asymptotic coverage.
* **Unbiased minimax risk.** [Aronow and Lopatto, Theorems 1–3](https://arxiv.org/pdf/2605.20572v1#page=3) give precisely the single-row $V(p)/4$ lower bound using interval radii $|a_i|/2$, midpoint Horvitz–Thompson and the optimal independent design under an expected budget. State the extension to outcome-adaptive acquisition, all rows sharing $p$, and a deterministic cap. The two-point example proves the sharp factor relative to the lower program, without proving any unavoidable factor-two loss relative to an optimal adaptive algorithm.
* **Unrestricted risk.** [Ma et al., (40)–(41)](https://arxiv.org/pdf/2101.07781#page=23) already pair residual $\ell_1$ with a weighted Euclidean norm and dual testing in iid off-policy evaluation with a known behavior distribution. [Karwa and Airoldi, §4.1 and Appendix C](https://arxiv.org/pdf/2611.08560v2#page=17) use missingness and random signs for unrestricted design-based estimators. [Hull](https://arxiv.org/abs/2608.09812v4) gives exact minimax results in bounded treatment designs. [Chen, Valiant and Valiant](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d34a281acc62c6bec66425f0ad6dd645-Abstract.html) and [Brown-Cohen](https://papers.neurips.cc/paper_files/paper/2021/hash/e92b755eb0d8800175a02a35c2bf44fe-Abstract.html) work with externally specified sampling laws and compare against semilinear estimators. A [December 27 Hexagon preprint contributed by Saklad](https://hexagonmath.org/2612.09544v1) claims a $\pi/2$ comparison with unrestricted estimators under exogenous designs, including several targets under quadratic loss. The platform marks it primarily AI-generated with no claimed human understanding. Treat it as a priority flag only. The distinction for $\Gamma_*$ is joint optimization of a hard-cap design for a given matrix, competing with arbitrary estimators **and** outcome-dependent measurement selection, including near census.

**Checks.** I found no fatal gap in the two core proofs. In the design note change “requires all contrasts” to “already holds for a star of contrasts against one reference.” In the decision note keep the collision-probability step, since the posterior of the true vector need not be maximal. The finite hard-cap results are worst case over known rankings. There is no general conversion of a maximum coordinate MSE guarantee into simultaneous coverage at the same order. As practical baselines, compare fixed-size versions of uniform, Schnabel, envelope and $V_*$, and compare the decision procedure to independent per-budget elimination with label caching. Count distinct slots and report simultaneous maximum error and regret separately. Specify whether acquisition adapts to grades, and whether inference targets fresh questions or the fixed panel.

## Two refinements to the fixed-array result

Use the notation and objective of [the design note](label_theory.md). I obtain

$$
  \Gamma_*/36\ \le\ \mathcal R_b\ \le\ \Gamma_*/2 .
$$

**Upper bound and interpretation.** For fixed $p$ and row $a$ write $z_i=a_i+d_i/p_i$, taking $z_i=0$ at $p_i=0$, where $d_i=0$. Then

$$
 W_a+\sum d_i^2/p_i=\|a-p\odot z\|_2^2+\sum p_i(1-p_i)z_i^2.
$$

Thus $W_a+C_a$ minimizes the sum of the displayed right side and $\|a-p\odot z\|_1^2$. With independent Bernoulli inclusion the worst squared-error risk of $\sum I_i z_i x_i$ is exactly a quarter of this objective **without** the squared $\ell_2$ residual. Choose endpoints aligning all bias terms to attain the maximum. Pivotal rounding enforces the exact size and costs at most twice that risk by the covariance bound in the note. Optimize in $z,p$.

**Lower bound.** Pad to exactly $b$ reads. Let $p$ be the inclusion probabilities under independent fair signs $2x_i$, with transcript law $P_0$. For one row abbreviate $W=W_a$, $C=C_a$. Exact duality gives

$$
 \sqrt C=\max_{u\ge0}\Big\{\sum_i(1-p_i)|a_i|u_i:
       \|u\|_\infty^2+\sum p_i u_i^2\le1\Big\}.
$$

Indeed $\sqrt C$ is a quotient norm under $(r,d)\mapsto r+d$ on the Euclidean sum of $\ell_1$ and $\ell_2(1/p)$, excluding nonzero $d_i$ at zero mass. The dual map repeats its argument. Shift the independent sign means to $\operatorname{sgn}(a_i)u_i$ for a maximizer $u$. Use scaling up to the boundary by a limit. For the shifted transcript law $P_1$,

$$
 D(P_0\Vert P_1)\le-\tfrac12\sum p_i\log(1-u_i^2)
 \le\tfrac12\frac{\sum p_i u_i^2}{1-\|u\|_\infty^2}\le\tfrac12
$$

by the chain rule. Include all private coins. For $H=\sqrt{dP_1/dP_0}$ this gives $\rho=E_0 H\ge e^{-1/4}$ by Jensen and $\operatorname{Var}_0 H=1-\rho^2$. The change of the realized target's posterior mean is $\Delta=\sum(1-I_i)|a_i|u_i/2$. Under $P_0$ its mean is $\sqrt C/2$ and its standard deviation is at most $\sum|a_i|u_i\sqrt{p_i(1-p_i)}/2\le\sqrt W/2$, even with adaptive dependence. The fair prior's expected posterior variance is $W/4$. For any worst risk $r$, Cauchy–Schwarz below and above $E_0 H\Delta$ gives

$$
 \rho\sqrt C/2-\sqrt{(1-\rho^2)W}/2
 \ \le\ E_0 H\Delta\ \le\ \sqrt{r-W/4}+\sqrt r.
$$

For the right inequality insert the estimator between the two posterior means and use $H^2=dP_1/dP_0$ on the second term. Maximizing in $0\le W\le4r$ gives $\sqrt C\le 2e^{1/4}(1+\sqrt{2-e^{-1/2}})\sqrt r$, hence $W+C\le36r$. The same $p$ serves all rows. The argument only uses binary inputs for the lower bound.

## Strict rankings and binary grades at all finite sizes

The lower orders in [the decision note](label_decision.md) appear to hold **without either ties or real-valued grades**, including small $N$. Here are proof details as a replacement for its final restrictions. The constants are large. This refinement is optional for the application.

### Scales

Use the note's notation. Take a large absolute concentration constant $C$, then a sufficiently large absolute $B_0$. For $T<4B_0$ use the binary two-top-slot proof of the note, breaking all ties below the first rank arbitrarily. Otherwise take

$$
 J'=\min(J,\lfloor T/(2B_0)\rfloor),\qquad
 B=\lfloor T/(2J')\rfloor .
$$

Then $J'\asymp J$, $B\ge B_0$, $X/4\le B=O(X)$ and at least half the slots are unowned. Give those grade zero. All rankings are strict. Different judges may duplicate a ranking. Use the same disjoint private sets and intervals $I_\ell$ as in the note, extending the last late block to $B$ without changing $I_\ell$.

* If $NB\ge64Ct$, set $u=\lceil Ct/N\rceil\le B/32$. Use at most $\lceil L\rceil$ scales, retaining the first ones. Still $L'\asymp L$ by the same log estimate, and $Nu\ge Ct$.
* Otherwise $L\le1+\log_+(256C(1+\log L))$ is bounded, so $t_0\gtrsim NB$. The desired lower bound is of order $JNB$. Increase $\delta,\alpha$ continuously toward $1/128,.05$ as needed until the new $t_0$ equals $\min(t_0,NB/(64C))\asymp NB$, recomputing $D$ for the same task. A guarantee at the original parameters implies this weaker guarantee. Use one scale with $u=\lfloor B/32\rfloor$, giving $Nu\ge C t_0$ for the new parameters. Below use the relaxed parameters. This relaxation is always feasible for adaptive decisions by large $B_0$. For $D=J$ it can fail only if $128^2\log(20J)>NB/(64C)$, whence $\log J'\ge cNB$ for an absolute $0<c\le1$ by large $B_0$. Handle that case separately below.

In both ordinary regimes $Nu\ge C\delta^{-2}\log(DL'/\alpha)$ up to a universal factor. Use the same target means as in the note and independent Bernoulli grades given the states, modified below only for large adaptive competitions. Every designated $k$ satisfies $k\le4T/u$, so each normalized weight $w_{kr}/N$ is at most $4/(Nu)$.

### When $D=J$ or $J'\le\delta^{-1/2}$

Order private ranks deterministically. Independently shuffle all other slots uniformly for every segment and judge, publishing the rankings. Expected comparisons reproduce the tied construction because the foreign contribution is averaged uniformly. Conditional on rankings, Hoeffding bounds grade fluctuations by $2\exp(-c_1 Nu\delta^2)$ at tolerance $\delta/8$, since squared weights sum to at most $4/(Nu)$. The same bound controls the conditional mean over the public shuffles given the states. Indeed reveal foreign positions in descending weight order. The conditional range of each Doob increment is at most the current weight minus the average remaining weight, hence at most the current weight. The last reveal is deterministic. Union bound over at most $O(J'^2L')$ means, using $J'\le D$. All errors are at most $\delta/4$ except with probability $\alpha/4$. Apply the independent-observation posterior and nonadaptive Fano arguments of the note conditional on public rankings. Margins still imply decoding. For nonadaptive decisions combine the $\log J'$ Fano term with the adaptive lower bound for the confidence and scale term, just as in the note. In the one-scale relaxed regime, the adaptive bound at the relaxed parameters is at least a constant times $\min(NT,J\delta^{-2}\log(1/\alpha))$, enough for this combination.

### Adaptive decisions with $J'>\delta^{-1/2}$

Order private, then unowned, then foreign. At all designated budgets foreign mass is at most $e^{-k/2}\le e^{-3J'}<\delta/16$. Work with just the private contribution and raw weights $w_{kr}$ in place of $\phi_{kr}$. The prefix bounds, moving-center argument and private margins of the note remain valid. Crucially we cannot union bound over $J'$ here.

Write $G=dL'$ for the task count and $m_{ks}=\sum_{r\in W_s}w_{kr}$ for the mass on scale $s$. Uniformly over $k\in I_\ell$, $\sum_s\sqrt{m_{ks}}$ is bounded. For $s<\ell$ use $m_{ks}\le4c_s/r_\ell$, and for $s>\ell$ use $m_{ks}\le\exp(-3c_{s-1}/c_\ell)$. An arm consists of a single judge's private slots at one scale across all segments. Call an arm good when its centered contribution at every designated $k$ has magnitude at most $\gamma\delta\sqrt{m_{ks}}$ for a small fixed $\gamma$, so all-good implies private error at most $\delta/4$ per judge. Its failure probability under either independent Bernoulli law is at most $2G\exp(-c_2\gamma^2\delta^2 Nu)$ by Hoeffding, since squared weights sum to at most $4m_{ks}/(Nu)$. Choose $C$ large enough to make this at most $\min(\eta,\alpha/(4G))$ for a sufficiently small absolute $\eta$.

Fix good realizations for the defaults. **Condition each inactive challenger arm separately on being good.** Leave the at most $G$ active arms unconditioned. A union bound for those gives failure at most $\alpha/4$. The posteriors still factor over tasks. For a null task $g$ under fixed true states let $P$ denote the transcript law and $Q$ that with challenger $\nu$ activated there. Writing $n_{g\nu}$ for its reads,

$$
 K_{g\nu}=D(P\Vert Q)
 \le C_3\big(\delta^2 E_P n_{g\nu}-\log(1-\eta)\big).
$$

Indeed at a read of the arm, with conditional success probability $p$ and ordinary null mean $v$, one has $\mathrm{kl}(p,v+2a)\le C_3[\mathrm{kl}(p,v)+\delta^2]$ by Pinsker and the quadratic KL upper bound away from the endpoints. Other reads have identical conditionals. The expected sum of $\mathrm{kl}(p,v)$ equals transcript KL against the same experiment removing only that conditioning. Data processing bounds it by $-\log(1-\eta)$. For $\Lambda=\log(Q/P)$ on $P$-supported histories, $E_P|\Lambda|\le K_{g\nu}+2\mathrm{TV}(P,Q)\le K_{g\nu}+\sqrt{2K_{g\nu}}$. Sum over null tasks and challengers, then use Cauchy–Schwarz. This gives at most $H+\sqrt{2GmH}$ with $H=C_3(\delta^2b-Gm\log(1-\eta))$. Choose $\eta$ and the hard-cap constant small enough to apply the posterior argument in the note with **no heavy arms**. Its decoding error exceeds $5\alpha/4$, contradicting the requested guarantee even after the $\alpha/4$ concentration allowance.

### Exceptional one-scale case with $D=J$ and $\log J'\ge cNB$

Let $r=\lfloor cB/128\rfloor\ge32$, $M=Nr\asymp NB$, $M\le(\log J')/128$. Keep the private, unowned, foreign ordering. Only the first $r$ positions per owner can receive nonzero grades. Use $k=\lceil T/r\rceil$. Foreign mass is below $1/1024$. Each of these private ranks has $w_{kr'}\ge e^{-2}/r$ by the product formula, since $k-1<T/r$, $r\le T/4$ and each factor is at least $1-4/(3r)$.

* For contrasts use a zero-private default and independent fair bits for all other owners. Conditional on the transcript, an owner with at most $M/2$ reads has two extreme remaining private values separated by at least $e^{-2}/2$, each with probability at least $2^{-M}$. Successful estimation against the default forces every private contribution within $\delta+2/1024<1/64$ of the reported contrast. Unread bits remain independent even after adaptive reads. With $b\le c_*J'M$ for small $c_*$ there are $\Omega(J')$ such light owners. Joint success is at most $(1-2^{-M})^{\Omega(J')}$.
* For nonadaptive decisions let one uniformly chosen owner have all ones, the rest independent uniform subsets of $\lfloor M/2\rfloor$ ones. Its winner margin exceeds $1/128$. Switch the active owner's conditional law to the null after $\lfloor M/4\rfloor$ reads in the artificial experiment of the note. Its first reads have KL at most $\log8$ each relative to the null. Average KL to the all-null experiment is at most $(\log8)b/J'$ and total variation to the true experiment is at most $4b/(MJ')$. Fano's inequality again forces $\Omega(J'M)$ labels.

These priors are over fixed arrays. Conditioning only appears in proving the lower bound. No oracle observes fresh grades on repeated reads.
