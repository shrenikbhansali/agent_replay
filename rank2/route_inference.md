# Inference against the best raw judge in each panel

**Recommendation.** If a shared exponential-weight lower percentile is locked, retain it as primary. It has a simple one-sided validity argument. Report the assignment-wise Wald lower bound and its numerical gap for precision, the finite-sample bound as a sensitivity check where its assumptions apply, and a separately calibrated upper limit if needed. Predeclare one method per claim. A positive lower bound supports superiority **on average over the fixed panels**. It need not hold in each panel.

## Population and sampling

Condition on an independent selection sample. Fix each historical system $b_l$, judge list, tie policy, direction set and nonnegative panel weights $w_l$ summing to one. Usually $w_l=1/L$. Let $d_{lj}$ be the human grade of that system minus the grade selected by raw judge $j$, with policy randomness integrated. Define $\mu_{lj}=E d_{lj}$. For assignment $a$ choosing a single judge per panel, write

$$
 T_a(y)=\sum_l w_l y_{l,a_l},\qquad
 \theta=\sum_l w_l\min_j\mu_{lj}=\min_a T_a(\mu),\qquad
 \widehat\theta=\min_a T_a(\widehat\mu).
$$

Each panel's comparator is the judge with best **population expected** grade. Concavity gives $E\widehat\theta\le\theta$ when the individual means are unbiased. Taking a minimum per source changes the comparator to one that knows the outcome on every source.

Use global independent sampling units $g$ formed by connected source or document clusters across all directions, including across selection and assessment. No cluster may straddle those splits for the conditional argument. Conditional on the sampling design, allow arbitrary dependence within each cluster. For equal component weights average the segments **within** each component first, obtaining $x_{glj}$. With $n_l$ contributing components the standard influence column is

$$
 h_{glj}=\mathbf 1\{g\in l\}(x_{glj}-\widehat\mu_{lj})/\sqrt{n_l(n_l-1)}.
$$

For fixed-stratum counts use stratum-specific centering, resampling and prescribed stratum weights. For a ratio of totals use the linearized numerator minus estimate times denominator, divided by the aggregate denominator. Do not average component means when targeting a segment-weighted ratio. Reuse **one** multiplier per global component across every panel and judge, zero-filling absent contributions. Common sources can induce either sign of covariance. Reused raters, adjacent document context or construction of the sample can induce other dependence. Either justify conditioning on those effects, change clusters, or limit interpretation to a sensitivity analysis. No inference over new languages or new system portfolios follows.

The asymptotic arguments require many independent clusters, no dominating cluster, consistent variance estimates and a nondegenerate Gaussian approximation for the relevant fixed contrast. For bootstrap upper bounds also require a joint approximation over the original panel-judge means. Standard references include [Hansen and Lee](https://arxiv.org/abs/1902.01497) on clustered sampling and [Præstgaard and Wellner](https://doi.org/10.1214/aop/1176989011) on exchangeable bootstrap weights. For the mean here, linearization of positive independent $\mathrm{Exp}(1)$ cluster weights normalized within each panel gives perturbations $\sum_g(E_g-1)h_{glj}$ to first order. Conditional Lindeberg then gives the same Gaussian limit under the stated conditions. Unequal participation of language panels in the clusters needs a sampling model compatible with that centering. Fixed distinct participation strata can have different means.

## The lower tail is special

For any fixed-assignment one-sided lower limits $L_a$ of level $1-\alpha$,

$$
 \Pr\{\min_a L_a>\theta\}\le
 \Pr\{L_{a_*}>T_{a_*}(\mu)\}\le\alpha
$$

for one fixed true minimizer $a_*$, even at ties. Append $o(1)$ for asymptotic limits. This is [intersection–union testing](https://doi.org/10.1214/ss/1032280304). It needs no multiplicity penalty over assignments. A single conjunctive claim across directions can likewise require every direction to pass at the same level. Separate direction-specific discoveries, post-hoc subgroups or choosing the most favorable method require separate control.

For a shared bootstrap replication of the **means**, recompute $\widehat\theta^*=\min_a T_a(\widehat\mu^*)$. Then

$$
 Q_\alpha^*(\widehat\theta^*)\le
 \min_a Q_\alpha^*(T_a(\widehat\mu^*))\le
 Q_\alpha^*(T_{a_*}(\widehat\mu^*)).
$$

Ordinary fixed-assignment percentile validity under the centered Gaussian limit suffices. This argument does not assume the bootstrap consistently estimates the law of the nonsmooth minimum. With $B$ independent replicates use the $\lfloor\alpha(B+1)\rfloor$-th smallest draw, one-indexed, with enough draws for a positive index. For a continuous fixed-assignment Gaussian limit, the rank of truth among these draws is asymptotically uniform. Recompute all panel minima inside each draw before averaging. Averaging marginal quantiles has no such general justification.

**Do not use the upper percentile of the optimized bootstrap.** With two independent tied standard normal estimates $Y_1,Y_2$ at truth zero, take bootstrap draws $Y_j+Z_j$ with independent standard normal $Z_j$. The conditional probability that both draws are positive is $\Phi(Y_1)\Phi(Y_2)$, a product of independent uniforms. The 95th percentile of their minimum is below zero with probability $.05(1-\log .05)\approx .200$. [Fang and Santos, Theorem 3.1](https://arxiv.org/pdf/1404.3763#page=15) explain the general bootstrap problem at nondifferentiable parameters.

## A sharper lower limit and how to compute it

For $z=\Phi^{-1}(1-\alpha)$ form

$$
 L_{\rm W}=\min_a\left[T_a(\widehat\mu)-z\left\|\sum_l w_l h_{l,a_l}\right\|_2\right].
$$

This is the assignment-wise percentile bound in the Gaussian multiplier approximation. The percentile of the minimum can be strictly lower. Using only the empirical minimizer inside the standard error does not implement the intersection test. The triangle inequality gives a simple valid fallback $\sum_l w_l\min_j(\widehat\mu_{lj}-z\|h_{lj}\|)$ under a joint CLT even when the overlap is unknown. If only panel-wise CLTs are credible, replace $z$ in that fallback with Bonferroni panel critical values.

**Sharpness in a location model.** Suppose $Y=\mu+Z$ with known centered Gaussian noise of any covariance and unrestricted means. Among uniformly valid deterministic lower limits nondecreasing whenever *all* $T_a(Y)$ increase weakly, the exact known-variance $L_{\rm W}$ is pointwise largest. This monotonicity follows, for example, from coordinate monotonicity and equivariance under adding arbitrary panel constants. For any $y$ and assignment $a$, suppose a purported limit exceeds $T_a(y)-z\sigma_a$ and choose $t$ strictly between. Set each chosen mean to $t$ and all other means to $M\to\infty$, so truth is $t$. The chance that $T_b(Y)\ge T_b(y)$ for every $b$ tends to $\Pr\{T_a(Z)\ge T_a(y)-t\}>\alpha$, including the zero variance case. Monotonicity would make the lower limit exceed truth on this event. Taking the minimum proves the claim. The same proof works with the actual upper error quantile for a known additive law. This is a restricted optimality statement in the Gaussian approximation. See [Sasabuchi](https://doi.org/10.1093/biomet/67.2.429) on Gaussian linear inequalities and [Berger](https://doi.org/10.1080/01621459.1989.10478755) on improvements outside such restrictions. [Duchi et al., §§3–4](https://web.stanford.edu/~glynn/papers/2021/DuchiGNamkoong2021.pdf#page=9) relate optimal-value uncertainty and variance corrections more generally.

**Computation.** Let $v_{lj}=zw_l h_{lj}$ and $c_{lj}=w_l(\widehat\mu_{lj}-\min_k\widehat\mu_{lk})$. Drop $j$ if another retained $i$ satisfies $c_{lj}-c_{li}\ge\|v_{lj}-v_{li}\|$. Replacing $j$ by $i$ can only lower the objective by triangle inequality. The remaining correction $\widehat\theta-L_{\rm W}$ is the smallest $s\ge0$ satisfying

$$
 \max_a \left\{\left\|\sum_l v_{l,a_l}\right\|^2-
                 \left(s+\sum_l c_{l,a_l}\right)^2\right\}\le0 .
$$

Expand into $-s^2$, unary terms $\|v\|^2-c^2-2sc$, and pair matrices $P_{jk}=2(v_{lj}^\top v_{mk}-c_{lj} c_{mk})$. For each pair choose vectors $R_j,S_k$ with $R_j+S_k\ge P_{jk}$. Half the row and column maxima suffice. Add those vectors to the corresponding unaries and sum the panel maxima to bound the displayed maximum from above. This expression decreases with $s$ and its root upper bounds the required correction. For tighter bounds, at the current root remove an edge's vectors from its two unary arrays, leaving $u,v$. Put $D_{jk}=u_j+v_k+P_{jk}$ and update

$$
 R_j=\tfrac12\max_k D_{jk}-u_j,\qquad
 S_k=\tfrac12\max_j D_{jk}-v_k .
$$

The new majorant is feasible and the sum of those panel maxima becomes $\max D$, the smallest possible at this edge. This is the [Globerson–Jaakkola edge update](https://proceedings.neurips.cc/paper_files/paper/2007/file/8d6dc35e506fc23349dd10ee68dabb64-Paper.pdf#page=3). Every sweep remains valid and can only decrease the next root in exact arithmetic. No claim of convergence to the integer optimum is needed. Each sweep processes at most 696,000 pair entries for 30 panels of 40 judges after building the Gram matrices.

In [route_inference.py](route_inference.py), pass a list of length-$J_l$ panel means and $G\times J_l$ influence matrices to **wald_lower**. Use only **.lower** for inference. **.witness** evaluates a feasible assignment and **.gap** bounds how far the returned limit could be below $L_{\rm W}$. These are ordinary floating-point calculations. Check near-zero decisions by enumeration or more precise arithmetic. If necessary, branch on a panel, run the same bound in each child and take the minimum child limit, keeping the original panel weights.

## A stable upper endpoint

Any judge assignment $\bar a$ fixed independently of assessment gives the simple upper limit $T_{\bar a}(\widehat\mu)+z\widehat\sigma_{\bar a}$ since $\theta\le T_{\bar a}(\mu)$. If no strong such comparator exists, use the centered shared perturbations $Z^*=\widehat\mu^*-\widehat\mu$ and

$$
 U=\widehat\theta+
 Q_{1-\alpha}^*\left(\sum_l w_l\max_j[-Z^*_{lj}]\right).
$$

Indeed with $e=\widehat\mu-\mu$ and $\Delta_{lj}=\mu_{lj}-\min_k\mu_{lk}$ the exact error is $\theta-\widehat\theta=\sum_l w_l\max_j(-e_{lj}-\Delta_{lj})$. Dropping the gaps attains equality when all judges tie. This requires a valid joint bootstrap for the means, with appropriate continuity at the critical value.

One optional refinement draws on [Romano, Shaikh and Wolf](https://doi.org/10.3982/ECTA11011) and [intersection bounds](https://doi.org/10.3982/ECTA8718). Prespecify $0<\gamma<\alpha$, e.g. $.005$ for $\alpha=.05$. Let $r$ be the bootstrap $1-\gamma$ quantile of the largest within-panel range of $Z^*$ across panels. Put $\underline\Delta_{lj}=(\widehat\mu_{lj}-\min_k\widehat\mu_{lk}-r)_+$. With probability at least $1-\gamma+o(1)$ every $\underline\Delta\le\Delta$. In the last formula for $U$ replace $-Z^*$ by $-Z^*-\underline\Delta$ and take quantile $1-\alpha+\gamma$. On that event the critical value dominates the one obtained with the true deterministic gaps. A union bound gives the asymptotic guarantee. **bootstrap_upper** implements both options. For a two-sided 95% interval allocate a total .05 over both tails. Two 95% one-sided endpoints alone guarantee only 90% joint coverage.

## Independent-cluster finite-sample check

Suppose deterministic weights and independently sampled components give $T_a(\widehat\mu)=\sum_g X_{ga}$, $T_a(\mu)=\sum_g E X_{ga}$, with $|X_{ga}|\le H_g$ known before assessment. No common component distribution is required. For instance $H_g$ equals grade range times the total weighted mass of that component across panels. Random denominators or sampling without replacement need separate justification. For fixed $0<\lambda<1/\max H_g$,

$$
 E\exp\Big(\sum_g\log(1+\lambda X_{ga})-\lambda T_a(\mu)\Big)\le1
$$

by independence and $1+x\le e^x$. For any computable $b_\lambda\le\min_a\sum_g\log(1+\lambda X_{ga})$, the lower endpoint solves

$$
 \sum_{\lambda}\pi_\lambda\exp(b_\lambda-\lambda L)=1/\alpha
$$

with predetermined rates and mixture weights. At the true minimum the sum is dominated by the mixture for the fixed minimizing assignment, so Markov's inequality suffices. This provides a bounded-data sensitivity check even for rare events and empirical zero variance. The cost is potentially greater conservatism than the Gaussian limit. Compare [Waudby-Smith and Ramdas](https://doi.org/10.1093/jrsssb/qkad009) for betting inference.

**finite_lower** takes $G\times J_l$ uncentered contributions whose column sums equal panel means, and a length-$G$ vector of combined deterministic bounds. It uses a data-dependent quadratic minorant only to bound the **same** observed log statistic. For each component choose any observed assignment value $t$, put $a=\lambda/(1+\lambda t)$, $r=a(t-\min X)\in[0,1)$, and $\psi(r)=(-r-\log(1-r))/r^2$ with $\psi(0)=1/2$. For all observed assignment values $x$,

$$
 \log(1+\lambda x)\ge
 \log(1+\lambda t)+a(x-t)-\psi(r)a^2(x-t)^2 .
$$

See [Fan, Grama and Liu, Eq. 4.11](https://arxiv.org/pdf/1311.6273#page=15). The summed quadratic uses the same pairwise majorants. Unknown dependence **between** panels can alternatively be accommodated by applying the product argument within each panel using a common $\lambda$, then taking the weighted geometric mean of the panel test statistics. Hölder bounds its expectation by one. This alternative loses the variance benefit of independent panels.

## Missing grades and scope

The [WMT25 task report, §§3.1–3.2](https://aclanthology.org/2025.wmt-1.24.pdf#page=4) describes deliberate selection for difficult sources and human assessment concentrated on inputs with highly diverse translations. The primary complete-case estimand should explicitly name the eligible graded population and weighting. If a fixed fraction was selected by a global empirical cutoff, independent draws from a corresponding graded stratum are a sampling-model assumption. Resampling that stratum alone omits uncertainty about the cutoff. Keep the same post-screening rows for all comparisons. Generalizing to a broader source population requires extra information. An assumption that missing outcomes are exchangeable given covariates also requires overlap to estimate from observed rows. See [Horowitz and Manski](https://doi.org/10.1080/01621459.2000.10473902) for the partial-identification principle.

* For known selection probabilities $q_j(s)$ over slots, $d_j=(1-q_j(b))y_b-\sum_{s\ne b}q_j(s)y_s$. For a known range $[A,C]$, impute missing $b$ grades at $A$ and missing other grades at $C$ for a lower bound. Reverse for an upper bound. The signs agree across all raw judges, so the endpoints are jointly sharp with unrestricted missing grades and no cross-panel shared grade constraints. Combine coefficients first if a grade is shared. Recompute the whole inference procedure on each completion. Do not assume a finite MQM range from an observed minimum.
* For wholly ungraded rows use $-B(1-q_j(b))$ as a lower contribution under an adverse within-row spread bound $B$. Full grade range is assumption-free given the grade scale. Use $-B$ if the selection probabilities are unknown. Integrate with **original** source weights. If only omitted mass $p_l$ is known, use $(1-p_l)\mu_{lj,\mathrm{graded}}-p_l B$ with matching units. Uncertain masses require their own uncertainty or joint resampling. Absent outputs with undefined quality require an availability policy in addition to any grade assumption.
* A useful sensitivity summary is the largest adverse spread still supporting a positive lower endpoint. The shared positive-weight percentile procedure is monotone in $B$. Thus its crossing point lower-bounds the population tipping point at the same confidence, by testing at the fixed true crossing. For a discrete grid or nonmonotone numerical lower bounds, proceed upward and stop at the first failure. Overstatement implies a false rejection at the first grid point with nonpositive true bound.

For every headline comparison report the cluster count, largest influence share, effective number $(\sum h_g^2)^2/\sum h_g^4$ for relevant assignments, and the range after deleting one connected cluster and **reoptimizing**. These diagnose sensitivity without replacing a valid confidence limit. The accompanying routines were checked by enumeration on 25 small synthetic panel families. No outcome arrays were used.
