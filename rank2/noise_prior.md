# What can a shared pairing file explain?

## Novelty assessment

The separation between first-order disagreement and second-order signed accuracy change has strong precedents. Even the second-order variance over files has close analogues. I would lead with the operational distinction between two labs sharing a pairing table and two labs averaging over pairings, explain the role of prompt overlap, and then derive the joint asymptotics for winner, deployed grade and signed utility under the specified table design. The finite-panel bound below survives discrete ties.

* **Instability versus regret.** [Sun, Qiao and Cheng, JASA 2016](https://arxiv.org/pdf/1405.6642), §2, study two independently trained classifiers on one common input. Identify the input with a prompt panel and the two training randomizations with two files. Their Theorem 1 gives the leading disagreement for weighted nearest neighbors. Theorems 3–5 and Corollary 1 compare plug-in instability and regret rates, respectively of orders $r^\alpha$ and $r^{\alpha+1}$ in the usual regime with $r=n^{-\gamma/(2\gamma+d)}$. At margin exponent one this is precisely the order separation. The lower result is worst-case with assumptions. See [Samworth](https://arxiv.org/abs/1101.5783), [Audibert and Tsybakov](https://arxiv.org/abs/0708.2321) and [Qian and Murphy, Theorem 3.1](https://arxiv.org/pdf/1105.3369) on treatment rules. In a Bayes rule, the value difference shrinks at the decision boundary. The held-out utility difference of two benchmark entrants may stay large and may have either sign.
* **A closer precedent for signed change.** [Cannings and Samworth, JRSS B 2017](https://arxiv.org/pdf/1504.04595), Theorem 1, expand finite versus infinite random-projection ensemble error as $\gamma(\alpha)/B+o(B^{-1})$ under smooth class-conditional vote distributions. The coefficient includes a threshold rounding term. Supplementary Proposition 4 bounds Monte Carlo variance of the integrated error at order $1/B$. [Lopes, JSPI 2020](https://arxiv.org/pdf/1303.0727), Lemma 1 and Theorems 1–2, obtains signed error bias $O(1/t)$ and sharp class-specific error variance bound $f_\ell(1/2)^2/(4t)+o(t^{-1})$ for odd ensemble size $t$. Shared uniform thresholds attain the bound. Here $t^{-1/2}$ plays the role of $\tau$ and variance of integrated error over seeds is exactly the file main effect for that output. [Lopes, Annals 2019](https://arxiv.org/pdf/1907.08742), §§3.1–3.2 and Theorem 3.1, studies multiclass algorithmic variance and bootstrapping under a specified shared-uniform process matching conditional prediction marginals. These results already go beyond Bayes-aligned regret.
* **Gaussian threshold Sobol indices.** [Papaioannou and Straub 2021](https://doi.org/10.1016/j.ress.2021.107496), Proposition 4.1, and [Ullmann 2026](https://arxiv.org/html/2612.16271v1), Proposition 2.3, give the relevant closed forms. [Multiple failure modes](https://arxiv.org/abs/2403.12822) covers combinations of linear inequalities, which include Gaussian winner regions. For $Y=1\{\mu+\sigma P+\tau\eta F>0\}$ with independent standard normals and positive scales, put $b=\mu/\sqrt{\sigma^2+\tau^2\eta^2}$ and $\rho=\tau^2\eta^2/(\sigma^2+\tau^2\eta^2)$. The unnormalized file main and total components are $V_F=\Phi_2(b,b;\rho)-\Phi(b)^2$ and $T_F=\Phi(b)-\Phi_2(b,b;1-\rho)$. At $\mu=0$ these are $\arcsin(\rho)/(2\pi)$ and $\arccos(1-\rho)/(2\pi)$ by the [normal quadrant identity](https://arxiv.org/abs/0912.2816). Thus quadratic versus linear behavior is immediate here.
* **Other boundary arguments.** [Miranda et al., Theorems 3.1, 3.3](https://www.numdam.org/article/AFST_2007_6_16_1_125_0.pdf) relate small-time Gaussian smoothing to boundary measure. [Hoyt and Owen, §4](https://arxiv.org/abs/1907.01942) analyze high-order interactions at Gaussian thresholds. [Berthet et al.](https://arxiv.org/abs/2002.08676) and [Fudenberg, Iijima and Strzalecki](https://onlinelibrary.wiley.com/doi/abs/10.3982/ECTA12660) provide perturbed optimization and stochastic choice context. Averaging over shocks at a fixed score and integrating over panels for a fixed shock are different operations.

## Two experiments and a bias correction

Draw independent panel $P$ and complete table $F$. Use $Y=e_j/\sqrt2$ for winner $j$, or $Y(d)=g_j(d)$ in $L^2$ for a binary deployment grade on a *common* example and tie priority $d$. Squared distance then equals a switch indicator or expected grade disagreement. Replacing a grade function by its scalar mean loses disagreements that cancel. Use trace variance as in [Gamboa et al.](https://arxiv.org/abs/1311.1797).

Let $v(P)=\operatorname{Var}_F Y(P,F)$, $T_F=E_Pv(P)$, $V_F=\operatorname{Var}_F E_P Y$ and $I=T_F-V_F$. Redrawing the file on a common panel causes disagreement $2T_F$. Sharing a random file across **independently drawn panels** reduces disagreement by only $2V_F$ relative to independent files, by total variance. This averages over the shared file. The interaction fraction $I/T_F$ concerns only the file total. Score averaging chooses $\arg\max E_F X_F$, distinct from averaging winner indicators.

For an independent panel pair $P,P'$ and file pair $F,F'$, put $A=Y(P,F)-Y(P,F')$ and $B=Y(P',F)-Y(P',F')$. Then

$$
T_F=E\|A\|^2/2,\qquad V_F=E\langle A,B\rangle/2,\qquad I=E\|A-B\|^2/4.
$$

Average over distinct pairs in a crossed design, as in [Owen's generalized Sobol estimators](https://arxiv.org/abs/1205.1774). The ordinary unbiased sample variance across file-column means with $m$ common iid panels has expectation $V_F+I/m$ by expanding the squared mean of $A$. This contamination can dominate a quadratic effect. Keep negative corrected estimates visible. The $mn$ cells are dependent.

## Finite bound from overlap and concentration

Suppose the file has finitely many independent blocks $F_i$, and a panel uses only blocks in $S(P)$ determined before seeing the file. Shared randomness across judges within a block is fine. A refinement of the [Madiman–Barron variance drop lemma, Lemma 2](https://arxiv.org/pdf/cs/0605047) gives

$$
\sqrt{V_F}\le\max_{w_i\ge0,\ \sum_i w_i=1}
E_P\sqrt{v(P)\sum_{i\in S(P)}w_i}.
$$

**Proof.** Take any centered unit vector $G(F)$ in the Hilbert space of square-integrable outputs. Expand $G$ in orthogonal Hoeffding components $G_A$ over nonempty subsets of file coordinates. Put each mass $\|G_A\|_2^2$ on one member of $A$ to obtain $w$. For each $P$, the projection $E[G\mid F_{S(P)}]$ has squared norm $\sum_{A\subseteq S(P)}\|G_A\|_2^2\le\sum_{i\in S(P)}w_i$. Pair $G$ with $Y-E_FY$, project, apply Cauchy–Schwarz panel by panel and take the supremum. This is sharp given only the supports and variances for real outputs with nondegenerate blocks. For maximizing $w$, take $G=\sum_i\sqrt{w_i}Z_i(F_i)$ with standardized independent $Z_i$. Use its projection scaled to norm $\sqrt{v(P)}$ on each panel. Any supported vector of that norm works where the projection vanishes. Binary outputs impose further constraints.

Consequently for any positive $\lambda(P)$,

$$
V_F\le E_P[v/\lambda]\ \max_i E_P[\lambda\,1\{i\in S(P)\}].
$$

* With $\lambda=1$, $V_F/T_F\le\max_i\Pr(i\in S)$. A uniform panel of $n$ out of $N$ distinct rows with independent row files forces an interaction fraction at least $1-n/N$. With replacement the bound becomes $(1-1/N)^n$ if repeats reuse rows. This can be mechanical even with no smoothness.
* With $\lambda=\sqrt v$ (take limits at zero), the ratio is bounded by $(E\sqrt v)^2/Ev$ times maximum row coverage under panel weights proportional to $\sqrt v$. Even a single global file obeys the concentration factor. If only a fraction $a$ of panels are unstable then $V_F/T_F\le a$ by Cauchy–Schwarz. Report coverage and concentration alongside observed attribution. Estimating $\sqrt v$ from few files tends to miss rare switches.

**Margin corollary without smooth densities.** For outputs of diameter one let $M$ be the gap between the largest and second largest mean scores among $k$ entrants. If every opponent's gap noise conditional on $P$ has upper tail bounded by $\exp(-u^2/(2\tau^2))$, then $v(P)$ is at most the chance of departing from the mean-score winner, hence at most $(k-1)\exp(-M^2/(2\tau^2))$. Consequently for any cross-panel coupling,

$$
V_F\le (k-1)(E \exp(-M^2/(4\tau^2)))^2.
$$

With $\Pr(M\le x)\le C x^\alpha$, integration by parts bounds the expectation by $C(2\tau)^\alpha\Gamma(1+\alpha/2)$. Thus $V_F=O(\tau^{2\alpha})$ while $T_F=O(\tau^\alpha)$ for fixed $k$. A matching lower order for $T_F$ still needs nondegeneracy. In a finite archive the exponential average remains valid with ties, and the actual margin histogram can replace a smooth density approximation.

## The coupling is part of the claim

Specify how the same table acts across different panels, including duplicates and ordering. A numerical seed alone leaves that design ambiguous. For $X$ uniform on $[-1,1]$, independent random signs $R,F$ and $P=(X,R)$ compare $1\{X+\tau F>0\}$ with $1\{X+\tau RF>0\}$. Conditional laws given $P$ coincide. Both have $T_F=\tau/4$ for $0<\tau<1$, while $V_F$ is $\tau^2/4$ and zero respectively.

For binary outputs with $p(P)=E_FY$, the sharp upper envelope over unrestricted couplings is $E_{P,P'}[\min(p,p')-pp']$ since the joint success probability cannot exceed the smaller marginal. A common uniform threshold achieves it, echoing Lopes. For winners sum the coordinate bounds and divide by two. Simultaneous attainment can fail [in multiclass couplings](https://arxiv.org/abs/1903.00632). See also [Zhu and Sudret](https://arxiv.org/pdf/2005.01309) on stochastic simulators and [Lorberbom et al.](https://arxiv.org/abs/2111.06888) on shared noise.

## Conditions to audit

In a binary conditional mixture let $X$ denote the mean score gap, $D$ the signed deployment utility contrast and $Z(C,F)$ a conditionally centered perturbation independent of $(X,D)$ given latent $C$. Put $f_C$ for the conditional density and $g_C(x)=f_C(x)E[D\mid X=x,C]$. For bounded shocks and continuously differentiable local densities and weighted densities, uniformly bounded along with their derivatives in a common neighborhood of zero, the leading file switch probability is $\tau E[f_C(0)|Z(C,F)-Z(C,F')|]+o(\tau)$. The binary file main component is $\tau^2\operatorname{Var}_F(E_C[f_C(0)Z(C,F)])+o(\tau^2)$. Its coefficient can vanish. Averaging gain is

$$
E\int_0^{-\tau Z}g_C(x)\,dx=\tfrac12\tau^2 E[g'_C(0)Z^2]+o(\tau^2).
$$

* A jump such as $D=\operatorname{sign}(X)$ permits linear gain. Even with constant $D$, noise scales jumping across zero can yield linear change despite pointwise centering. Require positive disagreement coefficient to claim interaction fraction tending to one.
* Triple near-ties may contribute at second order. Translate the weighted density over the entire winner cone for signed utility. Dropping all triple intersections works only at first order under regularity.
* Finite score lattices eventually have no switches off exact ties as $\tau\downarrow0$. Exact ties can leave a plateau. Separate shrinkage interpolation from averaging $B$ files, where lattice corrections may matter. Increasing panel size can shrink signal fluctuations and file noise together.
* In an $m$ by $m$ matching let A beat exactly one negative with one positive, B win no edges and ties favor B. A wins with probability $1/m$, so file disagreement tends to zero. Assignment averaging always chooses A. With deployment contrast $\pm1$ its gain is $\pm(1-1/m)$. If the averaged winner is a conditional mode, its conditional change probability $q$ instead obeys $q\le 1-\sum_jp_j^2\le2q$.

## Evaluation context and inference

[Adlam and Pennington](https://arxiv.org/abs/2011.03321), [Lin and Dobriban](https://arxiv.org/abs/2010.05170) and [Bouthillier et al.](https://arxiv.org/abs/2103.03098) already address interactions or multiple sources of ML variation. Compare [Madaan et al.](https://arxiv.org/abs/2406.10229), [Alzahrani et al.](https://aclanthology.org/2024.acl-long.744/) and [Du et al.](https://arxiv.org/abs/2606.24381) on benchmark and prompt variability, [Messing](https://arxiv.org/abs/2604.11581) on judge uncertainty, [Kumar et al.](https://arxiv.org/abs/2610.12083) on judge reliability and especially [Hardy et al.](https://arxiv.org/abs/2612.12308) on generalizability theory and top-field reliability. A generic variance decomposition claim is vulnerable.

Distinguish simulation error conditional on an archive from sampling uncertainty over real prompts. Preserve crossed factors and paired deployment examples. [Owen and Eckles](https://arxiv.org/abs/1106.2125) study crossed means and [Deutsch et al.](https://aclanthology.org/2021.tacl-1.67/) system and item resampling. Rank functionals need separate justification near ties. See [Hall and Miller](https://arxiv.org/abs/0911.3749), [Mogstad et al.](https://home.uchicago.edu/amshaikh/webfiles/rankingsconf.pdf) and [Xu et al.](https://arxiv.org/abs/2611.22227). A bootstrap panel distribution defined as the experiment is legitimate even when ordinary rank bootstrap confidence coverage is uncertain.
