# How often do choices change, and how much do they improve?

This note distinguishes an exact finite variance decomposition, a local expansion under smooth prompt variation, and a caution about finite panels. The motivating estimates are [here](evidence/sources/). All parts concern selection among a fixed field. The grades with which we evaluate the chosen judge are external to the selection criterion.

## 1. Two independent sources of evaluation variation

Let $P$ be a prompt draw and $F$ a file of opponent assignments for the whole archive. Take these inputs independently. Let $W(P,F)$ be the selected judge, including the stipulated rule for ties. Use any of three embeddings $z_j$ of judge $j$ in a Hilbert space.

* The unit vector $e_j/\sqrt{2}$ yields squared distance one exactly for different judges.
* The binary grade returned by $j$ as a function of the common deployment prompt, candidate sample and priority, in $L^2$ of that experiment, yields the probability of different grades. Importantly, both judges are evaluated on the same deployment realization.
* The mean grade $u_j$ yields squared differences of expected accuracy. This is distinct from both grade disagreement and the signed effect of intervening on an evaluation.

For $Y=z_W$ write $Y=m+a(P)+b(F)+c(P,F)$, with $m=E Y$, $a=E[Y|P]-m$, $b=E[Y|F]-m$. The components are orthogonal by independence and iterated expectation. With primes denoting independent redraws, define
$$
R=E\|Y(P,F)-Y(P',F')\|^2,\quad
R_F=E\|Y(P,F)-Y(P,F')\|^2,\quad
R_P=E\|Y(P,F)-Y(P',F)\|^2.
$$
Then $R-R_P=2E\|b\|^2$ is the file main effect, $R-R_F=2E\|a\|^2$ is the prompt main effect and
$$
R_P+R_F-R=2E\|c\|^2
$$
is the interaction. A symmetric attribution gives each source its main effect plus half the interaction. This is classical functional ANOVA and the two-input Shapley allocation. See [Owen 2014](https://epubs.siam.org/doi/10.1137/130936233). A large conditional effect of files can coexist with an almost zero file main effect. Computing it requires a *single* common law. For example, a prompt bootstrap using a fixed released file and a file perturbation on the original sample use different conditionings.

For an ordered sequence of information sets $G_0\subset G_1\subset\cdots\subset G_L$, let $r_i$ compare independent repetitions conditional on $G_i$. Then
$$
r_i-r_{i+1}=2E\|E[Y|G_{i+1}]-E[Y|G_i]\|^2\ge0.
$$
This needs no independence of the sequentially generated inputs. It permits sharing the judge priority, question roster, endpoint identities and finally matching in this order. Attribution depends on the order, so also change when the priority is shared. Sampling variation can give negative estimates of nonnegative differences.

## 2. Why changing a winner can be much easier than increasing expected accuracy

Averaging all pairings converts a random criterion into its conditional mean. Suppose the prompt draw gives a vector $X$ of such means. A single assignment gives $X+\tau Z$, where the noise is centered conditionally on the prompt state. We compare $W_0=\arg\max X$ with $W_\tau=\arg\max(X+\tau Z)$. All thresholds below also apply to equal-bias transformations of all coordinates.

**A sufficient smooth model.** The prompt randomness consists of a state $H$ and $X$. Given $H=h$, $X$ has a twice continuously differentiable density $f_h$ on the vector of scores, and $Z=z(h,F)$ is a fixed measurable function of the state and an independent assignment file. Assume finitely many states, uniformly bounded noise, $E_F z(h,F)=0$ and smooth compactly supported densities. These conditions suffice to give a short proof. They permit state-specific covariance across judges. A nondegenerate Gaussian with its usual integrable derivative bounds works by the same argument. Only the $J-1$ contrasts matter, so one may work in the contrast space with nonsingular densities there. Discrete benchmark tables on their own do not meet these assumptions.

Let $C_j$ be the cone in score space where model $j$ wins. Define $\lambda_{ij,h}$ as the density of a top tie between $i,j$ at zero margin, without normalization by the chance of their being the top pair. In full score coordinates this is the integral of $f_h$ over $x_i=x_j\ge\max_{l\ne i,j}x_l$, divided by $\sqrt{2}$, the norm of the gradient of $x_i-x_j$. Put $D_{ij}=\|z_i-z_j\|^2$ for the deployment embedding, using uppercase $Z$ for the unrelated selection noise. Put $V_{ij}=Z_i-Z_j$.

**Small-noise comparison.** Write $\Sigma_h=E[ZZ^\top|H=h]$. For two independent files on a common prompt draw,
$$
R_F(\tau)=\tau E_H\sum_{i<j}D_{ij}\lambda_{ij,H} E[|V_{ij}-V'_{ij}|\mid H]+O(\tau^2).
$$
For fixed deployment utilities $u=(u_1,\dots,u_J)$ the signed gain from averaging assignments is
$$
G(\tau)= E[u_{W_0}-u_{W_\tau}]
= -\tfrac{\tau^2}{2} E_H\sum_j u_j\int_{C_j}\!\operatorname{tr}(\Sigma_H \nabla^2 f_H(x))\,dx+o(\tau^2).
$$
The **main effect of files** is $R-R_P=O(\tau^2)$, so whenever the first coefficient is positive the interaction is a $1-O(\tau)$ share of $R_F$. In this regime $G=O(R_F^2)$, without a guaranteed sign. The constants depend on the population. A small empirical disagreement by itself gives no uniform quadratic guarantee.

**Proof.** Fix the state and files. Movement between two different maximizing regions requires crossing a shared top boundary within $O(\tau)$ of the unperturbed scores. The set within $O(\tau)$ of two distinct top boundaries has probability $O(\tau^2)$ by integration in two independent contrasts. Elsewhere the switch across the $i,j$ boundary occurs in an interval of $x_i-x_j$ of length $\tau|V_{ij}-V'_{ij}|$. Integrating in that contrast, the bounded first derivative yields the first expansion. In contrast the probability of choosing $j$ is
$$
E_{H,F}\int_{C_j} f_H(x-\tau Z)\,dx .
$$
Taylor expansion, conditional centering and uniform integration of the remainder give the second display. Without taking the expectation over files the conditional vector of winner probabilities changes by $O(\tau)$ uniformly in the file. Its squared deviation from its mean is $O(\tau^2)$. Apply Section 1. This argument counts transitions through any top boundary, including changes involving more than the currently observed top two.

**Binary version.** Let $X$ now denote the signed gap between two models with density $f$, independent of an additive centered error $\tau V$. If their deployment difference is $\delta$ then
$$
\Pr(W_\tau\ne W'_\tau)=\tau f(0) E|V-V'|+O(\tau^2),\qquad
G(\tau)=\tfrac12\delta\tau^2 f'(0)E[V^2]+o(\tau^2).
$$
For a symmetric prompt distribution $G$ can vanish. For normal margins with positive mean, $f'(0)>0$, so the sign is determined by alignment with the deployment decision. The same switch rate can conceal a positive, zero or negative effect. At an exact zero-mean normal margin of unit variance and independent standard normal file noise, joint risk is $1/2$, file total effect is $\arccos(1/(1+\tau^2))/\pi$ and the prompt total effect is $\arccos(\tau^2/(1+\tau^2))/\pi$. These follow by measuring the angle between two Gaussian sign tests. They illustrate the dominance of interaction. The connection between Gaussian surface measure and noise sensitivity has substantial prior art, including [Kane](https://arxiv.org/abs/0912.2709). Instability versus classification risk is also an existing theme in [Sun, Qiao and Cheng](https://people.math.binghamton.edu/qiao/papers/2016SNN.pdf). Here deployment utilities need not agree with the selection margin and the variance decomposition is over evaluation choices.

**Using r independent files.** Conditional on the state, average their errors. For fixed bounded iid files, a third-order derivative bound makes the second-order Taylor remainder $O(E\|\bar Z\|^3)=O(r^{-3/2})$ by finite fourth moments. The leading gain coefficient scales as $1/r$. The boundary error is $O(E\|\bar Z\|^2)=O(1/r)$, by applying the same strip bound at the realized magnitude. By the central limit theorem with bounded second moments, $\sqrt r E|\bar V_{ij}-\bar V'_{ij}|$ tends to $2\sqrt{\operatorname{Var}(V_{ij})/\pi}$ in each state. The file main effect is $O(1/r)$ by the same conditional Lipschitz bound and Jensen. These repeated files consume no new scalar calls if all endpoint scores are already stored.

## 3. When not to expect the rates

Suppose the two averaged scores always tie. Break the tie in favor of model one, and perturb the gap by an independent sign times $\tau$. Every positive $\tau$ gives switch probability one half and averaging gain $\delta/2$. All variation comes from the file main effect. If instead every averaged gap is at least 0.1 in absolute value, bounded perturbations below 0.1 have no effect. Both statements hold on finite tables. Nor is conditional centering alone sufficient without some regularity near the boundary. To see this, let the gap be uniform on $[-1,1]$, and add a symmetric sign times $\tau$ only on the positive half. Averaging has gain $\delta\tau/4$ for $0<\tau<1$.

Test smooth approximations against the actual discrete tie and margin distribution, including the atom at zero. Report their errors. A description at small noise is no warrant for extrapolating to large noise or a new benchmark. Large effects in an archive can arise from genuine changes in distribution or a persistent proxy bias.
