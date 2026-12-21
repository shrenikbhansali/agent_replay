# Can an agent test a change while learning from the very same verdict?

December 17, 12:59 UTC. [What the archive can learn](381_simulation.md) · [One-task baselines](377_precision.md) · [Which comparisons matter](390_results.md)

An agent has several proposals for its next version. They may differ in their weights, which successes they retrieve and the program that selects a final answer. It receives one verdict per request. The verdict must supply training examples and maintain its memory. The agent also needs an accurate estimate of which changes help. How should it distribute its submissions? Could it measure the gain more accurately by waiting for earlier outcomes and then deciding which versions to test on later requests?

The result below gives an exact answer for a block of public proposals, a prescribed distribution of learning records for each task and joint squared error of any vector of **unbiased** comparisons of the versions. The records and estimates can use the same observations. We allow the tester to pool observations, choose the task order, randomize jointly, decide adaptively and estimate everything at the end. Its minimax error is attained by independent submissions with a per-task estimator. The conclusion requires a worst-case guarantee for all assignments of hidden outcomes. A simulator that knows a useful cross-task prior may have much lower average error. The calculation is per block. It leaves open the choice of the learning target and which versions to generate.

## A finite experiment

Index tasks by $t=1,\ldots,T$. All menus and targets have already been fixed. Nature can choose **any** state vector in $\prod_t S_t$. On task $t$ we take exactly one action $a$ and see one symbol $o$ with known conditional law $L_t(o\mid a,s_t)$. Allow a null action for a skipped task. Actions, states, symbols and record alphabets are finite. Observation noise is independent from task to task given the states and actions, in the sense of fresh noise at each step. The agent has private randomness. Except for the stated feedback, it has no information about the state. Two obligations hold for every fixed state vector.

* The agent outputs a learning record $H_t$ with specified marginal law $K_t(\cdot\mid s_t)$. One record can include the update to several stores, empty writes and shared coins, so $K_t$ can specify dependence between the stores. We can additionally require the conditional **product** law of the records across tasks. The minimax value will be the same. Applying any fixed training and memory builder to those product records reproduces its joint distribution.
* It returns a random vector $Z$ with $\mathbb E_s Z=\sum_t F_t(s_t)$, where $F_t$ is specified in advance. It may include importance weights, division by $T$, multiple interactions or a linear transformation representing relative priorities. Loss is $\mathbb E_s\|Z-\sum_t F_t(s_t)\|_2^2$. The archive law is marginal over the measurement. Independence of the estimator and the records is **not** required.

Let $P$ be any compact convex set of arrays of task action probabilities. For each fixed state vector, the tester's unconditional action marginals must belong to $P$. It can express minimum submission probabilities, or an upper bound on the sum of expected departures from a reference policy. This is an expected budget. A hard cap on the realized total number of departures is a different problem.

## Independent finite program

For each task write $p_a$ for the probability of action $a$, $r_{aoh}$ for its probability times the conditional probability of recording $h$ given $a,o$, and $x_{ao}$ for its probability times the reported vector on observing $o$. Suppress the task index locally. Optimize over $(p_t)_t\in P$ subject to
\[
 r_{aoh}\ge0,\quad \sum_h r_{aoh}=p_a,\qquad
 \sum_{a,o}L(o\mid a,s)r_{aoh}=K(h\mid s),\qquad
 \sum_{a,o}L(o\mid a,s)x_{ao}=F(s).
\]
The last two constraints hold for every state and, where relevant, record. Remove observation symbols impossible for a particular action. Define
\[
 V(s;p,x)=\sum_{a,o}L(o\mid a,s)\,\frac{\|x_{ao}\|^2}{p_a}-\|F(s)\|^2 .
\]
Use the closed perspective at zero, with zero cost for $x=0$ and infinite cost otherwise. For a state with zero probability of a symbol the corresponding term is zero. We consider finite-risk solutions. This is a finite convex program with an epigraph variable for the largest $V$ in each task.

**Theorem.** The exact minimum worst-case loss among all adaptive strategies is
\[
 \mathcal R^*=\min_{p,r,x}\ \sum_t\max_{s_t\in S_t} V_t(s_t;p_t,x_t).
\]
An empty finite-risk feasible set means that the obligations cannot be jointly met. For any feasible point, draw actions independently using $p_t$, sample each record using $r_{aoh}/p_a$, and sum $x_{ao}/p_a$. It meets the obligations even under the product requirement. Its risk adds for fixed states because errors are independent and centered. This proves attainability since the maximizing states can be chosen separately. A finite sublevel has bounded $x$ by covering every possible symbol with some state, and $p,r$ are bounded. Closedness gives an optimizer whenever the value is finite.

### Why joint or adaptive designs do not improve the bound

Take independent full-support priors $\nu_t$ on the state spaces. The priors are proof devices. Consider any globally unbiased tester of finite worst risk. Set $p_{ta}=\Pr(A_t=a)$, averaged over the product prior and the tester. Convexity gives $p\in P$. Before the tester reaches $t$, the history, timing and choice of its action are independent of $s_t$. After conditioning on $A_t=a,O_t=o$, the distribution of its complete transcript, including subsequent actions, records and estimate, is independent of $s_t$. To see this, integrate over the other states and the private coins. All factors involving $s_t$ in a given transcript equal the single factor $L_t(o\mid a,s_t)$. This argument allows the next task index to depend on all earlier observations.

Set $r_{aoh}=p_a\Pr(H_t=h\mid A_t=a,O_t=o)$, using arbitrary rows of mass zero when needed. Averaging the record requirement over the other states gives exactly the per-task constraints. Write $\mu_t=\mathbb E_{\nu_t} F_t(s_t)$ and
\[
 G_t(a,o)=\mathbb E[Z\mid A_t=a,O_t=o]-\mathbb E[Z\mid A_t=a].
\]
For the random pair $(A_t,O_t)$ this vector has zero mean given the history up to and including the choice of the action on $t$. This follows because the still unseen state has prior $\nu_t$ even given that history. Hence $G_t$ and $G_u$ are orthogonal for distinct tasks. In the two possible orders condition just before the later observation, when the earlier term and the ordering event are measurable.

For each fixed $s_t$, global unbiasedness and the transcript factorization give
\[
 \mathbb E[G_t\mid s_t]=F_t(s_t)-\mu_t .
\]
Indeed the first term averages to the conditional mean of $Z$ and the second averages to its unconditional mean. Thus $x_{ao}=p_a(\mu_t+G_t(a,o))$ is feasible. Also $\mathbb E\langle Z-\mathbb EZ,G_t\rangle=\mathbb E\|G_t\|^2$ by conditional expectation. Squaring the residual after subtracting all the $G_t$ gives
\[
 \mathbb E\|Z-\mathbb EZ\|^2\ \ge\ \sum_t \mathbb E\|G_t\|^2.
\]
Subtract the variance of the target, which is $\sum_t\mathbb E\|F_t-\mu_t\|^2$ by independence. Global unbiasedness makes the left side after subtraction exactly the average conditional loss. The right side becomes $\sum_t\mathbb E_{\nu_t}V_t(s_t;p_t,x_t)$. The latter is the loss of an independently implementable design, possibly dependent on these priors.

Finally maximize over the product of **marginal** prior simplices. The local objective $\sum_t\mathbb E_{\nu_t}V_t$ is linear in this tuple of marginals, convex and lower semicontinuous in the feasible design. Restrict to finite designs, a convex domain with finite loss for all states. The marginal simplex product is compact. Sion's theorem exchanges maximum and infimum, giving the displayed program. Full-support priors suffice for the supremum by mixing each marginal with arbitrarily little uniform mass. Nonnegativity of every feasible statewise variance implies that the infimum of the mixed objective is at least $1-\epsilon$ times the original infimum. This proves the lower bound. The projection itself gives feasibility of the independent program from any feasible adaptive tester.

### Scope

This is a statement about ex ante expected loss of unbiased estimates, conditional on a given panel. It does not imply that a tester cannot use earlier episodes to **change the proposals** or learn a distribution over future problems. It does not claim minimax decision regret or minimax loss over biased estimates. Nor does it require estimates to be numerically accurate conditional on the record that happened to be selected. Prefix quotas whose write law depends on earlier unseen outcomes require separate analysis. A fixed, public block can still be processed by a quota rule after generating independent records.

## One submitted answer and a binary verdict

Merge proposals with identical executable ordered answers. Discard invalid answers, which never win. Suppose the admissible states $y\in\{0,1\}^m$ include zero and the $m$ singleton winners. Additional states, such as simultaneous winners for different orderings of the same multiset, can also occur. Submitting $j$ reveals the bit $y_j$. If $m=0$ everything is known. Otherwise the per-task feasibility rules reduce to two tests.

* The archive must satisfy the affine and common-mass conditions of [381](381_simulation.md). Its **only** additional restriction on the tester is $p_j\ge\ell_j=\operatorname{TV}(K_{e_j},K_0)$ for each class. For a concrete example, with mutually exclusive winners the weight store admits each solved task with probability $\alpha$ and memory takes each nonincumbent rescue with probability $\beta$. If the smaller event is nested in the larger, $\ell_j=\max(\alpha,\beta)$ on rescue classes and $\ell_j=\alpha$ on the incumbent. Feasibility requires the sum of these floors to be at most one.
* The vector target must be affine on the public states, $F(y)=F(0)+Cy$. The only possible columns are $C_j=F(e_j)-F(0)$. Require $p_j>0$ whenever $C_j\ne0$. The optimal reported vector can be taken as $F(0)+(B_j+C_j y_j)/p_j$ with $\sum_j B_j=0$. Its risk in state $y$ equals
\[
 \sum_j\frac{\|B_j+C_j y_j\|^2}{p_j}-\|Cy\|^2.
\]
Absolute reach need not be affine, even when the difference in reach is. An interaction in **submitted** accuracy is always affine. For example the gain from a weight update in harness A less the gain in harness B assigns $+1,-1,-1,+1$ to the four selected outputs. Sum coefficients when these outputs coincide and drop invalid outputs. Disagreements inside each harness can cancel across the two harnesses.

For independent task constraints, optimization separates completely. For a trial distribution $\nu$ on the admissible states, let $u=\mathbb E_\nu y$. Minimizing the expected displayed risk over the offsets gives $B_j=p_jCu-u_j C_j$. The exact value is
\[
 \max_\nu\left[
 \min_{p\in P,\ p\ge\ell}\sum_j \frac{\|C_j\|^2u_j(1-u_j)}{p_j}
 -\mathbb E_\nu\|C(y-u)\|^2\right].
\]
Use $0/0=0$ in the inner infimum, with the support qualification above for the primal. This follows from the same minimax exchange. When only floors constrain the simplex, the inner solution is $p_j=\max\{\ell_j,\gamma\|C_j\|\sqrt{u_j(1-u_j)}\}$ with $\gamma$ chosen to sum to one. If all numerators vanish, any feasible vector minimizes the inner expression. A least favorable prior can be degenerate. Recover a feasible primal independently and certify it using an upper and lower bound. In particular one can evaluate the dual at **any** mixture, so no exact recovery of the maximizing prior is necessary to give a valid numerical gap.

### Two distinct answers

Take the difference in submitted accuracy between two valid, distinct answers. Suppose the incumbent is selected with probability $p$, the challenger with $1-p$. If at most one can win, the smallest possible worst variance is $\max(p/(1-p),(1-p)/p)/4$. To see this, after projecting onto the one-dimensional centered observation space, the three states give points $0,\sqrt{(1-p)/p},\sqrt{p/(1-p)}$ up to reversing the axis. The best offset is the negative midpoint. If both may win there is one more point, the sum of the two positive ones. The value becomes $1/(4p(1-p))$. Both expressions are minimized by choosing $p$ as close to $1/2$ as the archive and service floors allow. In the exclusive case protecting 90% of submissions raises worst variance from 0.25 to 2.25. The bound holds after aggregation across tasks as well, even with adaptive allocation subject to those per-task constraints.

### Relation to prior results

[Aronow and Lopatto](https://arxiv.org/abs/2605.20572) optimize design-unbiased estimation for finite-population totals with a rectangular uncertainty set under inclusion budgets. [Hull](https://arxiv.org/abs/2608.09812) and [Sudijono et al.](https://arxiv.org/abs/2608.13822) establish strong independent-randomization results for bounded treatment effects and also treat biased estimators. [Gupta and Maji](https://arxiv.org/abs/2611.24757) exploit overlap between policies to optimize action sampling and counterfactual estimation. [Logging design for off-policy evaluation](https://arxiv.org/abs/2605.15108) and [augmentation logging](https://arxiv.org/abs/2202.01721) are close optimization precedents. The [one-task geometry](377_precision.md) predates this extension in the project. Our candidate contribution is the reduction for adaptive single-observation finite experiments **under an exact distributional requirement on what the next agent learns**, with arbitrary within-task feedback channels and simultaneous additive contrasts. Independent randomization by itself, inverse probability estimation, optimal baselines and a preference for testing disagreements all have prior art. A theorem about unbiased experiments cannot compete with the unrestricted minimax results on their original loss class.

### Independent checks

[The binary solver](../src/cone415.py) uses rotated cone constraints. The reported bounds use feasible action probabilities and centered offsets on one side, an arbitrary feasible distribution on states on the other. A [minimum enclosing ball](../src/leastfav.py) over the vector observations supplies a separate check for fixed probabilities. [Direct solver](../src/paths415.py) · [Log](../logs/ed-paths415g-7809639.log) · [Solver version and digest](../env/convex415.txt).

The direct adaptive calculation assigns probability mass to each first task, first action, first observation and second action, requiring total first-action mass to agree across potential first observations. It allows a separate output vector at every terminal observation. Each full state pair has its own constraints on unconditional assignment probabilities, mean and loss. It neither fixes a task order nor decomposes the estimate. With probability floors this checks the information bound separately from the law of the records. Of 60 two-task comparisons 20 included stochastic three-symbol feedback. The largest absolute disagreement with the sum of the two one-task optima divided by one plus that sum was 3.25 × 10⁻⁶ or less. All 24 two-answer checks passed. For 1,000 small binary problems with one to three contrasts and two to eight actions, the largest difference between the upper and lower bounds divided by one plus the upper bound was 1.32 × 10⁻⁷ or less. A direct statewise program agreed within 2.77 × 10⁻⁶ by the analogous measure. These are numerical stress tests alongside the proof.

Early tests 7809578, 7809583, 7809585 and 7809626 had convergence failures or a loose certificate. 7809631 exposed poor scaling of a probability near 0.00049 in the direct program. The final runs remove redundant constraints and scale the variables by square root probability when the probabilities are fixed. The original random stream and accuracy thresholds are retained, with 500 trials in the last run in place of 350.

