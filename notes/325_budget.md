# One commitment per task, many changes to the agent

17 Dec 2026, 05:57 UTC. Working theory motivated by [the exact replay](324_results.md). A deployment or verification opportunity is often scarce. We want to compare the joint effect of model updates, memory writes and harness edits without retrying a completed task. The candidate agents must produce **public proposed answers** before the intervention we charge for. This separates candidate generation from terminal execution. For example the candidates can rank the same inspected WebShop configurations or select a graph before the verifier accepts a plan.

## Target

In a batch of already presented contexts i, each combination v of edits would commit to an answer a=f_i(v). The action table is known before rewards. Terminal utilities y_ia are arbitrary in [0,1] and shared whenever the request and terminal configuration agree. Known costs are subtracted directly. The goal is to estimate a vector of contrasts

    G(y) = Σ_i Σ_a c_ia y_ia,    with Σ_a c_ia = 0 for every i.

The vector c_ia is the sum of the coefficients assigned to versions v with f_i(v)=a. Merge before taking norms. For example compare all policies to the current agent, estimate the marginal value of each edit, or compute all two- and three-way interactions on the version cube. Coefficients may include the normalization 1/n and may differ by task. If there is a context-dependent gate over complete agents, one can take c_ia=∇π(a|i) and estimate its policy gradient. More generally any finite-dimensional Hilbert space works.

Only one terminal reward can be observed per request. At most B requests can be verified in total. Allow arbitrary sequential, random, response-adaptive rules, and any estimator with finite second moments **unbiased for every possible table**. The response uncertainty here is rectangular, i.e. distinct actions' outcomes could vary independently. Equivalent known answers, public impossibilities and feedback such as a unique accepted action can change the sharp lower bound.

## Exact minimax theorem

Discard c=0, assume B is a positive integer, use at most one commitment per row and let

    P = {π_ia≥0 : Σ_a π_ia ≤ 1, Σ_ia π_ia ≤ B},
    V(π) = ¼ Σ_ia c_ia c_iaᵀ / π_ia.

Use π>0 on nonzero columns. For any convex function Φ of the error covariance which is monotone in the positive semidefinite order (in particular trace or maximum eigenvalue), the minimax value is min_{π∈P} Φ(V(π)) whenever this minimum exists. For arbitrary Φ one may use the corresponding infimum if not attained. This holds for binary outcomes as well. Allowing an expected budget ≤B for every table, arbitrary adaptivity within this batch and nonlinear unbiased decoders offers no improvement over a single fixed-size lottery.

For total mean squared error, let s_ia=||c_ia||₂ and z_i=Σ_a s_ia. The optimal probability of querying a request is

    h_i=min(1,z_i/τ),     π_ia = h_i s_ia / z_i.

Choose the common threshold τ to spend B, or saturate all active requests if fewer are available. The optimal risk is Σ_i z_i²/(4 h_i), omitting inactive rows. Cauchy–Schwarz within a row and the capped allocation across rows prove this formula. Equivalently if no cap binds the exact value is (Σ_i z_i)²/(4 B).

### Lower bound for every adaptive strategy

Choose independent fair signs σ_i, one per request, and let **every** action on request i have reward (1+σ_i)/2. The true contrast is always zero on this distribution. Let I_ia indicate selection and π_ia=E I_ia under the experiment and signs. The random variables U_ia=I_ia σ_i are orthogonal in L², with squared norms π_ia. Same-request products vanish. For different requests condition on the history just before the later query, on each possible ordering separately. The sign of that request has never been observed. Zero-probability columns cannot have nonzero coefficients.

For an unbiased estimator H, E[H U_ia]=c_ia/2. To see this, fix all other rows, and compare the two all-one and all-zero assignments on row i. On paths selecting a, only y_ia can have been observed in that row. The difference of the expectations of H restricted to these paths equals the difference of its unconditional expectations on two tables differing only at (i,a), since paths not selecting a see the same observations and decisions. The difference is c_ia by unbiasedness. This argument remains valid when later actions depend on this observation. Divide by two, then average over the other rows.

Orthogonal projection onto all U_ia therefore yields E[HHᵀ] ⪰ V(π). Here E[HHᵀ] is the average conditional error covariance because every table in this prior has contrast zero. Jensen's inequality and monotonicity give the claim. The proof deliberately uses unbiasedness off the support of the prior. This is not an unrestricted minimax bound for biased estimators, e.g. shrinkage.

### Upper bound with a hard batch quota

Pick a subset of the requests with inclusion probabilities h_i=Σ_a π_ia and covariance of the indicator vector bounded above in PSD order by diag(h). This is feasible at any integer total. Select one action independently per included request with probability π_ia/h_i. The joint indicator vector has covariance at most diag(π) by total covariance. Use

    H = Σ_selected c_ia (y_ia − ½) / π_ia.

The row sums give unbiasedness. The covariance bound immediately gives Cov(H|y) ⪯ Σ_ia c_ia c_iaᵀ (y_ia−½)²/π_ia ⪯ V(π). Independent all-equal signs as in the proof attain V for this design, even if the signs are fixed. Zero-cost fillers or a dummy request handle slack in the budget. This also gives a proof via a projection determinantal point process with prescribed diagonal h. Indeed Cov(I)=diag(h)−K∘K for a real projection kernel K, where the subtracted entrywise product is PSD. See [Loonis and Mary](https://arxiv.org/abs/1510.06618).

There is a linear-time alternative with only elementary operations. Recursively merge two fractional masses x and y. If x+y≤1 use one Bernoulli slot of mass x+y. If selected, split it between them proportional to x,y. If x+y>1, write s=x+y−1. Use one slot of mass s. When selected, include both. Otherwise include exactly one according to u=((1−y)/(1−s),(1−x)/(1−s)). Continue until only integral slots remain and expand in reverse, with independent splitting bits. The total is exact, and first moments are correct by induction. To prove covariance domination, condition on the slot vector. In the low-mass case the new pair has conditional mean t Z for the merged indicator Z and t=(x,y)/(x+y), and expected conditional covariance (x+y)(diag(t)−t tᵀ). The inductive covariance bound contributes at most (x+y)t tᵀ for this block, with zero off-blocks in the dominating matrix. For the high-mass case the mean is u+vZ, v=1−u, and the sum of the two bounding matrices is (1−s)(diag(u)−u uᵀ)+s v vᵀ. The gap to diag(x,y) is (1−s)u uᵀ+s(I−v vᵀ), PSD since ||v||₂≤1. Integer slots are deterministic. The proof applies to this specific reverse split design.

## Why this is a design for joint edits

With independent binary versions and uniform probability on each cell use the orthonormal ±1 product contrasts. If f^{-1}(a) occupies fraction d_a of the cells, the squared norm of the coefficient for **all nonconstant** contrasts is d_a(1−d_a), by Parseval. For interactions only it is

    s_a² = d_a(1−d_a) − Σ_j (E[1{f=a} X_j])²,

where X_j are independent fair signs. This costs one scan of the cells and linear work in the number of subsystems, even when the set of interactions is large. Two actions receiving the same number of votes can have opposite allocations. A complete face controlled by one switch has zero mass for the interaction instrument, while a parity decision on two switches can require all of it. With two groups on a product of arbitrary discrete distributions the subtracted terms become the squared norms of the centered row and column conditional expectations. Then

    Σ_a s_a² = ¼ E||L||₂² ≥ r/2 ≥ p q/2.

The first equality follows by orthogonality of the crossed row and column residuals. L is the [four-answer contrast](324_rectangle.md). As z_i²≥Σ_a s_ia², this yields a lower bound from the joint responsiveness of the agent alone. Because the columns sum to zero, each norm is at most half the sum of norms. Thus z_i²≥2Σ_a s_ia²≥p_i q_i for the full orthonormal cross-interaction target. For the mean over n requests, total unbiased risk is at least (Σ_i √(p_i q_i))²/(4 B n²). Using p,q computed for a partition of the edit factors also lower bounds the risk for all interactions under the same product law. Constant costs and normalizations must match. A request that produces one answer in all versions contributes zero.

### Limits and novelty check

A joint objective including the performance of each policy can require additional outcomes on exactly those cases with no interaction. The formula applies as stated to contrasts or gradients. One cannot apply it to absolute rewards without checking the zero-sum condition. The estimate is exact minimax for an unbiased estimate of the declared target under the one-commitment restriction. It need not minimize decision regret. A better prior about rewards can help in a real distribution.

Inverse weighting and even support-midpoint centering are established ideas. [Aronow and Lopatto](https://arxiv.org/abs/2605.20572) study a scalar total with bounded outcomes and obtain a sharp independent-inclusion result. A terminal commitment forces mutual exclusion of actions, and our hard count also makes different requests dependent. [Hull](https://arxiv.org/abs/2608.09812) and [Sudijono et al.](https://arxiv.org/abs/2608.13822) study treatment effects including unrestricted estimators and survey experiments. One homogeneous two-arm contrast is closely related. [Variance-optimal augmentation](https://arxiv.org/abs/2202.01721), [logging design](https://arxiv.org/abs/2605.15108), [SEPEC](https://arxiv.org/abs/2202.13234), [model selection by disagreement](https://arxiv.org/abs/2410.13609), and [counterfactual Shapley credit](https://arxiv.org/abs/2607.16999) are relevant controls. The candidate contribution here is the exact adaptive lower bound for the grouped experiment with arbitrary vector contrasts, the simultaneous hard-budget construction, and how the edit pattern determines the attainable feedback rate. The contribution needs an effective continual learner.

