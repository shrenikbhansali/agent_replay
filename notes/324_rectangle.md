# A lower bound on how often joint edits need feedback

17 December at 05:43 UTC. Working mathematics. We study a fixed fresh request. The question is **whether the effect of a model update on the final reward depends on a change to the harness**. Vary the editable program and memory independently or treat them as one external component. There is a sharp bound that does not use training trajectories, continuity, a particular response model, or the rewards.

## Observable quantities

For independent choices of versions X and Y of two subsystems, let f(X,Y) be the resulting complete terminal answer. The two version sets can differ in size and probability law. All choices must be executable in combination. Fix all other randomness. Only assume that each answer a has the same unknown utility z_a wherever it occurs, plus an optional known computation cost. Use the entire trace as the answer if the unknown utility depends on the trace. Use fresh independent X′,Y′ with the same marginal laws. Write A=e_f for a one-hot action vector and

    L = A(X,Y) − A(X′,Y) − A(X,Y′) + A(X′,Y′).

The unknown part of the interaction is Lᵀz. If each z_a can be chosen independently in [0,1], the exact minimum number of raw outcome queries, conditional on the four choices, is ||L||₀. A raw query means evaluating one answer, with no previous feedback. A coordinate with nonzero coefficient cannot be inferred from other coordinates. Even with only binary outcomes, two assignments differing on just this coordinate are possible. With known entries discard their columns before counting. The minimum is also necessary to guarantee error strictly below 1/2 on an individual interaction, by integrality. This is about exact per-request assessment. Monte Carlo estimates of the mean over requests require a different bound.

Define the observable probabilities

    p = Pr[f(X,Y) ≠ f(X′,Y)],    q = Pr[f(X,Y) ≠ f(X,Y′)],    r = Pr[L ≠ 0].

Thus p and q measure sensitivity of the answer to a change on either side. The event L≠0 means we need some new information to know the reward interaction. It does not mean that the unknown interaction is nonzero. Equivalently there is at least one horizontal and at least one vertical change on the four sides. Indeed two multisets of size two have the same elements exactly when they can be matched in one of the two possible ways. Either matching makes a pair of parallel edges constant.

## Theorem

For every deterministic f on finite sets with arbitrary independent version distributions,

    p q ≤ r ≤ 2 min(p,q),         2 p q ≤ E ||L||₀ ≤ 4 r.

Both lower constants are optimal. For the first lower bound, equality holds precisely when, after restricting to the supports and collapsing duplicate rows and columns, no answer repeats along a row or a column. This includes constant and single-input maps. For example, an exclusive-or decision on two independent switches gives r=pq and ||L||₀=2 on every nonzero contrast for any switch biases. The upper bound 2 min(p,q) has asymptotically sharp constant, e.g. a conjunction of two rare events. See the check below.

**Proof.** Fix two rows x,x′. As a function of the column let D(Y)=A(x,Y)−A(x′,Y), δ=Pr[D≠0] and t=Pr[D(Y)≠D(Y′)]. Let q_x denote the probability of two independent answers differing within row x. A nonzero D identifies both answers. Thus if the answers in row x differ on two columns, either D differs, or both differences are zero. In particular q_x≤t+(1−δ)², and likewise for x′. Also t≥2δ(1−δ) by the changes between zero and nonzero. Combining gives

    t ≥ δ max(q_x,q_x′) + δ(1−δ)².

We need the average of the first term. For any set B of rows of probability b,

    E[δ 1{x,x′∈B}] ≤ b Eδ.

Indeed δ is half a squared Hilbert distance between row functions in L²(Y). Its expectation for two independent draws equals the variance of the row function. The variance decomposition on B implies b Var(row | B)≤Var(row), and the left hand side equals b² Var(row | B). The case b=0 is immediate. Now take B={x : q_x≤u}. Subtract from Eδ and integrate in u from zero to one. This proves E[δ max(q_x,q_x′)] ≥ Eδ E q_x=pq. Taking expectations of the display above proves the lower bound with remainder E[δ(1−δ)²]. Interchanging the axes gives the other remainder as well. The upper bound follows by a union bound on the two edges parallel to each axis. A nonzero integer four-term contrast has between two and four nonzero coordinates because the entries sum to zero.

Equality forces δ to be zero or one almost surely, both for row pairs and column pairs. Two different rows must then differ in every column on the support, and two different columns must differ in every row. Conversely, after collapsing identical rows and columns, if neither axis has repetitions, the interaction is nonzero precisely when both collapsed indices change. These events are independent and have probabilities p and q. For the upper constant, let f(X,Y)=XY on independent bits with Pr[X=1]=a and Pr[Y=1]=b. Then p=2a(1−a)b, q=2ab(1−b), r=4a(1−a)b(1−b). Hence r/min(p,q) approaches 2 when both a,b tend to zero.

**Implication.** A very small probability of needing feedback implies the answer is usually a function of a single side, conditional on this request. Predicting by the modal answer given X has error at most q, and vice versa. One of the two predictions has error at most √r. The square root is unavoidable. For OR of independent Bernoulli(ε) versions, each modal prediction makes errors with probability ε(1−ε), and r=4ε²(1−ε)². If p is bounded away from zero the other side's influence q is at most r/p. A mixture of requests can have different decisive sides on different requests and r=0 throughout. Multiplying the marginal averages across requests is invalid.

## Many parts

Let X have d independent coordinates (e.g., weights, program and memory), A the one-hot answer, D=Pr[f(X)≠f(X′)]=Var(A) in squared Euclidean norm. Write w_S for the squared L² norms of the nonconstant orthogonal ANOVA components of A. Then D=Σ w_S. On a random bipartition B formed by fair independent coins, resampling B changes the answer with probability p_B = Σ_{S intersecting B} w_S by conditioning on the other side. The probability q_B of a change on resampling Bᶜ is analogous. Average the two-part theorem over bipartitions (count empty sides as zero). For a pair of nonempty sets S,T, one can choose distinct i∈S and j∈T unless they are the same singleton. The former event i∈B and j∉B has probability 1/4. Consequently

    E_B r_B ≥ (D² − Σ_i w_{i}²)/4 ≥ D (D−max_i w_{i})/4.

Here w_i denotes the singleton contribution. The expected error in drawing a second answer while keeping just coordinate i is D−w_i. Thus for D>0 some function of a single subsystem approximates the whole agent with error at most 4 E_B r_B / D. The same approximation holds for the modal answer. This statement is dimension free. It applies to a product of versions. It need not apply to draws along a single correlated training trajectory.

There is a connection to classical results on Boolean functions near a sum of independent functions such as [Rubinstein and Safra](https://arxiv.org/abs/1512.09045). Their result controls approximation error from Fourier concentration and variance. For one-hot selectors, an expected squared mixed difference also measures higher-order variance. The quantity here is instead the probability of requiring **any** raw feedback and a sharp inequality with its equality cases. Further prior-art checks are needed before claiming a new general result in function analysis.

## How much feedback is needed for all edits of one agent?

On a d-bit version cube with k attained terminal labels let F be the 2ᵈ by k one-hot action matrix. Let T compute all mixed differences of orders two and higher, e.g. all two-dimensional faces already suffice. Its null space comprises affine functions on the cube. By the [linear measurement lemma](320_change.md), the minimum number of real linear observations for exact construction of every interaction is rank(TF). Let D₀ be the span of all x−x′ with f(x)=f(x′). Then

    rank(TF) = k − 1 − d + dim D₀.

Indeed F has rank k. A function in its span is affine iff it is the restriction of an affine function constant on the fibers, exactly a free intercept and a slope perpendicular to D₀. With raw feedback the exact number is the size of the union of supports of TF. An indicator on a Boolean cube is affine only if constant or a single bit or its complement. To see this, its increment along an essential coordinate must be ±1 everywhere on a parallel edge, determining the values at both endpoints of all those edges. Two disjoint nonconstant such indicators must be complements. Hence for k>2 at least k−1 raw feedback entries are essential, and for k=2 either both are essential or neither.

**Pass signals.** With at most one accepted plan and all k possibly rejected, a sequence of rejections must eliminate every nonzero column. The exact worst case with direct pass tests is still the count of nonzero columns. Publicly impossible plans have a known zero and are excluded from the cost. Coefficients of a known invalid action still enter the check of answer sensitivity, with public invalidity recorded separately. In the different model where one of the k labels is guaranteed correct and all can be tested, the exact worst case is k minus the largest multiplicity of identical columns. Leave a largest identical class untested. A rejecting history that stops any sooner is consistent with two different interactions. An early success ends either experiment. The numerical script considers the alternate hypothetical instrument that can also test a single combined 'none of these' outcome. That instrument is not available to the agents.
