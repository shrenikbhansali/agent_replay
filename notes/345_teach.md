# Can an agent teach failure-derived changes using only verified successes?

17 December, 07:43 UTC. Working theory, before running the method. A changing collector makes one attempt per task. It can observe the response to this attempt, and train itself with either outcome. Can a recipient that accepts **only comparisons backed by a verified success** recover what this collector has learned? Which portions require negative evidence at the recipient? This is distinct from the earlier question of whether the two collectors discover equally valuable successes [338](338_results.md).

## Setting

The collector has a target change z to action scores, or equivalently to parameters in a specified representation. The recipient sees the approved workflows and can form justified comparisons. In the exact-graph task, a verified workflow identifies the right set of tools and the right typed links. Each chosen tool should beat any distractor in that task. Each selected link should beat any permitted single exchange on the same tools. Both are local lessons a learner can practice. We do not infer that a rejected workflow has a particular wrong tool or link. For problems with nonunique solutions the comparison must be verified some other way.

A public slot i at request x has a prior s(x,i) and a known feature phi(x,i). Concatenate the normalized hidden state for a language model's output rows, the features used by a program for ranking actions, and a memory feature k_x tensor e_i. Here e_i is the vector for a globally named operation. It is well defined for directed connections too. The parameterization absorbs any positive variance factors into the features. The program grammar and any control that is nonlinear in the learned coefficients are held fixed throughout the recipient argument.

A lesson j favors slot i over slot l on an approved request. Its prior margin is o_j. Its feature difference is d_j = phi(x,i) − phi(x,l). Write D for the matrix of these columns. The preconditioned parameters v start at zero. The recipient minimizes

    (1/2)||v||² + sum_j a_j ell(o_j + d_j^T v),   a_j ≥ 0,

where ell is differentiable and convex with a finite strictly negative derivative at every finite margin. Examples include logistic loss and a linear negative margin. The weight a_j tells the recipient how much to practice that approved comparison. We also consider unweighted lists of comparisons of a prescribed length. Arbitrary real-valued weights and short unweighted lists are different communication models.

## What can be taught?

**Observation 1.** The set of achievable continuous recipient parameters is exactly cone(D). In particular the result is independent of the prior scores and of the choice among the above losses. For a fixed target v the least total training weight is the value of the linear program

    min_{f≥0, Df=v} sum_j f_j / (−ell'(o_j + d_j^T v)).

Proof. The recipient has a unique minimizer by strong convexity and existence follows from the tangent lower bound on ell. At that minimizer v = D f with f_j = −a_j ell'(o_j + d_j^T v) ≥ 0. Conversely, for any nonnegative f use the weights in the displayed expression, evaluated at v = Df. The first-order equations hold at that v and suffice. The weight formula also proves the least-cost assertion. For logistic loss the multiplier is 1 + exp(o_j + d_j^T v). Large margins can therefore make exact transfer costly.

For any fixed linear map T to predictions or to part of the parameters, the least observable mismatch is exactly dist(z, cone(TD)). The cone is closed because it is finitely generated. The dual characterization is the maximum of u^T z over unit-ball vectors u with D^T T^T u ≤ 0. Project z onto the cone to obtain y. The unit residual (z−y)/||z−y||, if nonzero, is feasible by optimality and complementary slackness and attains the distance. This identifies an observable direction in which no approved replay can achieve the target. Parameter distance alone need not imply different decisions.

**Special case.** For a program of reusable action priorities alone, draw a directed graph on names, with a unit column e_i − e_l for a lesson i over l, an arc from l to i. To teach z the necessary and sufficient conditions are zero total sum and nonnegative sum on every set with no outgoing arc. Necessity follows by summing net inflow. For sufficiency attach a source to negative-balance vertices and a sink to positive-balance vertices, with the required supplies and demands, and uncapped comparison edges. The finite minimum cut condition is exactly the displayed family of inequalities. Equivalently use Farkas' lemma and the level sets of a monotone vertex potential. On a strongly connected component any zero-sum change supported there can be taught. The cheapest positive teaching weights are a min-cost flow. These are applications of standard optimality, projection and flow arguments.

## Joint learning can destroy separate teachability

For a request x let b_x be the vector of local net flows. A valid lesson moves one unit from the losing slot to the winning slot. Let A_x be its local incidence matrix. Write W_x and R_x for matrices whose rows correspond to the same slots in the weight and program channels. Each includes the required scale factors. For the memory channel first assume one distinct global name per local slot, including whether it is a node or directed link, with zeros on absent coordinates. Let J_x embed local slots at these global addresses. The **same** local balances must satisfy all three equations

    w = sum W_x^T b_x,      r = sum R_x^T b_x,      M = sum k_x (J_x b_x)^T.

Let P index approved requests and F the failures. Put G_XY = K_X K_Y^T with the keys in the rows of K. The message is allowed to use only comparisons indexed by P.

**Proposition 2.** If G_PP is positive definite, a target (w,r,M) is achievable if and only if

1. M belongs columnwise to the span of the approved keys.
2. The unique coefficient matrix C = G_PP^{-1} K_P M has rows of the form (J_x b_x)^T on their corresponding requests. Each b_x satisfies the flow inequalities on its **own** directed comparison graph.
3. The recovered balances also give exactly w and r in the equations above.

The minimum total weight for that joint target is the sum of independent minimum flow costs at the approved tasks at the prescribed target margins.

Proof. Multiply the third equation on the left by G_PP^{-1} K_P to fix every row of C. Injectivity of J_x recovers the local balance. Local flows are equivalent to the cut conditions above. If the other two equations also hold, these same flows recover the three parameter blocks simultaneously and Observation 1 gives explicit teaching weights. Each term in the weight objective then belongs to only one local flow with fixed demand. Conversely every feasible recipient must have precisely those balances.

For example a single approved pair with identical one-dimensional increments in the weight and memory channels can separately match 1 in weights or 2 in memory. No amount of its joint practice attains (1,2). With independent coefficients per part the restriction vanishes. This is an obstruction from how the harness distributes learning, even when each component is individually teachable.

**Corollary 3.** Let the target memory have the form K_P^T C_P + K_F^T C_F. Every positive-only replay incurs squared memory error at least

    trace(C_F^T [G_FF − G_FP G_PP^{-1} G_PF] C_F).

This is projection onto the orthogonal complement of the approved keys. It is sharp after relaxing the local constraints and the two other channels. It is also the achievable joint error when the projected coefficient matrix C_P + G_PP^{-1} G_PF C_F satisfies the remaining requirements of Proposition 2. With mutually independent keys the error is positive when any failed request carries nonzero memory. A diagonal jitter will mechanically create an independent component, so the observable consequences at **new** requests require a separate test. Orthogonal directions invisible at deployment can be discarded. For singular keys, orthogonal projection with a pseudoinverse still gives the bound. Unique local balances would then require a separate argument.

## Why the lesson restriction is meaningful

In the 335 planner every admissible approved graph induces a local positive gradient in the comparison cone, conditional on the current program control. For tools, the derivative of the accepted log probability with respect to local scores is the chosen set indicator minus the expected set indicator. The difference to any other equal-size set is a sum of exchanges from distractors to approved tools. For connections, hold the tools fixed. Each allowed oriented tree is a spanning-tree basis in the multigraph of admissible directed links treated as parallel undirected edges. For any other such basis, the exchange graph between removed and added edges admits a perfect matching. To see this, contract the common edges and consider the fundamental paths of a subset of added edges in the approved tree. Those paths must span the added subset. Their union has size at least the subset's size by independence, so Hall's condition holds. A path bonus changes the expectation over trees but preserves the decomposition. Thus the accepted contribution is representable with nonnegative local lessons. The path-bonus gradient itself is outside this claim.

At a rejected graph whose current probability is p, the signed multiplier of that same log-probability gradient is −(1−epsilon)p/[1−(1−epsilon)p] for the rejection log score. The failed request is absent from the admissible lesson archive. Its negative update need not lie in the positive cone of other requests. The actual portably teachable portion depends on the other observed successes and on the architecture. This suggests **choosing which verified comparisons to practice by projecting the collector's target**, and testing which modules to train together.

## Positioning and tests

[Teaching dimension of linear learners](https://arxiv.org/abs/1512.02181) uses the optimality conditions of regularized learning to study teaching. [Dataset distillation](https://arxiv.org/abs/1811.10959), [GRAD-MATCH](https://proceedings.mlr.press/v139/killamsetty21a.html), [gradient-matching rehearsal](https://arxiv.org/abs/2203.14544) and [GCR](https://arxiv.org/abs/2111.11210) are precedents for subset selection or compression using gradients. [Implementation](https://github.com/decile-team/cords/blob/8d10c7f5d96e071f98c20e4e9ff4c41c2c4ea2af/cords/selectionstrategies/SL/gradmatchstrategy.py#L77-L91) uses nonnegative pursuit over example gradients. [SDPO](https://arxiv.org/abs/2601.20802) uses [teacher and student token distributions](https://github.com/lasgroup/SDPO/blob/7c457fc1b1f636ae794eb0362ba37d4743b06fbc/verl/trainer/ppo/core_algos.py#L1085-L1104). We cannot claim gradient matching, optimal teaching, network flows or using positive behavior as new. Our proposed mechanism uses **which components must share a lesson** and what failure information can be taught using only justified comparisons at other requests. The meaningful controls are unconstrained access to training feedback, independent component practice, matching per successful workflow, uniform positive practice and learning from the unmodified approvals alone.

A scheduled list of examples is itself an information channel. There is no information secrecy guarantee, bit-rate advantage or claim that a transmitted real coefficient is free. To address this, compare fixed-length messages of just identifiers with no target model, coefficients, rejected plans, teacher logits or counters available at replay. Count full training and communication costs, and evaluate the decisions on new tasks before calling small approximation errors useful.
