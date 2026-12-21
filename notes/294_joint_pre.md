# 294 | A planner that can learn the value of looking at its weights

December 17 01:34 UTC. Trials 290–293 distinguish the cost of acting, the cost of possible learning at deployment, and the cost of re-fitting after a real weight change. On development, simply rescaling neural scores after all the code has been fitted causes large losses at small model budgets, especially at 7B. We want to teach the *agent* which parts of its job can be executed without calling the LLM. Use a cheap learned external score and a positive learned amplitude per action. Fit code edits w, transferable gates θ and signed episodic corrections together to approved actions.

### Model and training

Keep the interpretable library and request kernel from 285. The reusable program now has one set of rules for priorities and a separate set for the maximum influence of the neural component. For action occurrence i scored on request k let

    u_i = φ_i·w + memory(k, action_i),
    b_i = β + g_i·θ,    t_i ∈ (−1,1),
    score_i = u_i + b_i t_i.

The features g_i include a constant and a few local signals of evidence, type and ambiguity. They are nonnegative. θ≥0, β is a positive floor. A fixed range is a baseline. Neural labels are the tanh of standardized yes/no answer logits. Evaluation calibration uses approved tasks only. A practical call-saving agent will require a fixed calibration or a charged set of calibration calls, since even just recalibrating all prompts defeats a saving.

On verified cases with accepted-versus-rejected swaps a=(i,j), let A be the matrix of rule contrasts. Write d_a=u_i−u_j, p_a=b_i t_i−b_j t_j, and N the number of verified cases. Minimize

    ∑_a c_a [r−d_a−p_a]₊²/2 + λ C + ||w||²/(2R) + N ζ ||w||₁
        + ||memory||²/(2M) + N γ ||θ−θ₀||²/2,

where c_a is fixed before learning and positive and the memory norm is the RKHS norm. Leaving out any learned channel sets its value to the declared baseline. The deterministic compilation term C is

    N/(κ |E|) ∑_{i∈E} τ log(1+ ∑_{a incident to i} exp((ρ+κ+b_l+b_j−d_a)/τ)),

where (l,j) are the two actions in the incident comparison a and E contains occurrences with any comparison. For ρ=0 this upper bounds N times the fraction of such occurrences that can require a call to act, averaged over the training archive as a pool of occurrences. For ρ=r the same bound covers the margin signal. A *specific* archived reference basis may be suboptimal today. Nevertheless the symmetric-exchange argument of 290 makes it an upper bound at the same public state. For a fixed target under a new weight vector and the same external state it covers the fixed-target teaching computation as well. The bound is for the matroid subtasks, so we count the more complicated directed path subroutine separately in the scored agent. A bound on the archive is no guarantee on new tasks. In-sample use of a store can make this bound too optimistic as a predictive criterion.

### Diagnostics

The program is convex conditional on the returned neural values. The two terms contribute nonnegative forces f and c on comparisons (loss and calls). Their sum induces the code update and episodic store. The gate gradient uses ∑_a[f_a(g_i t_i−g_j t_j)−c_a(g_i+g_j)] as its negative data gradient. The neural gradient uses **only f**, amplified by the learned gate and the tanh derivative. A tangent lower bound for both data terms, followed by independent exact regularized minimizations, gives a primal–dual gap and a safe screening radius in the strong-convexity norm. Use it to check numerical error and the implementation. A second, coordinatewise test uses known optimal answers to price the evidence required to reproduce a learned agent.

First compare deployed policies with the same approved inputs on development, using nodes, whole graphs, action cost, learning cost, and the refit certificate. Match action density against constant widths and standard assistance, swept price and width. Controls include no neural contribution, unbounded 286, inactive external supervision, zero or shuffled memory, an independent program and episodic fit and task-level as well as action-level gating. Use no extra GPU predictions for this comparison. Run actual sparse execution and train the neural component with the resulting residuals in subsequent experiments. All these decisions are exploratory. More ambitious tests require different generators, a held-out suite and realistic service.

