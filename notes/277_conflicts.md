# 277 | When does a mistake require learning?

First formulation December 16 2026, 23:34 UTC. Internal working note. The new idea is to derive a contrast for model training by optimizing away all the information the other parts of an agent could supply. Call a training example an improvement opportunity for the weights only relative to the *joint* abilities of the harness and memory. A mistake made before allowing the program to adjust is not sufficient evidence. Corrected mistakes can be necessary training data if the corrections conflict on other tasks.

### A testable class

A task x has a finite menu of possible actions i. Contextual scores s(x,i) come from a neural policy. A harness implements greedy weighted selection subject to a matroid on that menu and can change one reusable priority b_i per action. It receives contextual support c_i(g(x)) from memory. The total score is s(x,i)+b_i+c_i(g(x)). This includes choosing a tool, a fixed number of tools, and a maximum-weight spanning tree over directed candidate links considered as distinct edges of an undirected multigraph. A type check can remove actions. An arbitrary sequence planner is not a matroid. No claim that all agent behavior is captured. A matroid here is an executable component inside a large agent.

A verified trace for x supplies a valid basis T_x. Every admissible single exchange of i in T_x with j outside T_x imposes the inequality

    (b_i+c_i(k)) − (b_j+c_j(k)) ≥ s(x,j)−s(x,i)+ρ ≡ h_a,   k=g(x).

This is sufficient to make T_x optimal by greedy exchange (ρ>0 ensures uniqueness). It is necessary at the stated exchange margin. For the tree, i must lie on the unique tree path between endpoints of j. Index by comparison a and draw an arc from (k,j) to (k,i) of length h_a. Allow only keys that can actually be computed from a current request.

### Sharp distinction between what the harness and the memory can do

A shared priority vector alone suffices if and only if merging all memory keys leaves no cycle with positive total length. Summing around such a cycle proves necessity. Otherwise longest distances from an auxiliary source of zero-length arcs supply a solution. The positive sum is independent of every per-action offset.

Let each memory vector have infinity norm ≤B. Write u_ki=b_i+c_i(k). Per action, the exact condition is that the range of u_ki across keys is at most 2B. One can recover b_i at its midrange. Insert a directed arc in each direction between copies (k,i) and (l,i) with length −2B. Now all inequalities are difference constraints on u. Every closed walk alternating within-key paths and key changes with p>0 changes must have

    sum of within-key lengths ≤ 2p B.

The sharp least B is the positive part of the maximum of this ratio over closed walks. A positive cycle confined to one memory key is impossible to resolve for *any* B. In particular one key per request reduces to half the positive part of the maximum cycle mean in the action graph, since a correct item and an incorrect item in the same request can never be the same action. When all requests share one key, memory does nothing. The midpoint construction gives a feasible memory and harness if all inequalities pass.

This also gives the exact tradeoff for memory functions subject to |c_i(k)−c_i(l)|≤L d(k,l) as well as |c|≤B. Use cross-key arc length −min(2B,L d(k,l)). At arbitrary new keys each action can be extended by the minimum over training anchors of u_ki + L d(k,k_new), clipped to the old range. This is a Lipschitz extension under a metric or pseudometric. Feasible extension is distinct from good prediction. Price and measure deployment lookups.

### Aggregate costs and a way to select rehearsal data

For a softer notion penalize slack t_x≥0 at price w_x for every task. Drop h_a by t_x on that task's comparisons. Minimize sum_x w_x t_x. In the dual put nonnegative flow on comparison and inter-key arcs. Require balance at each vertex and total mass on the comparisons of task x at most w_x. Maximize sum of flow times the original arc lengths (including negative switch costs). This follows by minimizing the Lagrangian in free potentials and t. Since the primal is feasible with large slack and is bounded below, strong LP duality applies. A decomposition into nonnegative directed cycles discards negative cycles, and there exists an optimum using only profitable ones. For B=0 one may collapse keys. Equivalently enforce capacities on differences from a global center instead of all-pairs arcs. No optimization problem needs a hidden label at deployment. The loss is convex in the vector of scores, not necessarily in neural parameters. A maximizing flow gives subgradient weight f_a times (score of rejected − score of verified alternative) for each comparison a. The sum of these subgradients along any global action offset vanishes by balance. Optimizing the local gap of an individual misclassified trial does not have this property. For an individual without a conflict there is no need to update the weights. Zero total flow requires a declared fallback if a fixed training budget is desired. Report this.

Stronger resource interpretation for fixed memory keys. Allow a subset K of keys to have separate priority vectors, others only a shared vector. A chosen key with a positive internal cycle is infeasible. Assuming every key internally feasible, to eliminate all contextual errors with unconstrained priority shifts on K one must hit every positive cycle in the graph of shared priorities by a key on that cycle. Conversely this hitting condition suffices. With a unique key for a single revealed pair and a positive length per case this includes directed feedback arc set, so sparse contextual memory can be hard to allocate even when the dense budget question is easy. A positive-cycle packing is an immediate lower bound on the required number of slots. Check minimum-cost hitting, grouped conflicts and the integrality gap against earlier work.

### Falsification plan

These are standard difference-constraint, cycle mean, inverse optimization and order facts applied to a particular learning problem. Do not claim them as standalone original algorithms. The intended contribution is a testable prescription for co-design. Compare contrastive updates drawn from joint conflict flow to hard single-task corrections, uniform verified comparisons, direct LLM training, a shared bias only, grouping only, a static unmodified solver, ordinary lexical or vector recall of successes, shuffled feedback and other strong controls. Include scores on fresh groups and the role of the constraints themselves. Investigate whether an adaptive rule transfers and whether cheaper calibration or a simple learned prior suffices. In fitting biases, capacity and minimum norm matter. Do not select arbitrarily large priorities then compare against regularized competitors. A fitted training loss can be tiny while prediction is bad.

Prior work to check specifically includes matroid and inverse spanning tree optimization, priority learning and revealed preferences, subgradient flow on maximizers, LP duality, Lipschitz extensions, adaptive prompting and residual memory for trained LLM agents. A positive cycle is an obstruction to *this class of shared rules*, not to an unrestricted program. A score shift bound has different units from the number of stored exemplars.
