# 291 | Teaching across a whole plan space

December 17 01:23 UTC. Extension of 290. This includes constraints such as directed chains for which a local change may replace every edge at once. Also covers changing memory, learned rules and weight adapters after a successful rollout.

### The single batch

Let F be a finite nonempty collection of distinct subsets of E with scores s(S) obtained by summing elementary scores over S. Break ties in a public fixed order. Each score is a cheap public number u_e plus a call t_e in (−b_e,b_e), b_e positive. Call costs are positive and additive. The learner chooses a single batch before seeing any returns. We require correctness on the product set of all possible returns. Let D be the winner at the center, T the winner after all calls. For r=0 request T alone. For a fixed r>0 also request the vector of violations

    h_P = [r+s(P)−s(T)]₊    for P ≠ T.

This can be used for a margin update on a verified proposal. We require the same teaching signal for all possible acceptances. A learner told that a proposal failed could ask a different question. Let

    δ(S) = max over P ≠ S of u(P)−u(S)−∑_{e∈P△S} b_e,
    Q(r) = union over S with δ(S)<r of S△D.

An empty maximum is minus infinity. **The unique inclusion-minimal batch is Q(r)**. This holds if the vector is replaced by the half sum of squares or its score gradient, provided the winner is also requested.

For the proof, take t_e towards the upper endpoint for elements of S and the lower endpoint for all others. This *simultaneously* gives the infimum of every rival gap. Thus S can win on the open box iff δ(S)<0. A tie for the maximum can be made strict in the interior. Similarly S can be within a strict margin r of the best iff δ(S)<r for r>0. Every winner, and any plan which can have a positive violation, has the same membership as D outside Q(r). Replacing all omitted calls by the center gives a valid completion, shifts all such plans equally relative to each other and preserves both the winner and all violations, including at ties. This proves sufficiency.

To see why an element e in Q(0) is indispensable, there are two interior score vectors giving strict winners of opposite membership. Where both sides are feasible define

    τ(s_{−e}) = max_{P∌e} s(P) − max_{P∋e} s(P\{e}).

This threshold is continuous. On the segment between the vectors, s_e−τ crosses zero. At an interior crossing changing just s_e in two directions switches membership. The other scores give no way to distinguish the two cases. For e in Q(r) outside Q(0) all winners agree on its membership. Some rival with the opposite membership is strictly within r for a realization with unique winner (perturb off the finite union of tie hyperplanes). Changing just e slightly preserves the winner and changes the active violation. All affected violations move weakly in the same direction, proving the result for the scalar loss too. The e-component of its gradient changes strictly because at least one active term varies, with slope one for that component. The winner and gradient here are defined for a fixed selected target with ties broken before differentiation. No derivative through the discrete choice is required.

### Relation to existing work

[Dürr, Merino, Soto and Verschae](https://arxiv.org/abs/2404.17214) study the nonadaptive optimization problem, including thresholds for arbitrary set families, algorithms for matroids and hardness on more complex families. The acting part is closely related prior work. Indeed an element is necessary for the margin signal exactly when lengthening *its own interval alone* by r on both sides makes it decisive in that problem. Other intervals stay unchanged. To see this, suppose e is outside Q(0), so the optimal side of e is fixed. At each s the gap to the best opposite plan is |s_e−τ|. A positive violation involving e is possible iff this gap can be strictly below r. For the special case of common b in 290 the test at the center needs only single exchanges. Simultaneously increasing *every* radius by r/2 gives exactly the teaching mask there. On a family consisting of two disjoint k-element sets, simultaneous inflation instead weakens the test by k r. Treating every neural call as independently uncertain is conservative. On constrained networks the lower bound is an oracle bound, never an unconditional computation lower bound.

### Cost of the learning rule

If training uses dense structured log loss log ∑_P exp(s(P)) − s(T), every element belonging to some but not all plans is necessary, even when the actor needs no calls. At a strict winner the derivative along such an element is the strictly interior probability of membership minus its fixed target bit, hence nonzero. Its derivative in turn is a positive Bernoulli variance. For sums of logistic pair losses the same conclusion holds on the union of comparisons with positive weight for the chosen target. All affected comparisons move in the same direction for a fixed target with one accepted side. By using a margin signal, an agent can instead learn exactly when a cheap program, together with a retrieved memory, already makes both inference and teaching independent of a costly weight evaluation. The saving concerns a specified rule. A saturated loss can learn a worse policy.

### Anticipating the next edits

For a fixed verified target T, let the program and store change jointly by z with ||z||≤R, so u_e(z)=u_e(0)+φ_e·z. Assume t_e can change arbitrarily within its declared interval. We seek a mask independent of z and t. It must recover all violations against the fixed target for each supplied z and arbitrary neural scores, regardless of whether T remains optimal. Take a specified family of rivals P, for example feasible exchanges. The exact minimal set is the union of P△T over rivals satisfying

    u(T)−u(P) < r + ∑_{e∈P△T} b_e + R ||φ(P)−φ(T)||_*.

Use the support function in place of the last term for any compact feasible set. An excluded comparison is always flat. Each included comparison can have positive loss for some z by duality and interior neural scores, making every coordinate in its difference necessary by a local perturbation. Coordinate signs are consistent because the target is fixed. This covers replay through a sequence of weight changes and admissible program edits, and is a test for skipping a neural scoring operation at *every* future replay in that region. It does not infer a missing return and does not reuse a stale one. A decision to change the region, loss or comparisons must precede a new certificate. Any statement about equality of optimizer trajectories requires deterministic per-action calls and identical update order and randomness.

For **unknown** future targets and independent public changes |Δu_e|≤a_e, one batch that must also act at all shifted centers has mask Q(r) at widths b+a. Sufficiency follows by enlargement. Each interior combined completion can be decomposed into public and neural components with slack in the neural component. The necessity argument uses arbitrarily small changes in one coordinate, so it can hold the public change fixed. Correlated edits such as changes of one shared rule need a separate calculation. A pure common shift under equal-sized plans should cost nothing.

### Implementation and limits

For small explicit plan sets, compare each promising S against every rival in its favorable completion, in blocks using binary incidence matrices. Reject S first if D alone rules it out. Only surviving rivals need to be considered at the second stage. If an eliminated S were to beat all the survivors at some completion, a maximizing plan there would itself be a survivor. More directly, if S is outside the margin in its favorable limit some optimal witness there has δ≤0 and beats S by at least r. With open intervals and r=0 ties at this boundary can have δ=0, so retain zero-boundary cases in prefiltering. Use conservative numerical tolerances and double precision. Compare to 290 on all bases of small matroids and independently verify necessity on arbitrary families. Report enumeration cost separately. A directed path choice with an infeasible path family falls back to a typed maximum tree. The two decisions for name selection then wiring use successive batches. A first proposal, a ranked list of eight proposals, and learning under a replay region have different certificates. Never apply the one-proposal acting result to the eight-try stream without a separate argument.


### Learning from any of K ranked proposals

Let 1≤K≤|F|. The agent offers the top K plans in order, stopping if an offer succeeds. Any one can receive the sole positive bit. To preserve all possible transcripts request the list and the same margin signal relative to whichever plan succeeds, using all other plans as rivals. Keep r>0. This is a useful case where the learner's query problem is especially simple. Replace the maximum defining δ(S) by the **Kth largest** number among u(P)−u(S)−∑_{e∈P△S}b_e for all P including S. Then take the exact same union over plans below r. Call the result L_K(r).

Indeed, the favorable endpoint minimizes every rival's advantage simultaneously, so the retained plans are exactly those which can be less than r below the Kth best. This includes all possible offers and all potentially positive violations for all offers. Every plan outside that collection is irrelevant to every transcript. For necessity, any possible change of the first offer's membership forces a call as before. Otherwise that membership is fixed. If a retained plan with the opposite membership can enter the first K, the violation against the first offer is strictly positive for that accepted lower offer. If outside the list but strictly within r of the Kth, its violation relative to the Kth offer is positive. Choose an interior strict realization, perturb e slightly, and either accept the indicated offer or reject its predecessors then accept it. This changes a required output. The scalar and gradient arguments are the same. The theorem explicitly charges learning from the observed winner of a search, including a winning fallback. If the acceptance rule is known to exclude some rivals or feedback traces these lower bounds can weaken.

List generation *without* learning can be far cheaper than this limit even as r goes to zero. For example, a fixed ranking of two disjoint plans needs no queries. Accepting the second after the first fails needs every query if the lesson compares it to the rejected first. For pure list generation one safe batch is the union for δ_K<0 with the self term omitted and a missing Kth item defined as −∞. The self term zero must be dropped for this strict test. This is sufficient but can overquery. If the list has to preserve the chosen **order** too, simply discarding the K fixed winners and computing only uncertain membership at the cutoff is unsafe.

