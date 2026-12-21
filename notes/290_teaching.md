# 290 | What does an agent need to compute to act, and to learn from acting?

17 December 2026, 01:16 UTC. Mathematical proposal. Learning the reusable parts of the agent can save neural calls. The stronger question is which calls become unnecessary *even for improving the neural component*. If it is cheaper to act than it is to learn, can a self-improving harness know that difference before querying the model? How should all three components change it?

### Oracle and outputs

One subroutine takes a public set of actions with a matroid constraint and maximizes total score over its bases. A cheap vector u comes from a learned program executed on tool descriptions plus an episodic read. A neural residual t_e in (−B,B) is available at cost c_e for each action e. Use a bounded neural contribution by construction. A fixed lexicographic tie break is used for all inputs. One batched, nonadaptive decision must say which scores to reveal. Require correctness for every independent completion in the box. This is a worst-case black-box requirement. It ignores dependencies between outputs of the same network, and a deterministic score oracle is assumed. It need not describe the minimum adaptive cost after seeing specific values.

The actor must reproduce the exact maximizing basis T at u+t. In addition the learner requests the vector of all single-exchange margin violations on T at margin r>0. Each entry for i in T and j outside T with T−i+j a basis is

    [r − ((u_i+t_i)−(u_j+t_j))]₊.

This suffices for the current loss and score derivatives of the half squared hinge, its sum, and many maxima, using zero derivative convention on the flat side. An agent can use such a lesson when a proposed solution is verified, with only binary feedback. A loss defined against a *different* reference basis after a failed attempt is a different problem. A verification bit can say yes even if every violation below r is zero.

### Two optimal query sets

Let D be the lexicographic best basis for u. E(D) contains ordered feasible pairs (i,j) as above. Define Q(r) to be all ends of pairs in E(D) with u_i−u_j < 2B+r. Let r=0 for pure acting. Then

1. Q(0) is the unique inclusion-minimal sufficient set for acting.
2. Q(r) is the unique inclusion-minimal sufficient set for acting and returning the vector of margin violations at the **realized** best basis. Necessity for the additional queries holds even if the realized best basis will remain D and be accepted.
3. Consequently the exact one-round cost for acting and teaching is the minimum, over arbitrary reference bases S, of the total endpoint costs on the same comparisons of S. D attains the minimum at every r. The extra cost over acting alone is the sum of costs of the actions whose smallest incident cheap exchange gap at D belongs to [2B,2B+r). Use +infinity for an empty neighborhood. This difference can be the entire menu, even on a uniform matroid.

### Proof

If e is absent from the marked endpoints of any fixed S, every incident exchange at S is robust by more than r even after adding t. Consider e in S. If an optimal basis excluded e, symmetric basis exchange would supply an f in that optimum outside S which could be exchanged both ways with e. Strictly improving that optimum contradicts maximality. For e outside S use the same argument interchanging roles. Moreover each conclusion survives an adverse change of r in e's own realized score alone. Thus every exchange touching e at the realized optimum has gap greater than r, since an exchange of gap at most r would tie or improve that perturbed optimum with a different membership for e. To spell out the tie case, the perturbed problem still has every optimum agreeing on membership for e. The previous optimum remains optimal under that perturbation since all bases agreeing on e receive the same shift. Replace all unrevealed scores by the centers. The full and replaced completions have the same fixed membership outside the query set. Every compatible basis has the same shift in total, so the lex winner is unchanged, including on ties. Every violation touching those unrevealed elements vanishes. The rest can be returned exactly.

For necessity to act, take a marked exchange (i,j) at D at gap d<2B. Choose b strictly between d/2 and B. Add +b on D and −b off D. Also raising j to +b still leaves D best by the same tie break. Lowering i alone from +b to −b then makes D−i+j better. Thus the i query is mandatory. Instead start with i already lowered, raising only j. The same argument requires j. The initial choices never decrease a D-versus-competitor score difference relative to the center.

For necessity to teach, take any marked exchange at gap d<2B+r. Choose h strictly between max(0,d−2B) and min(r,d+2B). Set t_i=(h−d)/2 and t_j=(d−h)/2. Put every other residual on D equal to some b with |h−d|/2<b<B, and all others at −b. The exchange (i,j) has realized gap h and all other feasible exchanges are strictly positive by the center optimality and construction. D is the unique best basis. Small perturbations of either t_i or t_j alone leave it optimal and change an entry of the violation vector. Both scores are mandatory. By using D as S the sufficiency bound attains these two lower bounds. For the extreme price example put all k chosen scores above all k rejected scores by exactly 2B on a 2k-action rank-k uniform matroid.

This also gives necessity for the nonnegative sum of squared violations when the winner is returned. In the construction each affected term involving i or j moves in the same direction with respect to that coordinate and the active one moves strictly. With the cheap vector and other states held fixed, omitted neural prompts have zero score derivative. Updating parameters through the surviving prompts still affects unrelated outputs on the next request. A change of the program, memory or parameters invalidates a certificate at the old state.

### Joint objective

Work with the empirical state (agent plus program plus store) on *previous* approved bases S. For each request let A and C take exchange differences of program and memory features. Define d=Aw+Cv and h=t_rejected−t_chosen. A convex upper bound on weighted inference or teaching calls is

    sum_e c_e/kappa [2B+r+kappa + max_{a incident to e} (−d_a)]₊ .

Use zero if no incident exchanges. The previous proof shows validity for any approved S, even when scores have moved and S is no longer optimal. Smooth with a null class. Add an accuracy term, the max positive violation over pairs of a request (or a smooth upper bound), and the sparse program and kernel memory penalties of 285. Both terms contribute to the signed corrections for program and memory, but only the accuracy term need contribute to the model's update. With a differentiable hinge or compactly supported smooth maximum this can screen additional model calls. For a *fixed* reference outside the realized winner, marking every pair at that reference with possible positive violation always suffices for that reference's margin signal, even if a different query set could be optimal. Counterfactual re-fitting of code and memory may require more scores. Charge it.

Experimental direction. Compare actual usage after learning against the *identical* bounded agent that calls every action. Vary B and the cost weight. Compare to a program with no calls, no external components, standard search, unbounded scores, post-training distillation, uniform sample budgets, and a static residual bound. Audit worst-case exactness and measure how much end-to-end behavior is covered by the theorem. On controlled workflows, the tool shortlist and maximum typed tree are matroid routines. A path optimizer is generally not. Pay for all valid links for a path or prove a separate bound. A model trained on clipped residuals should beat variants which happen to have a favorable score scaling. Include a real cost-aware deployment that changes model usage while the system is still learning.

### Precedents

For the actor alone, uncertainty matroids and query verification are established. See Merino and Soto (ICALP 2019) and [Diwan et al.](https://arxiv.org/abs/2512.17116). In particular minimum-cost checking of a known basis given a realization can use vertex cover. Here costs charge a batch fixed before any residual, all widths match, and the target expands to *the very update* induced by the still-unknown winning basis. The actor statement and a reduction by interval enlargement may be close to existing results. Search cost-sensitive learning, interval optimization, active ranking and safe gradient screening before claiming novelty. No priority claim at this stage.
