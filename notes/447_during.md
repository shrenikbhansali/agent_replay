# A student can enter the trial that trained it

December 17 at 15:57 UTC. [Identification and prediction](431_pending.md) · [Ranked deployment](433_rank.md) · [Including the cost of exploration](443_service.md) · [Earlier observation for historical policies](421_after_learning.md). This extension changes the practical role of the trial. We can train a new generator within it, then ask whether replacing its own teacher will improve service on the work that remains. None of its potential outputs need exist when the teacher acts.

### A procedure

1. Each task gets a private uniformly random mark, teacher, student or pending. Only the evaluator needs these marks. The agent may know all the inputs.
2. The teacher serves the tasks marked for it. Give the learner the complete trajectories of all successes. Keep the rest of the assignments hidden. Every request without a released answer still looks eligible.
3. Construct the student from this release. Train its model, write memory and revise how it calls the model and chooses a solution. It can act differently from the teacher on every request. Commit to this solver. The evaluator gives it just the student tasks and releases every success. Again withhold all other mark information. Generation can instead be batched over every unresolved input and the evaluator can choose which answers to submit.
4. The agent can update again using every success. Commit to choices, or to a ranking of where to use the new behavior, before opening failed marks. Count one vote for the student where the teacher failed and subtract one where the student failed. Evaluate a proposed change on the requests it affects. Pending rows contribute zero votes. Decide whether and where to adopt the student under the [joint prediction guarantee](433_rank.md). Commit the remaining attempts. For the next trial, give the agent the entire record.

The step from 2 to 3 can create an arbitrary new solver. The last step can change how deployed solvers are used. Any third solver to be evaluated on these same pending tasks needs its own assignment opportunity. The distinction concerns *when the agent has to commit*. The student may have learned from a highly selective sample and performed poorly on tasks unlike those its teacher solved. The guarantee does not depend on a model of transfer.

### Why the remaining votes are valid

Consider $m$ stages with a private mark for each stage or for pending, independently sampled for every task. A stage solver $f_i$ is any function of the public record so far. Fix the inputs, exogenous learner randomness and all sources of potential outcomes, including solver random tapes indexed by stage and request. Each task has a binary outcome and a success transcript given a solver. A stage cannot update mid-call on other tasks' concealed assignments. A learner that needs more frequent updates can use more stages.

Condition on a particular attainable public record $h$ containing the list of all successful tasks, their stages and their trajectories. If public steps are deterministic functions of these data, conditioning on them changes nothing. Compute all the stage solvers on this record, with each stage using only the earlier prefix. Let $y_{ti}(h)$ be their outcomes on the remaining unresolved tasks $I(h)$. Then the private marks on $I(h)$ are conditionally independent. For a fixed probability vector $p_t$ they have law
$$
 \Pr(J_t=j\mid H=h)=
 \frac{p_{tj} \mathbf 1\{j=*\text{ or }y_{tj}(h)=0\}}
      {p_{t*}+\sum_i p_{ti}(1-y_{ti}(h))}.
$$
Here $*$ means pending. This is true even though the outcomes of the learned solvers can depend on who was initially assigned to the teacher.

**Proof.** The successful marks are determined by $h$. For the other marks, necessity follows because every success is disclosed. For sufficiency, run an assignment satisfying the displayed restrictions. Its first solver matches the one fixed by $h$, and its first successes, including trajectories, are exactly the prescribed ones. Inductively the same is true at each later stage because both the solver and its possible successes on unreleased requests match the record. Thus the assignment produces $h$. The compatible assignments form a Cartesian product. Restricting the product law to that set gives the result. One can also assign marks sequentially with independent hazards that depend on the past releases and request. Evaluate the resulting mark probabilities along $h$. The same induction and factorization apply.

Equal probabilities give exactly the error walk from 431 for a comparison of any two distinct stages, including a pair chosen per request on the basis of the whole record. In the three-mark case the tight simultaneous bound and construction in 433 still apply, since fixed solvers are allowed. A comparison among many rankings chosen after opening the marks must account for the search. If one cares only about a specified pair, releasing other stages' failures and removing those tasks from the comparison preserves the equal probabilities on that pair and pending. For an earlier stage's failures to train a later trial solver while preserving the claim for the last two stages, fix those earlier assignments and outcomes before applying the result to the remaining tasks. No failed assignment from a compared pair can leak into the fit.

### Which requests need a trial?

With two stages, suppose their proposed outputs can be compared without another submission. Reuse the teacher's choice for any student output with the same answer. If two orderings of the same multiset could score differently, make both solvers choose the teacher program on this case. A locally invalid student can fall back to the teacher. Neither change can alter a teacher success. They can be decided after the teacher release. Identical outputs need no vote and dropping them makes prediction more precise. For a teacher that produced no valid answer, let the simulator skip that grade and call the student. This implements a separate deterministic improvement on a known-zero outcome. Successes from that set can be used as well.

Restrict the experiment to distinct eligible outputs after the teacher release. Condition on this release, then on the second release. The proof above still applies to all unresolved disagreements. Under a single correct class, the net contribution of these disagreements compared to the teacher serving everything has the estimator in 443. Successful teacher requests contribute zero even when the student would have behaved differently on them. Student successes on eligible differences contribute one. On shared cases the agent can serve the shared solution without further experimentation and release those successes separately, provided no information about the remaining marks leaks. Aggregate the lower bound with any realized deterministic improvement. The baseline here is the teacher that began the trial, frozen over this queue. Comparing with another learning trajectory has a different estimand.

### Caveats

A deployment that exposes the teacher's entire processed batch, throughput, timing, failed traces, or even just its count can break the product law. Success logs must not reveal positions between hidden failures. Cached outputs for all inputs are useful to learn from local diagnostics. Actually calling two solvers on inputs is a compute cost even when only one solution can receive a verdict. Batched implementations must preserve each stage's potential behavior under the private reassignment. Generating for the entire visible list with fixed batching, after each release, is sufficient. A simulator supporting full private evaluation is needed only for the study of realized prediction error and counterfactuals.

The calculation uses selective conditioning, with [Freidling et al.](https://arxiv.org/abs/2405.07026) and [Chen and Andrews](https://arxiv.org/abs/2309.12162) among the precedents. The practical claim to investigate is whether using the success archive twice, first to make a new solver and then to decide how to deploy it, gives useful and well-calibrated decisions for real agents.

### Finite checks

[Enumeration](../src/exact447.py) in [job 7811653](../logs/ed-exact447-7811653.log) generated every path with up to five requests and two to four evolving solvers in 180 small trials. Solvers and time-varying hazards were functions of the earlier successes. All 67,584 assignments matched the conditional law reconstructed solely from the 7,556 public records. Each public record gave zero conditional mean prediction error at every cutoff for its own ordering and requested pairs. With uniform marks all 56,697 checks of a single sign flip preserved probability. The code uses rational arithmetic.
