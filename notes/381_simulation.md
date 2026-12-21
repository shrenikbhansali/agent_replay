# Can a single approval reproduce how a whole agent would learn?

December 17 at 10:50 UTC. New direction motivated by [the same approvals influencing all three parts](368_results.md), [20 recoveries canceled by 20 damaged answers](372_results.md) and [one-bit estimation](375_onejudgment.md). The eventual target is a continual learner whose evolving weights, memory and controller have a particular **joint distribution over time**. A signed, unbiased estimate of a reward cannot in general be used as a probability for writing a memory, accepting a program change or running an optimizer step. We ask what can actually be done.

### A concrete problem

Suppose each new request receives three proposed programs from the current solver under three different procedures. A checker will grade *one* submitted answer. If all three answers coincide and are right, the request will definitely enter an archive of approved answers. If three answers differ, with one right, choosing a random procedure admits it only one-third of the time. The agent can become more likely to train on skills it has already learned to perform in multiple ways. A controller biased toward consensus can magnify this effect. An agent using a better selector can also find successes that uniform logging would miss. Correcting bias is only useful if its costs are worth paying.

Imagine that an oracle could see every reward. It wants the *same admission probability for every covered task*, regardless of which or how many procedures solved it, and it wants some feedback on the decision the harness would normally make. Can an agent that receives only a binary verdict on its one real commitment have the same evolution? The result below applies to an arbitrary randomized response to feedback, even if the different responses change different combinations of the model, the memory and the procedure for the next task.

## 1. The one-judgment criterion for randomized learning rules

Condition on the past, new request and generated proposals. Each of m available classes is a distinct executable ordered answer. A world y can be zero, a singleton e_j or a whole-bag pattern 1_B as in [375](375_onejudgment.md). Other variants of the model work if they include zero and all singletons. For now consider a finite set of possible learning records h with oracle probabilities K_y(h) given y. A record can contain a verified training example, a memory addition, training signals for a controller, a complete label vector, an instruction to take no step, or an instruction for a randomized update. It must specify all persistent feedback used by the agent. The controller sees any public information independent of this verdict.

Write D_j=K_{e_j}−K_0, and let d_j(h)=max(−D_j(h),0). Let p be the probabilities of the answer classes the actual agent submits before seeing a grade. A one-judgment procedure can reproduce every K_y **exactly** if and only if all three requirements hold.

1. For every additional possible world, K_y = K_0 + Σ_j y_j D_j.
2. For every record h, Σ_j d_j(h) ≤ K_0(h).
3. For every available class j, TV(K_{e_j},K_0) = Σ_h d_j(h) ≤ p_j.

For freely chosen p, the second requirement implies the existence of a p satisfying the third. In fact the vector of minimal required probabilities is explicit. All remaining probability can be used for any service preference. If the deployed selector recommends s, its exact recommendation can be used with probability as high as 1 − Σ_{j≠s} TV(K_{e_j},K_0). If there is no valid class only the zero world is possible and no call is needed.

**Proof.** Write R_j and A_j for the nonnegative *joint* masses of choosing j and returning each record h on rejection and approval respectively. Each has total mass p_j. The output law is Σ_j R_j + Σ_j y_j(A_j−R_j). The zero and singleton constraints imply Σ R_j=K_0 and A_j−R_j=D_j. Therefore R_j≥d_j and the three requirements follow. Conversely let H=K_0−Σ_j d_j. It is nonnegative with total mass L=1−Σ_j TV(K_{e_j},K_0). Put R_j=d_j+(p_j−TV_j)H/L when L>0, and R_j=d_j otherwise. Set A_j=R_j+D_j. Both are nonnegative with total mass p_j, so their normalizations for p_j>0 are legitimate probability distributions conditional on the verdict. Summing them yields the required law, including on every nonsingleton world by requirement 1. This also works with an additional never-graded action of zero effect, assigning it some leftover mass. A randomized downstream update of these records preserves equality in law.

The proof extends to probability measures on a common measurable space by taking densities relative to their finite sum, with all inequalities interpreted almost everywhere. The raw logging information must not be used by later decisions unless included in the simulated state. In particular the actual submitted answers and realized service scores can have a **different** law from any notional oracle action.

### Why this is stronger than unbiased estimation

For two exclusive classes, the probability of any success is linear. An estimate of it can be unbiased with one randomized grade. Recording the complete identity of the successful class whenever there is one is impossible, since each singleton would consume unit query probability. The record constraints matter even for requested changes small in total variation. Take two exclusive classes with K_0=(0.1,0.9), and K_1=K_2=(0,1). Both TV distances are 0.1, so 50/50 exploration suffices for condition 3, yet the demands at the first record add to 0.2>0.1. Even arbitrarily small such demands can fail. The obstruction concerns nonnegative probabilities of actual decisions.

### Continual learning

At each step let the oracle specify K as a function of the public state and current proposals. Suppose the next agent state is obtained by the same algorithm from the public state and the simulated record, with the same distribution of any fresh private randomness. By conditioning then integrating, equality of current state distributions implies equality of the joint next state and previous states. Induction gives exactly the same law for the entire virtual training history. This includes *nonlinear* downstream learning, hard threshold decisions and replay from a learned memory, even when tomorrow's panel changes as a result. The one-step criterion is necessary for a universal exact simulator at each conditional history. Particular learning rules may erase differences between records and be easier to simulate. If the next problem or system state depends on the actual externally submitted answer, the proof needs that part of the transition reproduced too. It is applicable as stated to fixed task streams and exogenous inputs. An unaccounted change in future inputs breaks it.


## 2. A sharp joint frontier for acquiring experience and teaching the harness

Assume no two available classes can both pass. This holds for exact answer checking after quotienting by equality. It can also be enforced by choosing just one ordering per bag of rows *before* judgment. We must measure any coverage lost by doing so. Multiple procedures returning the same ordered answer count once. Suppose m≥2. Choose a public incumbent answer s. A hypothetical full-feedback oracle emits two records.

- For learning the model and writing experience, the archive receives the successful class with probability α on **every covered request**, and no write otherwise. The successful class identifies every winning procedure, so it can support arbitrary subsequent education based on an entire positive reward vector. No label is invented on uncovered requests.
- For adapting the harness, emit the would-be grade of s with probability β in every possible world, or an erasure symbol otherwise. This is an honest assessment of the incumbent on the same request, including negative grades.

If only these two marginal laws are prescribed, a joint simulator exists **exactly when**

    p_s ≥ max(α,β)   and   p_j ≥ α for every j≠s.

Thus a designed logger can implement the pair if and only if

    (m−1) α + max(α,β) ≤ 1.

The largest archive rate is 1/m. At any such rate we may submit s with probability 1−(m−1)α and use its judgment to train the harness every time s is submitted. Any recommendation with higher immediate probability breaks the promise on at least one class. To see necessity, taking the archive record alone implies TV ≥ α between zero and every singleton. Taking the harness record implies TV ≥ β for the singleton on s. For sufficiency, submit according to p, retain each approval for the archive with probability α/p_j, and release the incumbent grade only when j=s with probability β/p_s. If j=s on an approval, a common uniform draw can be used for both decisions. A zero-rate record requires no draw. The construction induces a particular feasible *coupling* of the two records.

**Independent oracle records are impossible for any αβ>0.** This assertion is about independence of the two release decisions conditional on y on a covered task. At zero, the record (empty archive, incumbent rejected) has mass β. On e_s that record must have probability zero. So the negative part for s already consumes its full mass. On any other singleton, an independent pair of records would reduce this same probability to (1−α)β. The required additional demand αβ violates condition 2. In fact, for any feasible joint law, a retained nonincumbent success can never coincide with release of an incumbent grade. The marginal requirements force this even if they are tiny. Pure unbiased estimates of each marginal fail to reveal this obstruction.

In a world with the incumbent correct, let γ be the probability of emitting both records. Feasibility also implies

    max(0, mα+β−1, α+β−p_s) ≤ γ ≤ min(α,β).

The extra lower bound follows from allocating demand for (empty, erased) and total negative demand on s. For any γ in the interval, a coupling on the s query with intersection γ/p_s gives exactly that law. A zero value of p_s requires α=β=0. Thus the optimal coupling for saving queries maximizes the overlap of the two records on incumbent successes and eliminates their overlap on all other successes. For m=1 the only class can always be tested, and independent release is possible. The optimum compresses to one decision for the archive when β=0. Every choice of learning rule must specify which of these records its state may see.

## 3. The price of ambiguous answers

With a whole-bag world 1_B, |B|≥2, a uniform positive rate α for every covered task is impossible at any α>0. The probability of a write would be α in every singleton and zero on failure, forcing |B|α on 1_B. We can quantify the necessary approximation. Consider an oracle which releases *one* uniformly random successful class with probability τ on every covered question. It never writes an incorrect class. Compare to one-answer mechanisms also forbidden to write an incorrect class in any world. Let d be the largest bag size, including singleton bags. The smallest possible maximum TV from this oracle over all worlds at a fixed p is

    δ* = max(0, τ−min_j p_j, τ(d−1)/(d+1)).

For a free logger replace min p_j by 1/m. Every legal simulator returns nothing on any rejection, since an always-reject world is possible. On success j it must write only j or nothing by the singleton hypothesis. Let r_j≤p_j be the probability of a j write under e_j. If the errors are at most δ, then every r_j≥τ−δ and any d-element bag requires Σ_{j∈B} r_j≤τ+δ. These are the two lower bounds. The common rate r=τ−δ* suffices by retaining each success with probability r/p_j. On a bag of size b it writes a uniform member with probability br. Its TV error is |br−τ|≤δ*. No bound here on the performance of a future model if it is sensitive to small changes in one record. For approximate kernels of one-step error δ_t uniform over shared histories, maximal coupling until the first difference bounds the TV of the joint law by 1−∏_t(1−δ_t). Long streams can therefore require exactness.

## 4. Relation to earlier results

This is a special form of comparison of statistical experiments by postprocessing an observation, or [Blackwell's order](https://arxiv.org/abs/1701.07602). For a fixed channel, feasibility is a standard linear program. Conditions 1–3 solve the program for one binary answer under this structure, including the constraints tying different feedback records together. [Query complexity in expectation](https://arxiv.org/abs/1411.7280) highlights the importance of nonnegativity. Classic [replay](https://arxiv.org/abs/1003.5956) and [nonstationary evaluation](https://arxiv.org/abs/1210.4862) can simulate learning policies from randomized logging data. The elementary α/p_j rule is rejection sampling. [Marginal contribution gradients](https://arxiv.org/abs/2604.22785), especially their Eq. 20 and Corollary 3, already handle inverse propensity credit for changes in routing with one selected reward. [Parity Replay](https://arxiv.org/abs/2612.00739) reconstructs fresh draws from groups filtered using multiple known outcomes. [Importance weighting for self-improvement](https://arxiv.org/abs/2408.09849) and [tail narrowing](https://arxiv.org/abs/2411.00750) also directly address biased self-training. The questions here concern which *joint* model, memory and harness learning records can actually be produced for each request, the sharp cost in service, and the consequences of the resulting coupling in a continually adapting system. No claim of a new general comparison theory or general rejection sampler.


### Computational checks

[Learning law](../src/judgment.py) and [independent constraints](../src/test_judgment.py). Compute job 7807905 stopped in a numerical quadrature check. A pair of theoretically equal endpoints differed by one floating point unit, placing the midpoint outside the half-open sampling interval. The rerun skips cells of width below 2 × 10⁻¹⁴. [Job 7807915](../logs/ed-kern381b-7807915.log) reported agreement in 2,400 linear programs with up to six answer classes. There were 314 feasible and 286 infeasible general systems, 252 feasible and 348 infeasible joint marginal problems for freely coupled records, 139 feasible and 461 infeasible tests requiring independence, and 600 optimal one-sided approximations with maximum numerical discrepancy 3.34 × 10⁻¹⁶. For each of 417 feasible unconstrained service choices we integrated the actual submission rule over the cells of its two random draws and checked the resulting law under every world. These are checks of the theorem and implementation, not of the empirical value of balancing the training stream.

