# The chance an answer would teach the agent is its exact exploration cost

December 17, 11:20 UTC. [Setup](383_skip.md) · [Capacity and service](386_rescue.md).

## An instancewise law, even if the simulator may choose the task order

Fix the panel at each task of a block. An oracle processes tasks in a random order independent of the grades. Conditional on the public order, the oracle offers each covered task's one winning answer with probability α≤1/k, independently across tasks. A deterministic state machine decides which records to keep, using the prefix of retained payloads and what each class would mean. A proposed inclusion in several stores requires only one such offer. We assume the following.

- The oracle either retains this task's record somewhere or makes no change to the storage state that can influence later storage decisions. The record stores a unique identifier or otherwise certifies that this request was solved. Records once retained remain in at least one output list through the end of the block.
- The agent can compute the decision on the prefix under the hypothesis that each proposed class passed. It cannot see unissued grades. Neither the reference nor the incumbent depends on other results in this block. Output classes are mutually exclusive and there is a possible world with no winner at each request. These hypotheses are independent in the information model. Additional side information that reveals truths can change the lower bound.
- Optional released incumbent grades for fitting a later harness can follow [383](383_skip.md), with no effect on the storage decisions here. For the lower bound, only the joint law of the final records is required. There is no requirement that an implementation query in priority order, match intermediate states, or even decide immediately what to store.

For a fixed full block y, task t, and class j, let q_tj(y) be the probability the oracle retains t in at least one store in the counterfactual block with the **same other winners and j winning t**. This probability is averaged over the oracle's ordering and other randomness. It is independent of the actual winner at t. We do not assume the learner can evaluate this number from its observations.

**Theorem.** Every exact implementation on all possible blocks must submit class j on request t with probability at least q_tj(y). There exists one implementation that simultaneously attains equality for **every nonincumbent class, on every request and every possible block**. The extra probability goes to the incumbent. Consequently, this implementation maximizes expected agreement with the incumbent for every block. It minimizes the expected number of correct incumbent submissions replaced by wrong answers for every block. It need not maximize net service accuracy when the incumbent is wrong.

**Lower bound.** Compare a block with j winning t to a block with no winner at t, keeping the other requests fixed. Retention of t has probability q_tj in one and zero in the other. Any adaptive algorithm choosing order and making at most one submission per request has the same distribution of the choice at t in both blocks, and in the real block y. This is because it cannot have received any reply on t before choosing. Couple its random tape across the two counterfactuals. All replies coincide unless it submits class j at t. Even if the processing of other tasks after that point is adaptive, the final TV cannot exceed the probability of that query. Retention provides the lower bound. This is a simple channel comparison applied one task and answer at a time.

**Simultaneous attainment.** Follow the oracle ordering. On a virtual nonincumbent action j, submit j only if an offer with this answer would be accepted by at least one store. Otherwise submit the incumbent and discard the judgment. Incumbent offers are thinned as in 383. At every prefix this simulates the correct storage law. Conditional on the prefix, the probability of submitting each alternative is α times its acceptance indicator under the counterfactual, exactly the probability a new record would be retained if it were the winner. The distribution of previous state and the current request's location in the oracle order are unaffected by replacing just t's winner. Averaging the conditional probability gives q_tj. Irrevocability makes the instantaneous inclusion and final membership events equal. The construction is implementable online in priority order and has no access to the other hidden winners in the formula.

This statement also permits arbitrary public priorities and multiple acceptance predicates, with common admission coins. An output-only neural network that hides which records taught it is a different target. The lower bound need not apply to an arbitrary network state. For storage with replacement one may sometimes sort by priority so that any admission is final. Without such an ordering, a positive probability of an eventual write that never survives could require more exploration than this inclusion bound.

## A closed form for the practice set and a second, selective memory

Take capacity B for the practice list and M for the first M eligible offers in the separate memory. Each task has at most one winner. Let C be the count of covered tasks and E the count with an eligible winner. Denote current coverage and eligibility indicators by v_t and e_t, setting e_t=0 on uncovered tasks. Let e_tj indicate whether j would be eligible if it won. Define

    C′ = C − v_t + 1,          E′ = E − e_t + 1,
    μ(C′) = E[min(B, Binomial(C′,α))],
    Δ(C′,E′) = expected number of eligible items in the separate memory outside the practice list.

The first term below follows by exchangeability among covered tasks. The second uses exchangeability among eligible covered tasks when the counterfactual winner is eligible. These are disjoint memberships, so

    q_tj = μ(C′)/C′ + e_tj Δ(C′,E′)/E′ .

Use the second term only if e_tj=1, in which case E′≤C′. For nested memory the second term is zero regardless of eligibility. The combinatorial formula of [386](386_rescue.md) computes Δ as well as the probability of a difference. For uniform priority, only a few distinct pairs (C′,E′) need to be evaluated. The simulator does not need the oracle counts. These formulas are for analyzing it.

With class rewards y_tj and incumbent s_t, the expected number of costly replacements is Σ_t y_ts Σ_{j≠s} q_tj. Expected recoveries are Σ_t Σ_{j≠s} y_tj q_tj. Expected net service subtracts the first and adds the second to the incumbent's correct count. A correct submission and a loss can be generated on different occasions in this calculation, so never present the cost bound as a net gain. General comparisons of experiments and active information acquisition are precedents. The application here is that a *single* randomized learner matches all the alternative-wise lower bounds, despite the lower bounds allowing fully adaptive reordering.

## Verification

[Enumeration](../src/pricecheck.py), job [7808344](../logs/cl_check387_eval_ids.txt), enumerated all offered subsets and orders for 225 fixed small blocks with randomly generated candidate menus, eligibility predicates and winners. In [the analytic implementation](../src/frontier.py), all 2,678 alternative inclusion probabilities agreed with direct summation after changing that task's winner. The maximum absolute error was 2.00 × 10⁻¹⁵. All 225 distances between joint list laws agreed with the formula.
