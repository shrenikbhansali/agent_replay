# A single memory slot can cost more service than an entire training set

December 17 at 11:16 UTC. [Setup](381_simulation.md) · [Online routing with write limits](383_skip.md) · [Experiments](384_loop_pre.md). The principle below applies when memory is supposed to retrieve successes that the direct policy could not produce. Insisting that this collection be made from *all* cases has a cost even if the memory itself is tiny. Choosing what the model and the memory are allowed to share changes that cost.

## One frozen generation

There are T different requests, all with at most k candidate answer classes. Collapse publicly equivalent outputs, and suppose at most one class can be right. For the lower bounds, every request has k≥2 classes. The zero world and any single winner are possible independently on every request, as in [375](375_onejudgment.md). The correct class need not be known to any learner or analyst. The **incumbent** s_t is a public, grade-independent action for the current panel, such as the output of a learned selector. All proposals and incumbents are fixed throughout this block. At most one action per request is submitted for a binary grade. The cost studied here is additional **lost correct answers**

    L = Σ_t 1{the incumbent is right, the action served is wrong}.

Always account for actual recovered answers and net success separately. An alternative can improve service too. On an all-incumbent-correct block, L equals the ordinary regret relative to the incumbent. These are guarantees about a specific service criterion under one exact binary judgment, separate from GPU time and storage.

An oracle sees all successes. On each covered request it offers the correct class with probability α, independently across requests, where 0<α≤1/k. Each example has a unique request ID. The oracle processes the offers in an independent uniform random order. Freeze after the block. For capacity B≥1 it sets aside the first B offers, or all if fewer, to update the model. Call this ordered list P. Subsequently any optimizer can train on P. The memory capacity is M≥1.

- A **nested** memory can be *any* function of P, the public panels and fresh randomness. A useful example is the first M items in P for which the direct procedure fails.
- A **separate** memory retains the first M offered successes where the direct procedure fails, including items offered after P is full. If it is the incumbent that defines failure, take the direct procedure to be s_t. This is also an admissible special case for a worst-case lower bound when only the direct prompt defines failure.

We compare implementations of the *law of the final records*, including the example IDs. It does not suffice to match an expected loss, score or individual parameter marginal. Even an algorithm allowed to adaptively reorder the requests and postprocess its entire transcript must obey the lower bounds. Oracle-private priorities and offer coins need not be reproduced. In an application that releases additional harness records, [383](383_skip.md)'s compatible release law can be added to the upper bounds when virtual judgements are retained as specified there. Requiring those extra records cannot weaken the lower bounds.

## 1. Exact service costs

**Theorem.** Minimize the largest expected L over all blocks of outcomes, subject to exact simulation of the specified final record law on every block. Put X ∼ Binomial(T,α). The sharp optima for the two designs are

    Nested      (k−1) E min(B,X)
    Separate    (k−1) α T .

The second result applies to the direct-failure memory when s_t is the direct procedure on the hard instance, or when the memory uses incumbent failure. These are minimax statements over problems allowing that instance. In particular B and M can be held fixed as the block grows. For nested memory the first bound is at most (k−1)B. For separate memory the second is linear in the length of the block even for M=1. In both cases the lower bound is attained on a block where the incumbent already solves everything. The requirement of also learning appropriately in nearby blocks causes real losses even on this easiest block.

### Proof of the lower bounds

Fix all winners to be the incumbents. Pick any task t and any competitor j≠s_t. Consider a second block changing just task t to have j as its winner, and a third changing just t to have no winner. Up to the first and only choice of what to submit at t, the entire available transcript has the same law on the three blocks. This remains true if the algorithm picks the order of tasks based on earlier replies. Couple the algorithm's random tape. The two changed blocks give identical replies at all actions except j on t, so their output laws have total variation distance at most the probability of submitting j on t. This pre-verdict probability is also the probability of making that mistake on the all-incumbent-correct block.

In the second block every task has a solution. Thus t enters P with probability E min(B,X)/T by exchangeability, and in the third block it can never enter P. Its presence alone provides the needed lower bound on total variation. For the separate memory, t is the sole case on which the direct policy fails and any other procedure succeeds. It enters memory with probability α, whereas no entry from t is possible in the third block. Sum the corresponding query probability lower bounds over all T(k−1) competitors. The required experiments are arbitrary policies with at most one submission per request, rather than fixed action probabilities on a prespecified task order.

### Proof of the upper bounds

Process a uniform random order. Simulate full offers using the one-answer construction in [383](383_skip.md). For nested memory stop probing alternatives when P fills, serve the incumbent on all later tasks and derive memory only from P. For separate memory, continuing the virtual strategy on all T tasks suffices. Grades corresponding to redirected unused offers can be withheld exactly as before.

For the nested upper bound, let C be the number of covered tasks, and let A be the event that the store is still open when a specific covered task is processed. On a task where the incumbent wins, the conditional chance of a loss is at most (k−1)α on A, while the conditional chance of an insertion is exactly α on A. On other tasks there is no positive loss. Summing these conditional inequalities gives E L ≤ (k−1) E|P|. The offer process on covered tasks is i.i.d. Bernoulli(α) because each possible winner receives precisely that offer probability. Thus E|P| = E min(B,Binomial(C,α)) ≤ E min(B,X). For separate memory the per-task chance of a loss is at most (k−1)α. Both bounds are attained on the all-incumbent-correct instance with k classes. This proves the result.

### Consequences

A constant-rate target for incumbent failures cannot be met uniformly with a constant service budget, even by delaying the memory decision until the end. The lower bound applies to approximate simulation as well. If every block's final law is within δ in TV of the target, the separate memory needs expected loss at least T(k−1) max(0,α−2δ) in the worst case by the triangle inequality. If the teacher can never write an incorrect example, replace 2δ by δ by using the inclusion event itself. The corresponding nested lower bound replaces α by E min(B,X)/T inside the maximum. If the target is only the final model state and it can discard the identity of a training example, these record-level lower bounds need not transfer to the model.

The nested cost also has a simple tail control. Count only steps when P is open and s_t is correct. Given the admitted past, a new insertion at such a step has probability α. A loss has probability at most (k−1)α and the two events cannot coincide. Conditional on the next counted event being either insertion or loss, the probability of insertion is at least 1/k. By coupling these successive events to independent Bernoulli(1/k) trials, padding events after termination if needed, L is stochastically bounded by the number of failures before B successes. Other insertions can only shorten the count. For ℓ≥1 this gives

    Pr(L ≥ ℓ) ≤ Pr(Binomial(B+ℓ−1,1/k) ≤ B−1).

This last result applies to the explicit implementation. The expected per-insertion upper bound only requires the conditional insertion and loss probabilities and a cap. It remains useful when the next block uses a newly trained solver. One must add the block caps, and this alone says nothing about which of the two agents will solve more future tasks.


## 2. How often does nesting change what the agent learns?

Suppose the nested variant keeps exactly the first M direct failures within P and the separate variant the first M direct failures from the full offer stream. Use the same offers, order, public menus and other randomization. On a fixed block with C covered tasks, E of them are eligible for memory. The number A of eligible offers and D of remaining offers are independent Binomial(E,α) and Binomial(C−E,α). Conditional on those counts, let Z be the number of eligible offers among the first min(B,A+D). It is hypergeometric with population A+D, A eligible, min(B,A+D) draws. The empty population has Z=0.

**Exact separation.** The TV distance between the laws of the two final record pairs (P,memory) equals

    Pr[ Z < min(M,A) ].

Under the described coupling the lists agree exactly unless the event occurs. When it does, the separate memory contains an example outside P, which is impossible in the nested design. This same event witnesses the TV lower bound. Thus this coupling is optimal. The difference in expected memory size is E[min(M,A)−min(M,Z)]. A useful equivalent formula follows by conditioning on |P|=b. For b<B there can be no difference. For b=B the composition of P is a uniform sample of B among C covered tasks. If e of its members are eligible, the chance of at least one later eligible offer still depends on the number of offers conditioning on |P|=B. One cannot simply ignore that conditioning.

An equivalent fast calculation uses total offers N∼Binomial(C,α) and a random permutation of C. For N>B, the number Z in its first B is Hypergeometric(C,E,B). If Z<M the probability of no eligible offer in the next N−B items equals choose(C−E−B+Z,N−B)/choose(C−B,N−B) with the usual zero convention. Sum its complement over Z<M and N>B. For N≤B the event is impossible. This is the computation to use on the actual panels.

The oracle comparison extends to the full record including the harness if both policies share the same virtual action sequence and use the same harness feedback when an offer is irrelevant. It is a per-block result. For a sequence of blocks driven by these records, one can couple until the first difference. Disagreement at one step can affect future proposals, so do not extrapolate a fixed-panel TV difference into a bound on evolved agents without a conditional or uniform argument.

## Practical question

The worst case is not a prediction that a one-slot archive harms every real agent. With many useful direct failures and a suitable ratio M/B, the nested memory can be identical to the separate memory on almost every block. The empirical test should measure this cost conditional on public panels in the existing runs, then replay nested collectors as actual closed-loop agents. For rare specialized skills the two laws may instead be very different. Verify the formula on the complete decision tree for small problems, including adaptive order choices. Delineate the result from rejection sampling, reservoir sampling, comparing experiments and bandit feedback.

## Verification

[Sequence-form test](../src/rescuecheck.py), job [7808312](../logs/cl_tree386_eval_ids.txt). Sixty small problems solved as decision trees with adaptive task order over every possible outcome vector agreed with the closed form to 1.78 × 10⁻¹⁵. An independent enumeration over two binomial counts and the conditional hypergeometric distribution matched all three memory quantities in [the formula](../src/rescuebound.py) over 910 configurations to 1.60 × 10⁻¹⁴. These are finite checks of the algebra. The lower bound for general T follows from the argument above.
