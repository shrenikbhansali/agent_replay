# Which exploratory answers could actually change the next agent?

December 17 at 11:01 UTC. [One-judgment learning law](381_simulation.md) · [Planned experiment](384_loop_pre.md).

The next agent has a limited number of examples it can practice on, a limited memory for retrieval, and a harness that can use grades on its current choice. Before a submission, consider *each possible winning answer*. Would learning that it won change either collection? This is locally decidable even when we have no idea which answer the checker will accept.

### A joint oracle with finite write capacity

Take an exogenous block of tasks with the agent frozen inside the block. Rank the tasks by independent public random priorities. Process them in priority order. More generally, in stream order each store can retain the best records by a prespecified score. Every class j has a public hypothetical payload, giving the answer the oracle would store and whatever additional metadata it would infer if that class won. After collapsing identical answers, at most one remaining class may pass. [382](382_archive_pre.md) handles ambiguity by taking at most one ordering per bag. Assume an incumbent s whenever any class is executable.

For a full-information teacher, on a covered task with winner j, offer this payload to both collections with probability α. The weights get up to W verified records. Memory gets up to M verified records where the unassisted direct solver would have failed. The two use a shared admission event. On uncovered tasks neither gets an offer. Let I_j indicate that such an offer would change at least one stored collection from its current state. If two stores would accept the payload it still needs one approval. If one store is full but another would accept it, the offer still matters. No future learning decision may depend on discarded offers, including their counts.

For the harness, define β=1−(m−1)α, where m≤k is the number of remaining classes and α≤1/k. Release the incumbent grade with probability β regardless of the true outcome. The joint specification is essential. On incumbent wins, the admission event is contained in release of the incumbent grade. On any other win, the admission event and release of that grade are disjoint. When nothing can change in the collections, only the harness release counts. This is the maximal overlap coupling of [381](381_simulation.md). The independent version of an otherwise similar oracle can be impossible.

### A pathwise implementation

Draw a virtual action J that has probability α on each nonincumbent class and β on s. On a virtual incumbent call, submit s, pass its grade to the harness, and on success offer the record to both collections with probability α/β. On any other virtual call j, withhold the harness grade. If I_j=1 submit j and on success offer the record to the collections. If I_j=0 submit s and ignore its grade. This last case is the opportunity to improve service. Incumbent-only choices can still be useful for learning when the harness needs a response. No valid proposal means no grade and no update.

**Claim.** Under the stated information model the implementation induces exactly the oracle distribution on both collections and harness updates. Moreover a coupled implementation that always submits the virtual action, without checking I_j in advance, has the **same learning records after every task on every draw**, after projecting away unused grades and rejected offers. The proof is pathwise. On the only redirected actions, neither possible grade could have changed the stores, and the harness receives no record. Therefore both states are identical. On all other actions the same records result from the same grade. This gives identical future controller parameters, language model updates and memory contents with matched downstream random draws. The state transition of the unredirected rule has the oracle law by inspecting each possible winner. This is an exact statement for the exogenous input stream and the feedback records specified here.

**Sharp cost.** For any nonincumbent j with I_j=1, its singleton world changes the collections from the empty-outcome transition with probability α. Distinguishing these two worlds requires submitting j with probability at least α. Our rule submits each such j with exactly that probability. It maximizes the probability of following the incumbent *among implementations of the same conditional learning transitions*. For a fixed underlying binary reward vector, the expected increase in service over always submitting J is

    α Σ_{j≠s, I_j=0} (y_s−y_j).

The gain may be negative if the incumbent is worse than the discarded alternatives. No task-independent guarantee of higher accuracy follows. We will report both the fraction of redirections and the actual service differences.

### Selection within a block

For any fixed set of C covered tasks, the weight collection receives at most W of the successes of independent Bernoulli(α) offer draws, ordered by a uniform random permutation. Its size has the law min(W, Binomial(C,α)). Given this size, the collection is uniform without replacement among the C. The memory store has the same result with the number of *eligible* covered tasks and M. The stores are correlated. The claim assumes a fixed panel in the block, no current-store information affecting that block's proposals or incumbent choices, and the independent permutation. If a later proposal depends on an earlier update, the pathwise result is still available, but the reservoir interpretation conditional on a realized set of covered tasks need not hold.

[Reservoir sampling](https://dsf.berkeley.edu/cs286/papers/reservoirsampling-toms1985.pdf) has long used skips for efficient selection. The issue here is that a skipped *grade* allows a different answer to be submitted to the user. The opportunity to skip is tested across all the stores and the controller. The primitive also resembles [selective evaluation of partial feedback](https://arxiv.org/abs/1802.07427) and [active exploration under partial monitoring](https://www.jmlr.org/papers/v24/22-1248.html). The question is how much service we must give up to simulate a particular learning history exactly.

