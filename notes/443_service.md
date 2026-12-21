# Can a self-improving agent pay for the experiment that taught it?

December 17, 15:40 UTC. [Remaining work](431_pending.md) · [Choosing how far to deploy](433_rank.md) · [SQL trial](432_pending_sql_pre.md). This target matters when the trial itself can send a request to the weaker solver. The pending policy can improve yet solve fewer tasks in total than an agent that never experiments. Can we estimate the difference before spending the remaining attempts? A working result follows. Further prior-art checks needed.

### Target

On a finite set of requests let the agents be the incumbent (0) and the challenger (1), with a single submitted solution allowed. Independently and uniformly mark each eligible job for immediate use of 0, immediate use of 1, or deferral. Leave other tasks with the incumbent. The agent learns from all successes and freezes a ranking on the unresolved cases. As in 431, the public inputs and all released success trajectories can be used. The learner may update its weights, store, and controller. For every unresolved case we require the distinction between failure and deferral to remain hidden until the ranking is registered.

Use the challenger on the first $k$ ranked pending requests, where the prefix length $k$ counts **all ranked requests**, including attempted failures. Use the incumbent on other pending jobs. The target $V_k$ is the difference in total successes, including the exploratory assignments, relative to always using the incumbent. This counterfactual holds fixed the eligible requests, solvers and their potential outcomes. For a repeated trial, the baseline is the same agent at the start of the round, given the past. A continually developing agent in another counterfactual history might have different weights and a different archive.

### Single correct answer

Suppose at most one solution is acceptable per eligible pair. This can be enforced by choosing SQL results with distinct multisets. Let $W_1$ be the number of successful uses of the challenger, $F_0$ the number of failures by the incumbent and $K$ the total number pending. Let $S_k$ be the signed count of failed attempts from 433 on the ranked prefix. Then
\[
 A_k = W_1 + F_0 - K + S_k
\]
predicts $V_k$ without conditional bias at every fixed pre-vote cutoff. The term $W_1+F_0-K$ predicts the cost or benefit of the trial alone. Note that $F_0-K$ need not be nonpositive in every realization.

To see why, the challenger earns a known additional success whenever it succeeds. Trying it costs one if it fails and the incumbent would have succeeded. Conditional on no success a task of this last type either incurs the cost or remains pending, with equal probability. On the other types the incumbent fails or the task stays pending with equal probability, so their expected contribution to $F_0-K$ cancels.

More precisely, conditional on the release, define $a$ to be the error in the contribution to the trial term and $b$ the error of the pending vote for a switch. The possible pairs on an unresolved request are as follows. Entries in a row have equal probabilities.

| Incumbent | Challenger | $(a,b)$ |
|---|---|---|
| loses | wins | $(1,1),(-1,-1)$ |
| wins | loses | $(1,-1),(-1,1)$ |
| loses | loses | $(1,1),(0,-1),(-1,0)$ |

In particular both coordinates are mean zero and bounded by one. The prediction error at $k$ is the sum of all the $a$ coordinates plus the first $k$ of the $b$ coordinates, with $b$ set to zero on rows that the learner excludes from switching. Omitting a row from the ranking does not erase its possible exploration cost.

### A simultaneous bound for the whole deployment

Let $D$ denote all unresolved randomized tasks, $d\le D$ the number ranked, $r_k$ any fixed penalties for $0\le k\le d$, and $R_i$ a walk of independent fair signs. Order the excluded rows last. For every convex nondecreasing $\phi$,
\[
 \mathbb E\!\left[\phi\!\left(\max_{0\le k\le d}\{A_k-V_k-r_k\}\right)\mid H\right]
 \le
 \mathbb E\!\left[\phi\!\left(R_D+\max_{0\le k\le d}\{R_k-r_k\}\right)\mid H\right].
\]
The inequality on expectations is sharp, with equality if the challenger alone can solve every unresolved task. The right-hand walk is the **same** in both terms. The upper bound also applies to portfolios of several independent queues or disjoint skills when each has its own allowed prefix. Take the independent walks in each queue, add the resulting maxima inside $\phi$ and use the following proof.

Fix all other rows. The maximum in the left expression, as a function of $(a_i,b_i)$, has the form $a_i+\max(C,B+b_i)$. If the row cannot be switched, take $B=-\infty$. Composition with $\phi$ is convex in each coordinate, since $\phi$ is convex and nondecreasing. Randomly round each coordinate separately to its two endpoints with the same conditional expectation. The expectation cannot decrease. Each resulting sign is marginally fair. Of all their joint laws, assigning the same sign to both gives the largest expectation. Indeed, the increment in $\phi$ on increasing $a_i$ from $-1$ to $1$ is nondecreasing in $\max(C,B+b_i)$ by convexity. This proves the two-by-two rearrangement inequality. Apply this replacement independently on all rows. It also works for any fixed finite family of subsets with additive penalties and changes in the same direction. This proof gives increasing convex order. It does not imply ordinary stochastic domination.

Let $U$ denote the walk expression. For integer errors and penalties let
\[
 B_\alpha=\left\lfloor\min_x\left\{x+\mathbb E[(U-x)_+]/\alpha\right\}\right\rfloor .
\]
For a noninteger penalty one can instead keep the real quantity and round the final lower bound appropriately. The minimizer is a $(1-\alpha)$-quantile of $U$. By applying the theorem with the positive part and Markov's inequality at $B_\alpha+1$, with conditional probability at least $1-\alpha$,
\[
 V_k\ \ge\ A_k-r_k-B_\alpha\qquad\text{for every }0\le k\le d .
\]
The bound concerns actual net service. It is possible that even the best available prefix has a negative lower bound, because the exploratory loss is already sunk. The conditional average upper tail used for calibration can be conservative for an event probability even when the bound on expectations is sharp.

### Exact calibration without a two-dimensional recursion

Take zero penalty and allow all $D$ jobs to be ranked, a conservative alternative if only some are ranked. Then $U=R_D+M_D$ for $M_D=\max_{0\le k\le D}R_k$. Let $p_D(z)=\Pr(R_D=z)$ and let $Z=2M_D-R_D$. By subtracting two reflection identities, for $0\le m\le z$ with $z$ of the same parity as $D$,
\[
 \Pr(Z=z,M_D=m)=p_D(z)-p_D(z+2).
\]
For each $z$, conditional on that value of $Z$, $U$ is uniform over the progression $-z,-z+3,\ldots,2z$. For any integer $x$ the tail probability and the expected excess above $x$ follow from counting the terms of each progression greater than $x$ and summing them arithmetically. This takes $O(D)$ arithmetic operations per evaluation and $O(D\log D)$ with a binary search for the quantile. Use integer counts out of $2^D$. This is the standard simple-walk reflection identity, related to the classical $2M-X$ transformation.

### Several winners or new solver behavior

When both solvers can win, never give credit for an experimental success unless the incumbent is known to lose on that case. Using zero in place of $W_1$ is sufficient. On the extra both-win unresolved type only deferral is possible and the error vector is $(-1,0)$. The conditional means are now nonpositive. In the proof the endpoint rounding gives signs of mean at most zero. Monotonicity allows increasing each to marginal fairness before the rearrangement. This gives the same simultaneous lower bound with no universal unbiasedness claim for the full gain.

A further possibility is to spend a portion of a simultaneous lower bound on a previously unsupported procedure. For any realized pending deployment, replacing its response on $m$ tasks by arbitrary new behavior loses at most $m$ correct answers. This is deterministic even if the behavior was designed after the pilot. On requests where the replaced behavior is publicly known invalid, the loss bound is zero. Thus after a positive bound the agent can permit some uses of a genuinely new solver, or introduce it in a subsequent trial. This accounting alone does not attest to any benefit of those new actions.

The same construction covers incurred exploration costs relative to the incumbent across a sequence of updates by controlling conditional error at each round and adding the resulting lower bounds. That baseline is the sequence of incumbent solvers on the real history. Performance of a different continuously evolving history requires a separate experiment.

### Verification

[Implementation](../src/service443.py) · [Independent enumeration](../src/test443.py) · [Output 7811437](../logs/ed-walk443-7811437.log). There were 377 comparisons of the progression count and excess with explicit paths through 12 steps and 273 fixed-policy checks at three risk levels. The conditional checks covered 8,184 combinations of worlds, horizons, numbers ranked and penalties, 224,688 compatible private assignments and 177,480 positive-part inequalities through five requests. All 30 equality checks attained the bound in the challenger-only world. A further 5,184 checks kept disclosed winners and all possible log assignments up to three tasks. The shared-winner and single-winner cases passed.

With 2,800 unresolved eligible jobs the simultaneous 5% correction from the positive-part bound is 230 solved requests. For committing to no, 700, or all 2,800 switches before reading the log, the corresponding corrections are 109, 144 and 218. This prediction problem can be materially harder than testing a change on the pending requests alone. The [SQL test](444_net_pre.md) will show whether the cost is tolerable. These are illustrative thresholds computed before any results from 432.

