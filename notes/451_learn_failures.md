# Use the failures to improve the rollout while measuring it

December 17 at 16:36 UTC. [The trial](447_during.md) · [Fixed ordering](433_rank.md) · [Conditional support](431_pending.md) · [Household evidence](437_results.md). The weak point of a rule trained only on what worked is that it has little direct evidence about who will fail. In the household trials the two best agents solved more than three quarters of the work. Their failures may be especially informative.

**Allow the learner to read a rejected request as soon as it commits the proposed change there.** It may then rewrite its procedure for all remaining choices. This uses every success from the beginning, permits a single pass through all the failures, and preserves the same sharp bound for a ranked rollout. It can even choose which record to open next.

### Algorithm

Have the evaluator run the stages, disclosing all successes and hiding all other dispositions. Begin with the posterior law of the remaining assignments in 447. At each step choose an unresolved request whose disposition has not been disclosed. Specify two agent versions that could have been assigned to it. The first is what would be done by default, the second is a proposed change. Optionally set this row aside without proposing a switch. Open the mark. A failed attempt by the first version gives +1, by the second gives −1. Pending and all other assignments give zero. Only proposed switches count in the order or the vote. Release all details of the chosen disposition, possibly including the full attempted trajectory, then continue. A batch of predictions frozen together may equivalently be opened one at a time.

All preceding choices, signs, deferrals and trajectories can affect all subsequent actions. The router may update its weights, add a memory, compile a new rule, rescore every candidate or change the order. The original trial solvers must remain reproducible. In particular, a revised router may choose between eligible versions but a new answer outside their support would require another trial. Before final submission, choose a prefix of proposed switches with the help of the entire history. On pending jobs within that prefix do what was **committed at the time**. Use the respective original choices on the other pending jobs.

### Exact bound

Assume independent equal marks for the versions and deferral. Condition on the complete successful release, including all earlier stages, and fix potential trajectories and learner random tapes. No later disclosure of one record may expose assignments on other unopened rows. Let $D$ be any bound set at the start on the number of possible switches. For the first $k$ proposed switches, $S_k$ is the sum of failed votes and $G_k$ the realized increase on the pending tasks among them. These pertain to the actual order and choice of versions along this run. For any positive nondecreasing integer boundary $b_k$ fixed from the release,
$$
 \Pr\{\exists k\colon S_k-G_k\ge b_k\mid H\}
 \le \Pr\{\exists k\le D\colon R_k\ge b_k\},
$$
with $R$ a simple symmetric walk. Consequently one may use the same 5% limit to change the ranking after each failure, or leave it fixed. The simultaneous bound $G_k\ge S_k-b_k+1$ accounts for choosing $k$ after opening the marks. Neither the selected ordering nor the count of pending jobs can be conditioned on in this statement.

**Proof.** At the instant each pair and task are committed, the remaining assignments still have their independent laws given the successes. Each proposed comparison therefore has a conditional error distributed as an independent fair sign with some predictable probability of activity and zero otherwise. Indeed, if just one version solves a task, a failed assignment to the other version and deferral supply opposite errors. If both fail, assignment to one or the other supplies them. If both succeed, neither is possible. Other marks supply zero. When the conditional error is nonzero, draw the next sign from an infinite stream of independent fair signs. Complete the mark and transcript from that conditional law. Otherwise sample the mark and transcript conditional on zero. This simulation preserves the history law even when the number of active steps depends on signs previously used. After $k$ proposed changes the error is $R_{N_k}$ for $N_k\le k$. Crossing the specified boundary requires crossing at $N_k$. The fixed-order example in 433 still attains the worst probability for the class of algorithms.

The estimator is also unbiased conditional on the initial release at a bounded stopping time under the observable filtration, by optional stopping with the fixed potential outcomes. Maximizing a score over the completed path can have positive bias at the selected prefix. Use the simultaneous statement for that decision. The assumption about predictable order matters. If the learner could read a record's status and then decide whether to count that very record, it could admit only failed incumbent assignments. Even when both agents always lose this would manufacture positive evidence.

### A different estimate for the cost of trying an existing alternative

Suppose the two agents are already fixed when the marks are drawn and have outcomes $y_0,y_1$ on a given request. Both can succeed. The realized pilot gain against always using 0 is $\mathbf 1_{\{J=1\}}(y_1-y_0)$. Estimate it by
$$
 A=\mathbf 1_{\{J=1\}}(y_1-1/2)-\mathbf 1_{\{J=0\}}(y_0-1/2).
$$
The error is $(\mathbf 1_{\{J=1\}}-\mathbf 1_{\{J=0\}})(y_0-1/2)$. Conditional on which tasks were tried, twice the error has exactly the law of a fair walk with one step per attempted task. This uses no pending grade. The pilot bound is marginal over the successful release. It also holds for a student trained during a trial if the baseline's outcomes are fixed from the start, all three marks retain their original probability, and eligibility is fixed in advance. The $y_1$ term cancels identically even if it depended on the teacher release. Eligibility chosen by a trained student using that same release requires further argument.

A union bound can combine this with any of the predictable pending bounds. For example, use 2.5% each to get a simultaneous 95% lower limit on the **entire service difference** after an adaptive rollout. This remains valid marginally over the history. For a single acceptable answer the conditional method in 443 can be preferable, and its assumptions differ. Coverage in any individual trial is distinct from controlling errors across many trials.

### Relevant prior

Predictability is a standard device. See [anytime off-policy inference](https://arxiv.org/abs/2210.10768) and [transductive online learning](https://arxiv.org/abs/1106.2429). Here the signed comparison evaluates the specific unattempted jobs after the agent has already seen all pilot successes. The adaptive extension is useful for the role it can play in learning a deployment policy from rejected trajectories. It is not a new optional stopping principle.

### Finite checks

[Enumeration](../src/exact451.py) in [7812196](../logs/ed-test451-7812196.log) used all pairs of potential binary outcomes and all compatible assignments with up to six unresolved tasks. Two rules adaptively changed the next task, swapped agent roles, and in one rule skipped comparisons. The 599,184 paths yielded 185,688 tail inequalities and 10,920 exact checks of zero mean error at a stopping time. A rule looking at its own positive vote before committing had strictly positive bias when neither solver could win. Separately, on all 55,986 assignments and incumbent vectors, with the student created from the incumbent successes, the pilot error matched every one of 5,460 walk distributions conditional on the identities attempted.
