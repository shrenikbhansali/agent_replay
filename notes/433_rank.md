# How much of an update should an agent deploy?

December 17 at 14:48 UTC. [Pending work](431_pending.md) · [SQL trial](432_pending_sql_pre.md) · [Related prior](430_admission.md).

An agent that has just learned from its successes can produce a ranking of requests. The ranking can depend on the difference between the old and updated language models, a memory of solved tasks, rules for invoking skills, or all three together. Rank the tasks by how strongly the agent wants the new procedure. **Can the agent choose how far down this list to switch after seeing the feedback, with a limit on its risk?**

Yes, for a randomly split queue. The same feedback can choose the level of adoption, even among thousands of competing rules. The worst probability of erroneously approving any of the changes is exactly a boundary-crossing probability of a simple fair random walk. The boundary can use the agent's ranking and scores. No assumption that the ranking is accurate or that tasks are similar is needed.

### Ranked rollout

Use the equal three-way design in 431. Conditional on the release, rank all unresolved cases and break ties independently of the private log. On each row specify a pair of different choices from two available agents, reference then alternative. They can swap roles from row to row. The policy indexed by $k$ changes the reference on the first $k$ cases. The choice $k=0$ means keeping the old policy. If some rows are never candidates for a change, omit them. Use $D$ for the number ranked, including pending rows. For each prefix let $S_k$ count the net failed votes in favor of switching and $G_k$ the actual extra successes on the pending cases in that prefix. A pending row has score zero and a submitted row contributes no pending gain.

**Theorem.** For a positive nondecreasing integer boundary $b_k$, write $R_k$ for the walk formed by independent fair signs. Under all fixed worlds, conditional on the release,
\[
 \Pr\{\exists k:\ S_k\ge b_k,\ G_k\le0\}
 \le \Pr\{\exists k:\ S_k-G_k\ge b_k\}
 \le \Pr\{\exists k\le D:\ R_k\ge b_k\}.
\]
The two upper bounds are sharp simultaneously over the unrestricted class of outcomes. If the last probability is at most $\alpha$, each prefix has the simultaneous lower prediction bound $S_k-b_k+1$ with confidence at least $1-\alpha$. Take the prefix with the largest positive bound or retain the reference. One may also inspect the entire result and choose any prefix with a positive bound. This error criterion includes a false positive on a tie.

**Proof of validity.** By the table in 431 the error increments are independent, symmetric and in $\{-1,0,1\}$. First draw the positions of all nonzero errors, then independently draw an infinite sequence of fair signs and put these signs in the active positions in order. At position $k$ the actual error is $R_{n_k}$ for some $n_k\le k$. A crossing then implies $R_{n_k}\ge b_k\ge b_{n_k}$. No independence of different cutoffs is used.

**Proof of sharpness for a false approval.** Consider the set of possible first crossing times $t_1<\cdots<t_l$ of the fair walk. If none exist the bound is trivial. A first crossing reaches exactly $b_t$ since steps have size one and the threshold is nondecreasing. Hence $b_t\le t$ and $t-b_t$ is even at each such time. For consecutive possible times $u<v$, a path crossing first at $v$ was below $b_u$ at $u$, so $b_v-b_u\le v-u$. Therefore one can construct a single deterministic sign sequence $\delta_i$ with cumulative sum $b_t$ at every possible first crossing time. Just join these points by unit steps and extend arbitrarily to $D$.

Choose singleton outcomes on every row, favoring the alternative at $\delta_i=1$ and the reference at $\delta_i=-1$. Such a world makes every error step a fair sign. Each row contributes its deterministic gain to exactly one of the score or the pending change. Consequently $S_k+G_k=\sum_{i\le k}\delta_i$ identically. At any first crossing by the error walk both $S_k-G_k$ and $S_k+G_k$ equal $b_k$. The apparent advantage is exactly $b_k$ and the pending advantage is zero. The false approval event thus attains the walk probability. This is worst-case sharpness for a specified boundary and an unrestricted ranking after conditioning. It is not a claim that the specific rule of taking the largest lower bound will always make a false choice on such an event.

**Computing the threshold.** With a constant boundary $b$, reflection gives the exact tail $\Pr(R_D\ge b)+\Pr(R_D>b)$. An arbitrary nondecreasing boundary can be calibrated by forward recursion. Move all surviving mass left and right with probability one half, discarding the portion at or above each threshold and accumulating its mass. On a short queue use integer counts. A line of slope fixed at training lets the agent protect a narrow region of likely switches without a universal threshold as high as a constant bound on the full queue. An arbitrary boundary selected after seeing failed votes loses this guarantee.

### A learned set of skills

Before seeing the private log the agent can separate requests into disjoint groups and rank within each. Let group $g$ have $D_g$ unresolved requests. Permit any combination of prefixes $k_g$ independently in the different groups. If $a_g(k)$ is a nondecreasing penalty with $a_g(0)=0$, then
\[
 \max_{(k_g)} \sum_g (S_{g,k_g}-G_{g,k_g}-a_g(k_g))
 \ \preceq\ \sum_g \max_{0\le k\le D_g}(R_{g,k}-a_g(k)),
\]
where the reference walks are independent and $\preceq$ denotes stochastic domination. The same time-change proof works independently in each group. The bound on simultaneous prediction error is attained when all outcomes are singletons. Convolution of the distributions of the group maxima gives a single correction for the whole learned library. Optimizing the observed scores minus their penalties also separates by group, avoiding enumeration of the product of possible cutoffs. This limit can be much tighter than dividing $\alpha$ by the number of combinations. It is still a cost for splitting the data across more groups.

**Regret.** Even if we simply maximize the observed score over prefixes, the unobserved difference from the best prefix is bounded by the range of the error walk. For any $k$, $G_k-G_{\hat k}\le(S_{\hat k}-G_{\hat k})-(S_k-G_k)$ when $\hat k$ maximizes $S$. The range of the walk with skipped steps cannot exceed that of the complete walk under the same coupling. The argument adds across disjoint groups. This gives a distribution-free prediction bound on regret relative to an oracle with access to the pending outcomes within the same policy class.

### Precedents and limits

[Statistical Performance Guarantee for Subgroup Identification with Generic Machine Learning](https://arxiv.org/abs/2310.07973) is a close precedent. It derives simultaneous bounds after sorting by a learned score, allowing a data-dependent cutoff, with Gaussian calibration for treatment effects under sampling and random assignment. [Rank-weighted treatment evaluation](https://arxiv.org/abs/2111.07966) studies the quality of a prioritization score. [Learn then Test](https://arxiv.org/abs/2110.01052) gives a general multiple-testing approach to choosing operating points. [Anytime-valid off-policy inference](https://arxiv.org/abs/2210.10768) protects inference over time in contextual bandits. These works and [the broader set](../logs/read_cl164.txt) matter directly. Ranking, simultaneous confidence bounds and optimizing after seeing evidence are established ideas. The new candidate contribution is a sharp finite bound for the *actual changes on pending work*, with the ordering allowed to use every successful trajectory from the same trial, and a one-attempt deployment mechanism that implements it.

All policies concern routing between already eligible actions. Choosing an arbitrary new order using the failed votes, reusing the same trial for the next agent's decisions, or making hidden requests easier by delaying them would break the argument. Existing systems may have reruns and independent labels and face a different problem. Real gains still require a useful ranking that justifies the cost of allocating trials. The size of a development set and the quality of the incumbent matter.


### Checks

[Job 7810771](../logs/ed-exact433-7810771.log) compared the [implementation](../src/rank433.py) with [exhaustive walks](../src/exact433.py). The check used all 17,576 positive integer nondecreasing boundaries up to one plus the horizon through eight steps. Crossings were possible for 15,521. The construction attained the worst false approval probability at every boundary. All 9,372 masked walk checks, 44 reflection identities, 600 simulations enumerating the full group paths and 2,400 group thinning checks passed.

To get a distribution for all vertical shifts of the same penalty shape in one calculation, work backward. At row $i$ the best walk increment from including that row and a prefix of the remaining ones is the current sign plus the future maximum minus $a(i)-a(i-1)$. Take the positive part to include the option of stopping immediately. Its distribution follows by shifting integer path counts twice and pooling the nonpositive tail at zero. This gives every possible cutoff using exact integer operations. The group distributions can then be convolved.

In an illustration with 2,800 eligible requests, a constant one-sided 5% boundary requires 104 net votes. A penalty $\lfloor k/16\rfloor$ gives an intercept of 25 and requires 51 votes at rank 420. It offers less protection against missed gains late in the ranking. This choice uses the estimated count of promising cases before seeing any failed assignment.

