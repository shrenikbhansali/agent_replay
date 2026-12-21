# Which version should finish the work?

December 17, 14:29 UTC. Working theorem. [Same historical cases](421_after_learning.md) · [Earlier residual and population tests](422_test.md) · [Missing support](427_space.md). The target here is the change in completed requests on the actual pending part of a finite queue. There need be no statistical similarity between the requests.

Imagine a team with two ways to solve a task. One calls a new model, checks a tool and reads memory. The other follows the previously deployed procedure. There is a cost to running either and only one attempt is allowed. A third option is to leave the task pending while learning. Randomly choose among those three options independently on each request. Tell the updating agent about every success. Let it use the entire list of requests if desired, but do not tell it **which of the other requests failed and which are pending**. The agent can train a model, write a new decision procedure and retrieve successes for the choice between the two solvers. Freeze the resulting rule. Now open the unsuccessful assignments.

On a failed request where the proposed rule would differ from the reference, count one point if the reference solver failed, minus one if the proposed solver failed. Sum the points. With three equal probabilities, that sum predicts **the additional successes the rule will achieve on the work still to be done**. The prediction error has a finite-sample limit even if the requests repeat, are unrelated or would defeat both methods. The rule can be evaluated before any of the remaining attempts. This is more useful for directing an actual agent than a score on cases it already lost.

### Setting and target

Fix a finite population of requests and potential outcomes $y_{ti}\in\{0,1\}$ for running alternative $i$ on $t$. Each alternative can be an entire interactive procedure. In particular there is no requirement to execute an unchosen procedure to compute its output. Fix its randomness and any exogenous environment randomness producing its binary outcome. Each should have the same outcome whenever placed in the attempted or pending position. One request cannot change another's outcome. Neither solver may be replaced by a different untried solver during this evaluation. The router selecting solvers can change arbitrarily. This can include training weights and learning executable rules on the newly approved trajectories. For action scoring that requires extra precomputed drafts the compute must be charged even if no extra grade is used. For a rule using only pre-action information, one execution suffices.

Let $H$ be the release available for adaptation. It includes all successes and which agent earned each one, the attempt details on those successes and any other permitted disclosures. Let $I$ be the unresolved rows in this release. The private log contains a variable $J_t$ on each of them, either $*$ (pending) or agent $i$ (attempted and rejected). An agent seeing $h$ and using private learning coins chooses policies $\pi,\rho$. They may also depend on the exogenous inputs of all tasks. Set $c_t=\pi_t-\rho_t$ to measure a gain or $c_t=\pi_t$ to measure performance directly. Write $C_t=\sum_i c_{ti}$. Consider
\[
 G(J,y)=\sum_{t\in I:J_t=*}\sum_i c_{ti}y_{ti}.
\]
The prediction criterion is $\mathbb E[\widehat G-G(J,y)\mid H=h]=0$ for every fixed world and every attainable release, conditioning also on learning coins. **The number and identity of tasks remaining can be random.** We do not condition on the pending set unless it was revealed. Coverage below is for the realized pending gain, taken over the split and assignment conditional on the released archive.

### Characterization

As in 421 fix $h$. Let $w$ be the law of $J$ given $h$ in the reference world where all actions fail on unresolved tasks. All choices by the system must depend on the hidden world through observed responses only. All worlds formed by varying the hidden states of unresolved tasks, holding the observed successes and other public data fixed, must be possible. For necessity it suffices to allow no winner or any singleton winner on each unresolved task. For sufficiency allow any subset of winners. Auxiliary data must have a common distribution on paths that coincide, as when transcripts are fixed on successes, all other response data are binary, and the assignment coins are independent of the world.

**Theorem.** A predictor conditionally unbiased for all learned policy values exists if and only if the support of $w$ has the following property. At any supported log with a pending task, one may replace that single pending mark by any attempted agent while holding every other mark fixed, and the resulting log also has positive reference probability. The statement applies to arbitrary differences too when each task admits at least two choices.

The unique predictor based on $J$ is
\[
 \widehat G=\sum_{t:J_t=*}C_t
 -\sum_{t:J_t\ne *} c_{t,J_t}\frac{w(J^{t\gets *})}{w(J)} .
\]
Here $J^{t\gets *}$ replaces just entry $t$ by the pending mark. An unsupported numerator is zero. With other private randomness, average the predictor given the log to get this unique function. It minimizes conditional prediction error covariance by the variance decomposition. This generally does not identify the exact value on each realized queue.

**Proof.** Given $h$, world $y$ restricts the reference law to marks avoiding all its winners. Let $A_y(j)=\prod_{t:j_t\ne *}(1-y_{t,j_t})$. The unnormalized moment equations for $g(j)=w(j)\widehat G(j)$ are
\[
 \sum_j A_y(j)g(j)=\sum_j A_y(j)w(j)G(j,y).
\]
If the normalizer is zero, both sides vanish. Taking just the no-winner and singleton rows gives a square invertible matrix. Locally the no-winner row is all ones, and subtracting each singleton row gives the corresponding attempted-agent indicator. These span the pending indicator as well. The product across coordinates is invertible.

For each $t$, the proposed solution on all cells before dividing by $w$ is $w(j)C_t$ on a pending mark and $-c_{t,j_t} w(j^{t\gets *})$ on a rejected agent. Holding other marks fixed and summing against the local avoidance indicators gives $w(j^{t\gets *})(C_t-\sum_i(1-y_{ti})c_{ti})$. This equals the required contribution. It works for every subset of winners. The unique solution must vanish on every zero of $w$. This holds under the support property. Conversely if a supported pending mark cannot be changed to a specific attempted agent, concentrate the desired value or difference on that task and give that agent a nonzero coefficient. The zero cell gets a nonzero solution. This proves necessity. For one specified contrast, only the sum of these contributions must vanish at each zero.

**Average per pending request.** With value defined as zero on an empty remainder, let $K=|\{t:J_t=*\}|$. The same proof for $G/\max(K,1)$ gives
\[
 \frac{\sum_{t:J_t=*}C_t}{\max(K,1)}
 -\frac{1}{K+1}\sum_{t:J_t\ne *} c_{t,J_t}\frac{w(J^{t\gets *})}{w(J)} .
\]
The second denominator includes the case changed to pending. A prediction interval for the realized total can also simply be divided by the actual $K>0$ for a simultaneous event of coverage without an assertion conditional on $K$.

**Further negative training.** The moment proof extends to coefficients that depend on the complete private log, for prediction conditional only on the initial release. Use $C_t(J)$ on pending tasks and $c_{t,J_t}(J^{t\gets *})$ on attempts. This amounts to refitting the rule on all but that failure, treating it as pending. The learner must be computable on every relevant counterfactual log. This weaker conditioning loses the elementary independent error calculation below. Freezing a rule using the initial release avoids these refits.

### Implications

* Independent assignments give the local ratio $p_{t*}/p_{ti}$ for a rejected agent $i$. An arbitrary preference for the incumbent is permitted when the probabilities are positive. A single untried version cannot be evaluated in general.
* Releasing even just the **exact count of failed tasks** or insisting on a fixed nonzero pending quota can make the property impossible. The neighboring log differs by one attempt. This excludes universal unbiased prediction under that conditioning. It does not rule out useful conservative prediction or a target that averages over the release. Independently assigning each task a private mark implements the design. A shuffled queue with a private binomial cut also suffices. An observer of the throughput must keep it separate from the agent designing the policy.
* An agent can train on all successes. The only extra stage is a delay for some jobs and protection of the other assignments. The agent can subsequently learn from all rejected attempts when proposing a version for a new queue. With several rounds, condition on past deployments and collect fresh independent marks on each new batch.
* The historical result 421 requires a product of uniform rejected choices. Changing the question to work remaining makes positivity of appropriate neighbors sufficient, and even permits absolute performance prediction. The two expectations are different.

### A finite prediction bound for the equal three-way design

Use independent equal three-way marks and disclose just the successful records and exogenous data. Fix the policies using this archive. Let $D$ count unresolved tasks where the two deterministic policies disagree, including pending ones. Their assignments are still independent under $h$. Give a rejected reference +1 and a rejected proposed solver −1. Agreement contributes zero. The error $\widehat G-G$ for one disagreement has this law, conditional on the archive.

| Reference wins | Proposed wins | Error distribution |
|---|---|---|
| No | No | $-1,0,+1$ equally likely |
| No | Yes | $-1,+1$ equally likely |
| Yes | No | $-1,+1$ equally likely |
| Yes | Yes | zero |

Thus conditional on the indicators of nonzero errors the sum is distributed as a walk $R_n$ of $n\le D$ independent fair signs. Use the largest tail of such a walk for a prediction bound. For an integer $s>0$ the maximum equals
\[
 B(D,s)=\Pr(R_D\ge s)\vee\Pr(R_{D-1}\ge s)
\]
where a walk of negative length has tail zero. To see this, for each parity set $a$ to the smallest attainable sum at least $s$. Adding two steps changes the tail by $[\Pr(R_n=a-2)-\Pr(R_n=a)]/4\ge0$. At $s\le0$ use 1. Both endpoints are attainable in the many-winner world class by mixing tasks with one and two correct agents. Using $D$ alone can fail by parity.

With probability at least $1-\alpha$ given the release, the realized pending gain is at least $S-s_\alpha+1$ for $S=\widehat G$ and $s_\alpha=\min\{s\ge1:B(D,s)\le\alpha\}$. The chance of approving a proposal on $B(D,S)\le\alpha$ when its pending gain is nonpositive is at most $\alpha$, conditional on the released archive. This is a **joint prediction guarantee**, not a bound conditional on having accepted a change. All pending and failed inputs can be used to count disagreements if the policies do not learn from the partition. The number of unresolved requests is a conservative substitute. The per-case score and error formula extend to more than two agents with independent equal marks for every agent and the pending choice. Other submitted losers only add zeros to the error distribution.

### Choosing among proposed revisions

With two alternatives, after fitting, register a vector of comparisons. On task $t$ let $v_t$ collect the new minus reference probabilities of choosing the second alternative for all of them. Conditional on the release their joint prediction error is distributed as $\sum_{t\in I} b_t\varepsilon_t v_t$, for unknown $b_t\in\{0,1\}$, independent fair signs $\varepsilon_t$ and a mask $b$ independent of the signs. Condition on this mask. For any fixed vector of thresholds, the probability some component reaches its threshold is at most twice the corresponding probability with all $b_t=1$. Indeed add back the missing independent signs. On a crossing, the first crossing coordinate has at least a half chance of a nonnegative addition. This couples the events and proves the bound. The maxima can be scaled per coordinate, and two-sided intervals can use both directions. A Monte Carlo rank with the observed maximum included and independent simulated full walks gives a conservative test after multiplying its one-sided value by two. Condition on the simulated walks and apply the same crossing argument, then average using exchangeability and count ties against the candidate. This can handle many highly overlapping revisions, though Bonferroni or a single designated change can be better for small collections.

### Practical limits and literature

The queue must genuinely permit randomized delay, or have a random permutation with a concealed random split. A sorted deployment stream experiencing drift does not automatically qualify. Costs of exploration and lost immediate successes count in the total. New model weights can both act as the policy choosing between agents now and become one of the actual agents in the next trial. This distinction between the chooser and the solver is central. Check [test and roll](https://arxiv.org/abs/1811.00457), [adaptive treatment assignment](https://maxkasy.github.io/home/files/papers/adaptiveexperimentspolicy.pdf), complements and inverse propensity weighting in [425](425_update_prior.md). Priority has not been established. Separate the elementary prediction algebra from the exact conditional support characterization and the application to agents.


### Numerical verification

[Job 7810529](../logs/ed-exact431-7810529.log) ran [independent checks](../src/exact431.py) of the [prediction code](../src/pending431.py). Among 2,036 finite reference laws, the full moment equations rejected universal values and differences in the same 976 cases where the support property failed. The other 1,060 include 131 admissible incomplete supports. Checks covered 45,640 law and world combinations with arbitrarily many winners on the tested small menus. All 100 tests with log-dependent coefficients and random denominators agreed.

For 0 through 16 unresolved disagreements, enumeration of 4,845 outcome compositions and 66,861 composition and threshold pairs agreed. At all 153 cutoffs the worst probability of $\{S\ge s,G\le0\}$ exactly attained the error bound. To see sharpness take the length $n\le D$ of the same parity as $s$ as large as possible. At $s>0$ this parity is at least as favorable as the preceding walk with opposite parity, since a final step can turn $s-1$ into $s$. A step in the opposite direction, from the same parity as $s$ to the other, only loses some cases at $s$. Make $D-n$ requests winnable by both, and among $n$ singletons take $(n+s)/2$ gains and $(n-s)/2$ losses. Each singleton contributes its sign to either $S$ or $G$, never both. Thus $G+S=s$ and $S-G$ is a walk of length $n$. The event $\{S\ge s,G\le0\}$ is exactly $\{S-G\ge s\}$. For $s>D$ the event is impossible. Another 900 enumerations checked the simultaneous crossing inequality for randomly chosen coefficient matrices, masks and thresholds. These are checks of the mathematics. They provide no measure of practical power.

