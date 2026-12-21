# Can an agent test its own update after training on every success?

December 17, 13:38 UTC. Working theorem. [Prior calculations for comparisons fixed in advance](415_design.md) · [What can be released to learning](381_simulation.md) · [Empirical motivation](390_results.md)

The order of events is essential. An agent earns feedback. It trains new weights on the successful programs, adds all of them to memory, and rewrites the procedure that decides between competing plans. Only **then** does it know which two policies to compare. Must it save separate training examples for that test?

On a fixed history of public candidate menus there is a sharp answer. A simple design keeps **every success for learning**. A later comparison can use all the failed requests, including those where no candidate can possibly solve the task. The single submitted grade doubles as an evaluation under an exact information restriction. The restriction is necessary even if the agent would only reveal partial information across many of the failures at once.

This is a finite-history statement. A separate evaluation is needed for generalization to new tasks or for a different distribution of learning histories. The central claim concerns an estimate of a change in **routing among existing proposals** after adaptation. A new solution that does not match an old candidate is not generally evaluable.

## Setup

On each request $t$ there is a public menu of $m_t\ge2$ distinct outcomes of candidate procedures. Duplicates are merged. Invalid outputs with known zero reward are removed. A hidden state $y_t$ is either zero (no winner) or one of the singleton winners $1,\ldots,m_t$. The model covers deterministic exact verification and permits a task on which all proposals are wrong. The legal world class is the full product of these local possibilities. Singleton or empty menus can be handled separately, because comparisons supported on them are trivial.

The logger tries just one index $J_t$ and learns whether it won. It can randomize, correlate choices across requests, reorder its visits, and condition later decisions on earlier results. It has no other information about $y$. Let $H$ denote everything exposed to learning and policy design before the comparison. It must reveal the success/failure mask and the winning index of every successful submission. This lets all successes be used in both the weights and the episodic store. The learner may see additional information. Public proposals are part of the history. For the theorem first fix them exogenously. An extension to adaptive proposals is below.

After seeing $H=h$, the agent may fit its weights, revise its memory and change its harness. It chooses two possibly randomized routing policies $\pi,\rho$ on the menus. Their action distributions may depend arbitrarily on $h$. Condition also on the learner's independent private coins. Write $c_{ti}=\pi_t(i)-\rho_t(i)$. The target can be the sum of any such gains, with arbitrary fixed task weights, or their mean on the entire history or just on failures. Denominators must be fixed given $h$. On successful requests the gain is known. On failed requests the target is $c_{t,y_t}$, with $c_{t,0}=0$. More generally allow any row of coefficients summing to zero, or a vector of such rows.

The evaluator can use the full private log after learning. Require **conditional unbiasedness for every admissible world and every possible learned comparison**. For every $h$ of positive probability in that world, the expected estimate conditional on $h$ must equal the specified target in that very world. We allow a distinct estimator for each comparison. This requirement is strictly stronger than correctness in expectation for a fixed policy proposed before the logger runs.

## Theorem 1. Characterization of all honest releases

Fix $h$. Let $F$ be its failed requests. Form the reference world $y^0(h)$ with the disclosed winners on successes and no winner on any failure. The following are equivalent.

1. Every archive-dependent comparison defined above has a conditionally unbiased estimator in all worlds consistent with $h$.
2. In the reference world, given $H=h$, the rejected indices $(J_t:t\in F)$ have the **product of uniform distributions** on their respective menus.

When the conditions hold, one estimator on a failed request is
\[
 \widehat\Delta_t=-(m_t-1)c_{t,J_t}.
\]
Sum with the known successful contributions. Given $h$ and the rejected indices this is the unique unbiased function, under the all-worlds requirement for the stated target. It has the smallest conditional covariance in every possible world, even among estimators built on the entire private transcript. Absolute success of a post-training policy on the failed tasks is generally unidentified.

### Proof

**Likelihood on failed paths.** A data path ending in $h$ has the same probability in any world where all responses on that path agree. The environment enters solely by these deterministic responses. This remains true after including every private coin, or after integrating them out. The reference world therefore gives $h$ positive probability whenever any world does. Conditional on $h$, the private transcript in another world has the reference law restricted to
\[
 \bigcap_{\{t\in F:y_t\ne0\}}\{J_t\ne y_t\},
\]
renormalized if this event has positive probability. In particular the conditional distribution given the rejected indices themselves is common across all consistent worlds. This is why retaining auxiliary private coins cannot defeat the necessity argument.

**Sufficiency.** If the reference law is product uniform, restrictions leave the indices independent. For no winner the index is uniform on the full menu. Its mean score is zero by $\sum_j c_{tj}=0$. For winner $i$ the index is uniform on the other $m_t-1$ actions. The sum of their coefficients is $-c_{ti}$. This gives the claimed conditional mean even though the policies did not exist at collection time.

**Necessity, one task in any slice.** Fix $t$ and restrict the other failed tasks to any collection of leave-one-out events as above with positive mass. Take a comparison that is zero except on $t$. In the resulting law with $y_t=0$ let $p_i=\Pr(J_t=i)$ and let $Z$ be its unbiased estimate. Missing support for any $i$ makes world $y_t=i$ observationally identical to zero, contradicting a comparison that puts weight on $i$. Thus $0<p_i<1$. We have
\[
 \mathbb E Z=0,\qquad \mathbb E[Z\mathbf 1\{J_t\ne i\}]=(1-p_i)c_{ti}.
\]
Sum the second relation over $i$. The left side is $(m_t-1)\mathbb E Z=0$. Hence $(1-p)^\top c_t=0$ for all zero-sum vectors, which forces $p$ uniform. It suffices to use the elementary pairwise comparisons. Crucially the same conclusion holds on **every** positive-mass slice of the other tasks, since each slice is the conditional law in a possible world.

**Necessity across tasks.** Under the unrestricted reference law, for every $i$ the centered indicator $\mathbf 1\{J_t=i\}-1/m_t$ integrates to zero against every product of leave-one-out indicators on the other coordinates. Zero-probability slices contribute zero automatically. Together with constants, these products span all functions of the other indices, because $\mathbf 1\{J_u=j\}=1-\mathbf 1\{J_u\ne j\}$. Thus $J_t$ is uniform even conditional on all the others. Apply this for each $t$ to obtain the product law. Uniform marginals do not suffice.

**Uniqueness and minimum variance.** Average any valid estimate over the additional private randomness given $h$ and $J_F$. This produces a common function in all worlds. For each failed task the matrix from the unknown winner to the law of its rejected index conditional on failure is $(\mathbf 1\mathbf 1^\top-I)/(m_t-1)$ on the singleton states. This matrix is invertible, with eigenvalues $1$ and $-1/(m_t-1)$. Every product of singleton states is feasible under condition 2. The conditional observation matrix across them is the tensor product and is invertible. Expectations therefore uniquely fix the function, already exhibited above. The conditional variance decomposition gives the covariance assertion. Finally for a single failure the null distribution equals the average of the singleton distributions. Its target must be their average for any unbiased function. Policy accuracy is zero under the null and has average $1/m$ under the singleton worlds, which violates the identity. This also shows why an arbitrary new candidate or abstention with known zero cannot simply be added to one side of the comparison.

## Operational consequences

**A sufficient protocol.** Independently draw a uniformly random distinct candidate on each task. Make all successful traces available to the agent. On failures release the public menu, all its proposals and the fact that the task did not yield a positive example. Hide which one was submitted, including every downstream signal such as negative gradients, timing traces and assignment seeds that could reveal that information. Handle selection randomness with an independent source, withheld until the policies and requested comparisons are frozen. For post hoc experiments use an explicit data split between the evaluator and the learner. This does not address deliberate leakage or memorized benchmark answers in pretrained weights.

**Why a tiny leak can break the guarantee.** With two binary menus and two failures, revealing the parity of the tested indices leaves each marginal uniform under two null tasks. If the second task has a known singleton winner under a different possible world, its rejected index is forced, and parity reveals the first. The required condition fails. More generally no function of the vector of rejected assignments can give any information about those assignments conditional on the rest of the released archive, in the uniform reference design. Success identities are unrestricted.

**Adaptive menus and rolling use.** The path argument also works if later requests or candidate menus depend on the previous released archive. Fix the public transcript. Every possible reassignment of the hidden winners among the realized failures must be admissible holding the successful tasks fixed. The world must be able to specify responses off that path too. With fresh independent uniform logging and proposals computed from released data alone, the factorization persists at every such transcript. The learner may compare agents produced by all its intermediate updates at the end. To let an audited result guide the *next* revision, spend the rejected identities from a completed block only after that block's candidates are frozen. Condition on past audits when collecting the next block. The theorem does not allow an agent to repeatedly select policies from the same unsealed audits. A fixed list of comparisons may instead use simultaneous inference.

**A biased logger.** For a single failed task with full-support reference probabilities $p$, estimating $c_y$ with $c_0=0$ requires $p^\top c=0$. This condition is sufficient as well. If the rejection score is $z_i=-(1-p_i)c_i/p_i$, its expectation under no winner is zero and it satisfies each leave-one-out identity. More generally for arbitrary desired values $f_i$ including $f_0$, realizable expectations are exactly the hyperplane $f_0=\sum_i (1-p_i) f_i/(m-1)$. To see sufficiency set $z_i=[f_0-(1-p_i) f_i]/p_i$ and check each equation. The optimal worst absolute bias for the contrast is therefore $|p^\top c|/[2(m-1)]$. The probability-weighted average of the singleton means equals the null mean, forcing this bound by the triangle inequality. Shift all singleton targets by a common amount and the null target by its negative until the identity holds. For a choice of any two actions the worst comparison costs $(\max_i p_i-\min_i p_i)/[2(m-1)]$. This quantifies the conflict between always favoring the incumbent and universal unbiased comparison when every success trains.

**Related work to check closely.** The single rejected-index correction on a covered task is the loss difference implicit in [Ishida et al. 2017](https://arxiv.org/abs/1705.07541) and [Ishida et al. 2019](https://arxiv.org/abs/1810.04327). Prior work on [selected completely at random](https://arxiv.org/abs/2311.15502) and [instability of unbiased complementary losses](https://arxiv.org/abs/2007.02235) matters. The proposed advance is the necessity and sufficiency of **joint** conditional randomization under unrestricted archive-dependent learning, including tasks with no winner, and its use in a continuing agent. This is a working claim pending broader search in adaptive inference, data carving and bandit evaluation.
