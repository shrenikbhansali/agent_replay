# Testing a revision with one verdict

December 17, 13:44 UTC. [Characterization](421_after_learning.md) · [Exact arithmetic](../src/reject422.py) · [Checks](../logs/ed-exact422-7810005.log)

Suppose the agent has trained a model, built a memory, and written a rule for choosing one of two plans. It wants to know whether a proposed revision is better. The public history contains **every success**, the menus, and the mask of unsuccessful requests. The identity of the submitted plan is concealed on failures. Neither policy can use any of the hidden assignments. Each choice of plan in the original log was an independent fair draw. If there was just one option, there is no decision to evaluate.

The same statistic can answer two **different** questions. Which one is justified depends on whether the learner saw the requests on which it failed, and how future requests arise.

## Fixed stream, including arbitrary dependent tasks

Fix the public transcript, learner coins and resulting decisions. Restrict to failed requests where the two policies disagree. On each such request give one point if the old policy chose the rejected plan and minus one if the new policy did. Let $S$ be this sum over $d$ disagreements, and $\delta$ the actual number of improvements minus regressions on those tasks. Scores and gains on other failures are zero. With a deterministic binary verifier, on a failure **the two plans cannot both win**. If exactly one is right, the point is the correct sign. Otherwise it is a fair coin. Thus
\[
 S=\delta+R_{n_0}
\]
in law, where $R_n$ is a sum of independent fair signs and $n_0$ is the unknown number of unsolved disagreements. This works even with multiple valid answers in general, provided we restrict the target to failed pairs. To add the successful tasks as a known offset we require exclusivity there, or must separately know the paired contribution. Else success of a submitted plan need not determine its rival's score.

**Sharp one-sided test.** For an integer hypothesis $\delta\le k$, $-d\le k\le d$, the largest probability in any compatible world of observing at least $s$ is
\[
 p_k(s)=
 \begin{cases}
 1&s\le k,\\
 \Pr[k+R_{d-|k|}\ge s]&s>k.
 \end{cases}
\]
Use only attainable $s$, of the same parity as $d$. The test for no net benefit is a fair binomial upper tail when the observed sum is positive. Invert both tails at half the desired error each for a two-sided confidence interval on the actual gain. This is a weak null allowing many individual improvements and regressions. The bound is sharp for tests ordered by this statistic under the unrestricted product of local possibilities. Conditional uncertainty need not vanish if the procedures almost always differ and very few tasks are solved.

**Proof.** If $s\le k$ take a world with all signs deterministic and sum $s$. Otherwise first increase the mean up to $k$. While below it replace a deterministic minus by a fair sign, or if there is none, replace a fair sign by a plus. This preserves or increases each upper tail. At mean $k$, replace any deterministic opposite pair by two fair signs. If $T$ is the subtotal of the other terms, the change in upper tail is $[\Pr(T=s-2)-\Pr(T=s)]/4$. It is nonnegative since $T$ is a shifted symmetric unimodal walk centered at $k$, and $s>k$. Iterate. A world with $|k|$ deterministic signs and all other disagreements unsolved attains the result. In particular a null world of entirely wrong proposals is least favorable at zero, despite requiring **no correct alternative**.

## Transfer to new requests

A stronger protection of failed records yields a different guarantee. Freeze the logger and generator, then observe independent requests from a common distribution, including the candidate menu, its randomness, and binary rewards. Keep the failed requests themselves away from the learner until it has fixed the policies. The public archive may release the success pattern and all records on successes. Fit any two policies using this archive, previous independent information and separate learner coins. They must act on each failed request separately, without using its verdict or the other failed requests to design the rule. They may use the request and all its public proposals at inference. A model chosen using text from the failed examples for unsupervised training does not have this guarantee without further analysis.

Let $p_i(x)>0$ be the logging probability, $Y_i$ the binary potential outcome, $J$ the submitted index, $F$ the event $Y_J=0$, and $c_i=\pi_i-\rho_i$ the learned difference. Conditional on released training information, each failed record is an independent draw tilted by failure. On an independent new request with these same policies,
\[
 \Delta=\mathbb E\!\left[\sum_i c_iY_i\right]
       =\Pr(F)\ \mathbb E[-c_J/p_J\mid F].
\]
To verify, expand the right side by summing over $J$ and use $\sum_i c_i=0$. The request distribution in this identity is fixed independently of the training data. The equation allows many winners, uneven logging, and variable menus. The **sign** of the gain is identified if failures have positive probability. The scale $\Pr(F)$ is a population constant, not the realized fraction of failures in the released training data. Multiplying by that fraction gives a useful descriptive estimate, with no claim of conditional unbiasedness for the population magnitude.

On uniform pairs with deterministic policies, let $q$ be the new-request probability of a failure and disagreement, and $\theta$ the chance the old policy submitted the losing choice conditional on that event. Then $\Delta=2q(2\theta-1)$. More precisely, the old policy would select the plan the logger submitted and lost with. Conditional on $d$ such disagreements in the hidden data, the number of pluses has a binomial law with parameter $\theta$. For $\Delta\le0$ the exact upper tail uses a fair coin. A test of zero gain can therefore be valid for **both** the realized residual and the future sign, with a distinct interpretation in each case. With $q=0$ there is no population difference. The fixed-stream count interval above is not a population interval. A database shift or dependence among tasks can invalidate the second interpretation.

**Multiple proposed revisions.** An agent may freeze a finite list of proposals before revealing the failed identities and adjust the tests simultaneously. Selecting the largest apparent change then reporting its unadjusted test would be invalid. A later adaptive update can use an earlier audit if its own test uses a fresh block.

## Verification and literature

The independent finite enumerator checked all 7,337 tail problems through 21 disagreements and 4,048 coverage cases, at two error levels. Linear systems on small panels with 2 through 24 joint outcomes found 62 uniform and 1,980 nonuniform cases agreeing with the characterization. Another 900 checks cover the nonuniform one-task bias formula and 700 random populations cover the transfer identity. These are software checks on the mathematics. They have no empirical implication for a particular LLM.

[Freidling, Zhao and Gao](https://arxiv.org/abs/2405.07026) develop selective randomization tests for adaptive trials under sharp and partially sharp nulls. Their discussion explicitly flags broader nulls. [Chen and Andrews](https://arxiv.org/abs/2309.12162) analyze conditional information after adaptive batched experiments. [Wei et al.](https://arxiv.org/abs/2302.00299) learn with the correct answer or none of a random subset. [Yu et al.](https://arxiv.org/abs/1711.09535) use nonuniform complementary label channels. The transfer identity is an inverse probability contrast with a constant reward baseline of one. The paper should not present that identity or a binomial sign test in isolation as its new result. The harder question is which observations can already have trained the policies before a statistically valid test on the very same interactions.

