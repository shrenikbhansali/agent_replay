# What marginal balancing removes from an update

21 December 2026 · [Exact design](833_pre.md) · [Order-only design](841_pre.md) · [Local changes](845_pre.md)

## A contrast at a common parameter value

Let $a,b\in\{-1,+1\}$ mark the presence of a list and examples for a given record $i$. The list bit could also choose the order of a list that is always present. Write $\ell_i(a,b;\theta)$ for the **sum** of the token losses on the same answer, using a fixed parameter value. For every record, with no smoothness or model assumption,

$$
\ell_i(a,b;\theta)=\mu_i(\theta)+a\alpha_i(\theta)+b\beta_i(\theta)+ab\gamma_i(\theta).
$$

The four coefficients are the equally weighted means of $\ell_i,a\ell_i,b\ell_i,ab\ell_i$ over the four displays. This is the ordinary two-factor contrast decomposition. A rehearsal slot contains both values of each factor exactly once. Its two displays therefore share a common product $s_i=ab$, either $+1$ or $-1$. Its contribution to the sum loss is

$$
L_i(s_i;\theta)=2\mu_i(\theta)+2s_i\gamma_i(\theta).
$$

This cancels *both* main effects exactly for each record regardless of how large they are. The two possible choices for a record differ by $4\gamma_i$. If the batch is averaged by its total number $T$ of supervised tokens and has the same slot order across two runs, the difference of the pre-clipping gradients **at a common parameter value** is

$$
g(s;\theta)-g(s';\theta)=\frac{2}{T}\sum_i(s_i-s_i')\nabla_\theta\gamma_i(\theta).
$$

If $\gamma_i$ is common to all slots in the batch, equal sign counts make even this term cancel. A difference of the common-state update requires some record-specific interaction gradients. If the right-hand side vanishes at every common iterate, the whole histories agree by induction for a deterministic optimizer with the same starting state and schedule. The implication does not require SGD. The *gradient formula* is for the incoming gradients. AdamW, normalization and clipping are nonlinear, so one cannot generally add the effects of separate updates to recover the effect of a joint update. Rounding and different padding can create additional numerical variation.

## Why changing only prior replay can affect current reliance

For a test API $j$, let $C_j(\theta)=\mathbb E_{q\mid j}[\sum_{a,b}ab\,Y(q,a,b;\theta)/4]$. Our outcome $Y$ is correctness of a freely generated answer. We never differentiate this indicator. The contrast in 835 is the difference of $C_j$ between histories that paired this API's help in opposite ways, oriented by its assignment. It can be positive if only the no-example prompts respond to practice. It does **not** imply that showing both forms of help improves accuracy. This distinction is important when retrieval can substitute for a failure to remember.

A local continuous calculation offers a falsifiable perspective. Use the negative mean teacher-forced loss as a smooth evaluation utility and take one SGD update with step size $\eta$ at a shared state. For source $i$ define $\Gamma_j$ to be the average interaction coefficient of the positive evaluation loss on target $j$. If the two batch histories differ only in $s_i=\pm1$,

$$
C_j(\theta^+) - C_j(\theta^-)
= \frac{4\eta}{T}\left\langle\nabla\Gamma_j(\theta),\nabla\gamma_i(\theta)\right\rangle+O(\eta^2).
$$

This follows by first-order Taylor expansion of $-\Gamma_j$ at the common state, with bounded second derivatives in the neighborhood of both steps. If using mean token utilities, include that normalizer in $\Gamma_j$. When the evaluation record and teacher-forced training record coincide the leading term is nonnegative. It can have either sign on a new record. A fixed preconditioner inserts its matrix into the inner product. Applying this calculation directly to finite full-trajectory AdamW effects or discrete action success would be unjustified. [Studies 845–848](845_pre.md) therefore intervene on the actual learner and evaluate all generated calls. [Relevant precedents](844_literature.md) include TracIn and LESS.

## A practical comparison

Suppose a learner chooses the association once per record, caches that choice and reuses it. Even with fair marginal frequencies this leaves a term of constant sign for each record that is repeated under the same rendering. Drawing a fresh sign per occurrence removes the bias *in expectation conditional on a fixed state independent of that draw*. Alternating the sign for a record keeps its unweighted excess below two occurrences at every prefix, but the gradient changes between uses. There is no guarantee of better downstream utility.

To see what the alternation can control, let $h_r$ be any vector attached to the $r$-th occurrence of a record, including a weight or learning rate. Pairing successive uses with opposite signs gives

$$
\left\|\sum_{r=1}^{2k}s_r h_r\right\|
\ \leq\ \sum_{v=1}^{k}\|h_{2v-1}-h_{2v}\|.
$$

A last odd occurrence adds its norm. This is a triangle inequality along the actual trajectory. It does not compare two optimizers' paths. If repeated interactions change slowly, alternation can reduce persistent excess. If the optimizer reliably assigns larger weights to every other occurrence, raw alternation can fail. Testing cached, fresh and alternating assignments at equal training and display budgets is more informative than comparing alternation to a learner with fewer demonstrations.
