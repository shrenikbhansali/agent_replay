# Evaluating every slate exactly

Let a fixed pool of $T$ slots have known binary grades and arbitrary hidden real scalar scores. A query reveals one score. Draw a uniform $K$-subset without replacement and select its maximum, breaking ties by a uniform random priority. We seek its **expected grade** $F_K$, integrating both randomizations exactly. All unrevealed scores can vary independently. No distributional promise, informative side channel or certified extreme score is assumed. The oracle counts distinct scalar calls. A paragraph below treats cached duplicates.

**Main consequence.** Computing one exact $F_K$ for $K\ge2$ certifies the grade for **every** size-$K$ slate under **every** realized priority. It simultaneously certifies all larger budgets. Savings are possible only if a long enough pure leading run exceeds the opposite maximum. On a mixed 16-pass, 16-fail pool, every score is mandatory through $K=17$. In contrast, [evaluating one sampled slate](exact_grade.md) can be cheap. The two targets have different sampling variance.

## 1. Sharp transcript bounds

Let $f_k(w)$ for an ordered word of grades denote
$$
f_k(w)=\binom Tk^{-1}\sum_{i=1}^{T} w_i\binom{T-i}{k-1}.
$$
For ties repeat the block's mean grade at every rank it occupies. Conditioning on the first sampled rank gives this formula, also used by [Wang et al.](https://arxiv.org/html/2612.02240v1) and [Gui et al., Eq. 54](https://arxiv.org/html/2610.34375v1). For a block of size $c$ following $d$ ranks, its total coefficient is $[\binom{T-d}k-\binom{T-d-c}k]/\binom Tk$.

Write $w$ for the observed word, $u$ for unknown passes and $v$ for unknown failures. The sharp interval hull of $F_k$ is
$$
[L_k,U_k]=[f_k(0^v\,w\,1^u),\ f_k(1^u\,w\,0^v)].
$$
For a fixed slate and priority, raising a pass or lowering a failure can only help. The displayed completions put unseen grades strictly outside the observed range. They attain both endpoints simultaneously over the curve. Interior values can be discrete. The midpoint has minimal worst-case absolute error $(U_k-L_k)/2$. A vector of midpoints minimizes worst-case maximum coordinate error. For nonnegative linear combinations the same endpoint sums are sharp. A difference between two budgets may have a tighter range.

The gap is exactly the probability of a grade change between these two completions under the **same** slate and priority, by binary monotonicity. A zero gap therefore forces agreement for every slate and priority of positive probability. All have positive probability. In particular, pairing two certified judges on common slates and priorities is valid with arbitrary completions of their unseen scores.

## 2. Exact algorithm and lower bound

$F_1$ is the known pass rate. A homogeneous pool costs zero. Otherwise for a single $K\ge2$ put $h=T-K+1$. For several budgets use the smallest requested one above one.

**Certificate.** Stop if all scores have been observed, or if all unseen slots have one grade $g$ and at least $h$ observed grade-$g$ slots strictly beat the best opposite score. This condition is necessary and sufficient.

* With unseen slots of both grades, a slate containing one of each changes grade between the two extremal completions.
* With only grade $g$ unseen, let $s$ observed grade-$g$ slots beat the opposite maximum strictly. If $s\ge h$, every $K$-slate hits one. Otherwise $T-s\ge K$. Choose a slate avoiding those $s$, containing an unseen slot and a best opposite slot. A priority placing that opposite first among any observed ties makes the two completions disagree.

This proves the certificate and its extension to every larger size. The same rule applies to any positive mixture of subset sizes using its smallest supported size above one. For iid sampling **with** replacement from the finite slots, every pair can form the entire support of a draw at $K\ge2$. Hence all scores are mandatory on a mixed pool.

**Sequential rule.** Use fixed orders within each grade. Query one of each, then the grade opposite the current best observed slot. At a mixed top tie either side is allowed. Once one grade is exhausted continue on the other. Check the certificate after each call. For a pure global winning grade let $W$ be its size, $L=T-W$, $b$ its number of strict witnesses beating the best opposite slot, and $J_h$ the position of its $h$-th witness in query order. Use $J_h=W$ if $b<h$. A mixed global top tie costs $T$.

$$
C=L+J_h,\qquad
\mathbb E C =
\begin{cases}
T & b<h,\\
L+h(W+1)/(b+1) & b\ge h
\end{cases}
$$
where the expectation uses uniform orders within grades. Any exact policy must exhaust the losing grade and reach $h$ winning witnesses or exhaust the winners. Once the first witness is seen, the procedure never queries another winner before exhausting the losing grade. It therefore attains the lower bound for the specified prefix orders, simultaneously at every budget if run to completion. In hindsight the smallest possible certificate costs $L+h$ if $b\ge h$ and $T$ otherwise. In particular at most $\max(0,W-h)\le K-2$ calls can be saved. On any strict mixed row with $b=1$, all $K<T$ above one demand every call. The entire curve including size two always requires every call on a mixed pool.

**Sharp minimax cost.** Fix the two numerical multisets, including any ties, for analysis and vary their within-grade placements. Policies must still be correct on all arrays. Under uniform placements, any adaptive order reveals a sample without replacement on each side. Its winning subsequence must reach the $h$-th witness, regardless of interleaving or observed magnitudes. When $b\ge h$,
$$
\Pr(J_h>j)=\binom Wj^{-1}\sum_{a=0}^{h-1}\binom ba\binom{W-b}{j-a},
$$
with out-of-range terms zero. The mean follows by exchangeable gaps around the $b$ marked positions, a standard [finite order statistic](https://link.springer.com/article/10.1007/s44199-025-00125-y). The uniform average lower bounds the worst placement for every increasing cost loss. Random within-grade order attains the same law for every placement. Knowing the multisets as trusted input would make the task trivial. A proxy ordering preserves exactness but changes the cost law.

**Cached texts.** If a grade-homogeneous text repeats with known multiplicity, one call reveals the whole group. The threshold still counts slots, so add the multiplicity of every observed strict witness. The rule is prefix-optimal in numbers of distinct texts. Under exchangeable scores among distinct texts within grade and unit query costs, query highest multiplicity first. For each fixed prefix length, this maximizes the probability of reaching the threshold. Condition on the opposite scores and number of winning witness texts. By induction on remaining queries, after any first choice an optimal remaining prefix consists of the largest remaining weights, irrespective of the first reveal. This produces a fixed set. Replacing any of its weights by a larger available weight cannot hurt under exchangeable marking. The descending order realizes every optimal prefix simultaneously. This average-placement result has no claim of minimax optimality over adversarial duplicate placements.

## 3. Approximation with a sharp optimality range

Check the sharp intervals before every call. Return their midpoints once all widths are at most $2\epsilon$. For strict scores, **the sequential rule above is also prefix-optimal for approximation** whenever at least one requested size $k$ satisfies
$$
2\epsilon < \frac{k(k-1)}{T(T-1)}.
$$
Indeed, if both grades are unseen anywhere, the gap is at least the probability a specified unseen opposite pair is drawn. With only one grade unseen and no strict witness seen, pair one unseen slot with the best opposite. In a strict order that opposite beats every observed slot. The same lower bound applies. Thus every acceptable transcript must already certify the full-pool winning grade. The policy reaches that first certificate with the shortest possible winning prefix and all losers queried. From then on there is only one side left. Widths are monotone, so it stops at the shortest acceptable prefix. The same permutation-averaging argument gives minimax cost under uninformative placements for fixed strict multisets. With $T=32$ and tolerance one percentage point the condition holds from $k=6$ onward.

The strict inequality and treatment of ties matter. Grades 00011, scores $(1,2,4,3,0)$, $k=3$, and $\epsilon=3/20$ give equality. Slot order within each grade and failure first cost five calls under the sequential rule, but indices $(0,1,3,4)$ suffice. Grades 0011, scores $(0,0,0,1)$, $k=4$ and $\epsilon=1/3$ admit a three-call certificate $(0,1,2)$, yet the tie choice in the reference code spends four. The interval stopping test remains valid.

**Useful price for a whole tail of the curve.** After exhausting one grade and finding $s$ strict opposite witnesses, the gap at every $k\ge K$ is at most
$$
\binom{T-s}K/\binom TK.
$$
Only slates missing those witnesses can change. To guarantee midpoint error $\epsilon$, substitute the smallest $s$ making that ratio at most $2\epsilon$ for $h$ in the cost law, falling back to full scoring if needed. This is an upper bound on calls for the exact interval rule. For $T=32,K=16$, six witnesses give error below 0.45 percentage points at all sizes 16 through 32. With 16 strictly superior passes this costs at most 22 calls versus 32 for exact evaluation. This is a synthetic illustration.

At $K=2$ there is a separate exact solution for every tolerance. With $P,N$ passes and failures and $i,j$ observed slots respectively, the width is $(PN-ij)/\binom T2$. Thus minimize calls subject to $ij\ge PN-2\epsilon\binom T2$. For repeated texts use the largest multiplicities first on each side and search over prefix lengths. This works for integrated ties.

## 4. Batching with a fixed, possibly predictive order

Uniform first-witness guarantees from [the single-slate result](exact_grade.md) do not directly apply to $h>1$. If $h=W-1$, a half-size probe can save nothing. Instead compare to the **realized sequential saving** $d=W-J_h$ in given orders. With chunk ends on each side, query the first chunk of each together, then follow the sequential rule one whole chunk at a time. The cost rounds $J_h$ up to its next winning chunk end. With $q_0,q_1$ chunks this uses at most $q_0+q_1-1$ rounds.

**Fewest fixed chunks for a desired fraction $\rho$.** On a side of size $n$ set $D=\max(0,n-h)$. For $D>0$ start at saving $e_1=1$ and iterate $e_{i+1}=\lfloor e_i/\rho\rfloor+1$ until exceeding $D$. Use ends $n-e_i$ in increasing order followed by $n$. Since the guaranteed saving is the largest $e_i\le d$, the first positive choice must be one and the next can never exceed the displayed recurrence without leaving an uncovered integer. Greedy extension is therefore shortest. Half retention uses savings $1,3,7,15,\ldots$.

**Two rounds.** Under fixed prefix access, the minimax expected fraction of realized sequential savings is
$$
1/(H_{D_0}+H_{D_1}),\qquad D_g=\max(0,n_g-h),
$$
where $H_j=\sum_{r=1}^j 1/r$ and at least one side can save. In round one exhaust one grade and leave $e$ slots unscored in the other grade $g$, drawing $(g,e)$ with probability proportional to $1/e$ for $1\le e\le D_g$. If unresolved, score the remainder. For true saving $d$ only choices probing the winning grade with $e\le d$ save, each contributing the same amount in expectation.

For necessity, if both sides remain after round one, every unseen slot is required in the final batch. An omitted slot could outrank an unseen opposite set above the first batch or fall below it. If only one side remains and the answer is unresolved, setting all other unseen slots low leaves any one omitted slot capable of changing the answer. For ratio $r$, first-batch probabilities on each side thus require $\sum_{e\le d} e\,p_{g,e}\ge rd$ for every $1\le d\le D_g$, all realized by suitable witness placements. Summation by parts gives $\sum_e p_{g,e}\ge rH_{D_g}$. This minimax benchmark fixes the prefix orders before randomizing cutoffs. Randomizing the orders themselves against a fixed hidden placement is a different comparison.

## 5. Paired uncertainty without enumerating slates

For two judges with common slate and priority, [the implementation](curve_query.py) computes grade disagreement in $O(T^3)$ arithmetic per size. This is the second moment of the binary grade contrast. For $k\ge2$ sum over ordered winners $i,j$ of different grades. Exclude pairs where either winner is strictly beaten by the other under its own judge. Give slots independent continuous uniform priorities with smaller first. On the triangle $x_i<x_j$, require judge B to rank $j$ strictly above $i$. Exclude remaining slots beating either winner strictly under its judge. Classify the rest into $s$ below both, $a$ tied only to A's winner, and $b$ tied to B's winner (possibly tied to both).

If $r$ tied slots are chosen and $q$ of these are in the last class, the priority integral on this triangle is $1/[(q+1)(r+2)]$ by integrating $(1-x_i)^{r-q}(1-x_j)^q$. Summing over $q$ by Vandermonde gives the contribution
$$
\sum_r \binom{s}{k-2-r}
\frac{\binom{a+b+1}{r+1}-\binom{a}{r+1}}{(b+1)(r+2)}.
$$
Add the symmetric triangle and divide the total by $\binom Tk$. Exactly certified mean queries suffice for this computation. Approximate completions cannot be substituted without an additional error analysis.

## Attribution and checks

[Sui and Tang, Theorem 2 and Algorithm 1](https://arxiv.org/html/2610.14996v1) supply the general interval-certificate principle and specialize to the first-witness single-slate rule. The finite-pool rank average is established above. The additional steps here are the threshold for exact certification of all slates, the order-statistic cost, the strict approximation range and the paired calculation. [Shah and Li](https://arxiv.org/abs/2610.08719) study independent noisy score replicates and [Schweisthal et al.](https://arxiv.org/abs/2610.09250) study off-policy estimation. Those objectives differ from exact recovery on one deterministic pool.

[Seven synthetic tests](test_curve_query.py) compare with explicit subset enumeration, brute-force minimum prefix lengths, uniform order costs, duplicate slots, all priority permutations for small paired examples and finite batching schedules. Run python3 -B -m unittest rank2.test_curve_query from the checkout. No archive outcomes enter these checks.
