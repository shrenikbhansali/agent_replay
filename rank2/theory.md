# Which deployment decisions can a pairwise leaderboard certify?

This note gives finite identification results, two cost comparisons and prospective tests. [The implementation](rotation.py) audits existing rank lists. [The tests](theory_test.py) use synthetic inputs exclusively. No new archive outcome informed the arguments.

## 1. A converse to the ranking construction

In the original construction the scores are fixed and the file changes. Here an observer can ask for the score of **every** file. The question is what these reports imply about deployment if the underlying scalar rankings are unavailable. We vary those latent rankings while keeping all observed reports exactly fixed. An analyst with the actual response scores can simply measure deployment on the observed lists.

### Setup

There are $R$ equally weighted rows. Each contains $m\ge1$ distinct passing responses and $m$ distinct failing responses, with fixed labels and identities. A judge imposes an arbitrary strict scalar order per row. A fixed tie breaker independent of the pairing can define that order. All strict orders are allowed. There is no constraint coupling judges or rows through a shared parametric family. Each file matches passes to failures bijectively, independently specifiable by row. Pair credit is one if the pass ranks higher. Let $A$ and $B$ be the minimum and maximum **total number of wins** attained by a judge across the files, out of $mR$.

The observable in the pooled experiment is the vector of exact leaderboard totals for all judges, indexed by file. The local experiment also reports how each row scores on every file. Neither experiment releases individual comparison outcomes. For deployment return the highest-scoring response on each original list. Let $T$ count how many selections pass.

### Theorem 1. Sharp bounds from every possible leaderboard

Conditional on the pooled reports, the possible values of $T$ are exactly the integers in

$$
\boxed{\max(0,B-(m-1)R)\ \le T\le\ \min(R,A).}
$$

Every binary vector of row successes of any allowed size is attainable. The bounds hold jointly and independently for all judges. In the local experiment apply the bounds separately with $R=1$ and sum the endpoints. There the identity of the successful rows may be constrained.

**Necessity.** A passing winner beats its assigned opponent in every file. A failing winner forces at least one loss in every file. Thus $T\le A$ and $R-T\le mR-B$.

**Sharpness.** Read row $r$ from highest to lowest score. Write $d_r(t)$ for the number of failures minus passes in its first $t$ positions. This walk begins and ends at zero. Let $L_r,H_r$ be its minimum and maximum.

The minimum number of pair wins on a row is $-L_r$. In any prefix with more passes than failures, the excess passes must beat their assigned opponents. To meet the bound, scan the list and assign each pass an unused earlier failure whenever possible. The number of passes left unmatched so far increases exactly when the prefix sets a new low. Match those remaining passes to unused failures at the end. Reversing the roles shows the maximum number of wins is $m-H_r$. Hence $A=-\sum_r L_r$ and $B=mR-\sum_r H_r$.

Move a prefix of length $t$ to the end, carrying the response identities with it. In every matching the change in wins is $d_r(t)$. Each moved failure adds one win, each moved pass removes one, and pairs with both endpoints moved cancel. The new top is the grade of the next step. To obtain a passing top the possible shifts are exactly all integers in $[L_r+1,H_r]$. A failing top permits $[L_r,H_r-1]$. Indeed a closed walk with unit steps traverses each adjacent level in both directions. Empty prefix cuts are allowed.

For a desired success pattern of size $T$, the achievable sums of shifts are all integers from $\sum_r L_r+T$ to $\sum_r H_r-R+T$. Zero belongs to this interval exactly under the displayed bounds. Choose cuts with zero sum. **All indexed totals are then simultaneously preserved**, even for files that were never queried. The construction works independently for each judge. This proves the result. The same proof shows the two extremes alone give the sharp full-list interval.

### Consequences

* A local report leaves both grades possible exactly when the walk visits both signs. Under uniformly random grade strings the identified fraction is $2/(m+1)$. Each sign-restricted class has $\binom{2m}{m}-\binom{2m}{m+1}$ members by reflection at the first forbidden step. This is a combinatorial check, not a prior over real judges.
* If the intersection of the $J$ judges' integer intervals contains at least $J$ values, every strict deployment order is possible. An exact necessary and sufficient condition for every order when $J\ge2$ is $u_b-\ell_a\ge J-1$ for **every distinct** $a,b$, using lower and upper counts $\ell,u$. Necessity puts $a$ last and $b$ first. Sufficiency assigns the smallest admissible integer above the previous one from worst to best. At step $k$ the result is the maximum over previous positions $i\le k$ of their lower bound plus $k-i$, which fits. A large common intersection is sufficient but can be stronger than necessary.
* Even perfect pairing stability can recommend the wrong judge. Place $q$ passes first, then every failure, then the remaining passes. Or put $m-q$ failures first, then all passes, then the other failures. Both have exactly $q$ wins for every matching, for $1\le q<m$, with opposite top grades. Choosing $q=m-1$ for the wrong judge and $q=1$ for the right one gives the sharp guaranteed lead $1-2/m$ on every file, with deployment loss one. At $m=16$ the margin is 87.5 percentage points. More generally, if a fixed design gives each candidate its own share of one side's total exposure, the sharp wrong-over-right lead is one minus the lightest pass share and the lightest failure share. Put those two candidates at the top of the right and wrong rankings respectively, then order the rest to favor the wrong judge.
* Divide each interval by $R$. The worst regret of choosing judge $a$ is $\max(0,\max_{b\ne a}u_b-\ell_a)$ in the normalized units. For a randomized choice with probabilities $p_j$ the sharp worst expected regret is $\max_j[(1-p_j)u_j-\sum_{i\ne j}p_i\ell_i]$. Take each possible oracle winner in turn and optimize the resulting linear function. If all intervals cover $[0,1]$, a deterministic rule has worst regret one and the minimax randomized regret is $1-1/J$, attained by the uniform rule. These are worst cases over rankings consistent with a reporting restriction. They say nothing about how likely those rankings are.
* With recorded scalar scores the direct full-list grade costs no extra forward passes. On $n$ independent prompts with utilities in $[0,1]$, selecting the largest sample utility gives expected population regret at most $\sqrt{\log J/(2n)}$. Subtract the empirical result of a fixed best judge, whose error has expectation zero, then bound the expected maximum of $J$ centered sample means with Hoeffding's lemma. A report of the top grade per row closes the finite-panel gap. Generalization still needs independent prompts.

### Scope

The theorem concerns one use of each occurrence on both sides of a bipartite comparison, with no restriction on which pass faces which failure. If fewer files are legal the constructed witnesses still agree on them. The endpoints proved sharp here can then be **inner** bounds on the larger set of compatible outcomes. Conversely, observing per-pair decisions or requiring repeated strings to share a latent score can shrink that set. A fixed score-order tie breaker differs from an orientation-dependent choice or half credit on tied score pairs. Repeated slots and orientation-specific rules in the original PPE study should not be silently converted to this model. Use clean distinct lists and state the induced deployment composition. A balanced list need not represent natural best-of-$K$ sampling.

## 2. Smaller deployment budgets and the information that resolves ambiguity

### Rotation lemma

For uniform candidate exposure within each grade, every compatible **grade string** on a row is a cyclic rotation of the original, subject to the following offsets. With $P$ passes and $N$ failures, a file uses each pass $L/P$ times and each failure $L/N$ times for integer $L$ divisible by both. All assignments of occurrences are available, repetitions allowed. A rotation after $i$ passes and $j$ failures changes every row total by $L(j/N-i/P)$. This must vanish locally or sum to zero across rows in a pooled count. For a local experiment with coprime $P,N$, only trivial cuts exist. With arbitrary row weights use weighted offsets in the relevant units.

**Proof.** One direction is the rotation argument. Conversely the change on any row is constant over that row's matchings since all other rows can be held fixed. Let $W,W'$ be its binary pass-by-fail credit matrices and $D=W'-W$. Swapping two opponents shows all rectangle differences of $D$ vanish. Therefore $D_{ij}=a_i+b_j$, with integers obtained by subtracting a reference row and column. Here are the cases, including the case in which only one component takes both signs.

1. If both terms vary then their ranges each equal one, since their sum lies in $\{-1,0,1\}$. Thus $D_{ij}=-1_{\{i\in I\}}+1_{\{j\in J\}}$ for nonempty proper subsets $I,J$. In the old order all passes in $I$ precede every failure outside $J$ and every failure in $J$ precedes all passes outside $I$. So the members of $I\cup J$ can be made a prefix by commuting adjacent labels of the same grade. More explicitly every outside-before-inside inversion is between like grades. Rotating after that prefix produces exactly $W'$.
2. If only the row term varies, a $-1$ row in $D$ is an all-win pass moving from above all failures to below them. A $+1$ row moves in the other direction. Their numbers need not agree in a pooled experiment. Pair off equal numbers of opposite moves, exchanging their pass identities. This leaves the grade string unchanged. Any excess is a rotation of leading passes to the bottom or of trailing passes to the top, with the stated net offset. The column-only case exchanges failures. If both signs occur in equal numbers, labeled matrices can differ **without any change in the grade string**.
3. Constant zero preserves the matrix. Constant $+1$ or $-1$ simply exchanges the pass and failure blocks.

The credit matrix uniquely fixes the grade string. A pass beating $w$ failures has exactly $N-w$ failures above it, so the row sums assign the passes to the $N+1$ gaps. The lemma identifies a class of grade strings. It does not claim every labeled matrix in the class is a direct rotation with unchanged within-grade identities.

The assignment identity is classical, see [Ćustić and Klinz, p. 3](https://arxiv.org/pdf/1405.6096). The graph version of the rotation step also follows by orienting the complete bipartite graph by the scores. Rectangle cycles determine all cycle imbalances. [Pretzel's orientation theorem](https://doi.org/10.1007/BF00390104), restated in [Develin, Macauley and Reiner, Proposition 4.4](https://www-users.cse.umn.edu/~reiner/Papers/toric-posets-offprint.pdf), gives equivalence under source-to-sink flips. A source can move to the front past like grades and rotate to the end. The additional content here concerns pooled offsets and sharp deployment conclusions under this reporting protocol.

### Exact curve bounds

If $y_t$ is grade at rank $t$ on a list of length $M$, the number of successful size-$K$ subsets is $\sum_{t=1}^M y_t\binom{M-t}{K-1}$. This follows by conditioning on the selected response. See [Wang et al., Appendix A](https://arxiv.org/html/2612.02240v1). An equivalent form for $K\ge2$ partitions mixed subsets by the highest-ranked pass and failure in them. Let $p,n$ be ranks within the two grades, starting at one. The count is

$$
\binom{P}{K}+\sum_{p=1}^P\sum_{n=1}^N
1_{\{\text{pass }p\text{ beats failure }n\}}\binom{M-p-n}{K-2}.
$$

At $K=2$ this is an affine function of within-row AUC. At $K=M$ only the comparison $(1,1)$ matters. The identities of those opponents are judge-dependent. For equally sized balanced lists the pooled reports identify $K=2$ by averaging matchings, even when the full-list interval spans every outcome.

For each row enumerate its $2m$ cuts and record the minimum and maximum count at each shift. Add these tables by dynamic programming on cumulative shift, retaining separate minima and maxima. Start and finish at zero. Local identification keeps only shift zero within each row. This yields sharp endpoints for each $K$, with no claim that intermediate integers or simultaneous endpoints across all $K$ are attainable. Row options take $O(Rm^2)$ operations, the pooled recurrence at most $O(R^2m^2)$, with $O(Rm)$ working space. Full-list bounds and cut witnesses instead take $O(Rm)$ time.

**Why file identity matters for smaller budgets.** The strings 11011000 and 11100100 both give twelve matching files with three wins and twelve with four. Neither has a proper balanced prefix. With indexed reports the respective best-of-four counts are pinned to 60 and 65 of 70. A histogram alone cannot distinguish these cases.

### How much extra information is sufficient?

Assume $m\ge2$ and equal group sizes. These are information results for recovering missing data from totals, rather than a recommendation to enumerate files.

* **One integer locally.** Alongside all local indexed totals, report the number of failures beaten by a prespecified pass on each row. In the mixed case the change to this count is $|J|$ or $|J|-m$, always nonzero. The remaining cases preserve the grade string since the local shift must vanish. This identifies the entire best-of-$K$ curve. The extra count uses $m$ individual pair outcomes. Fewer than $m$ prespecified individual probes can fail in the worst case. There is an untouched pass and an untouched failure. Put them first, pass then failure, followed by another failure, and rotate after the first two. Every probe and every local total agrees, but the winner's grade flips.
* **Two integers in the pooled case.** Also report how many passes beat a prespecified failure. The anchor row count rules out the mixed case. The column count measures any net change from row-only moves, and conversely for column-only moves. Thus both counts pin the grade string in each row. The corresponding $2m-1$ individual outcomes form a spanning tree and recover the labeled matrix if retained individually, since an additive difference vanishing on a spanning tree is zero. If a common disconnected probe graph is repeated across two or more rows it can fail. Choose a proper union $C$ of components containing both grades. Any component containing an edge works. With no edges take one vertex of each grade. Let $F$ be its complement. Start the first row with $C$ then $F$, the second with $F$ then $C$. Keep the leading grade of $F$ the same in both rows. Make the leading grade of $C$ pass in the first and fail in the second. Swap the two blocks in both rows. Every probe agrees, the offsets cancel and the pooled number of passing tops decreases by one.
* **One integer exposure schedule.** Suppose all responses must appear at least once and only the local totals of all assignments at one fixed exposure vector are available. To guarantee identifying the top grade for every order, no nonempty proper subsets of passes and failures can have equal total exposure. Such a pair of subsets could form a prefix rotated at zero cost and change the top. Conversely, a mixed difference changing the grade would require just such an equality, and one-sided zero-cost differences with both signs always preserve the top grade. This is a [primitive partition identity](https://mathweb.ucsd.edu/~ronspubs/96_02_primitive_partition.pdf). The minimum number $L$ of comparisons per file is $m^2$. Take the $m$ proper prefix sums on each side, including zero. Their $m^2$ pairwise differences must be distinct modulo $L$, since a collision gives equal-exposure nonempty proper cyclic blocks. Equality is achieved by giving each failure weight $m$, and the passes weights $1,\ldots,1,m^2-m+1$. This counts comparisons in one file. It does not charge $m^2$ forward calls for scalar judges, or promise access to all indexed reports from a single file.

In an ordinary scalar-score archive directly retain the top grade, or the ranked grade sequence for all budgets. The observable restricted to aggregate pair totals is an intentionally strong test of what those numbers can certify.

## 3. When should a lab spend more calls on the same question?

These comparisons apply to an evaluation designed in advance. Eligibility, generator mix and deployment target must be the same at every candidate budget. Take independent prompts with one candidate pool per prompt or an iid draw of a prompt with its generator according to a specified law. Repeated prompts in a fixed archive require sampling and inference by prompt group. Scores from the same candidates are shared across judges. Every variance below is for a prespecified **paired score contrast**, so it includes cross-judge covariance.

### A single pilot comparison that covers both direct and pair evaluation

Let $U_m$ be the contrast on one prompt. Two examples are suitable.

1. Draw $m$ distinct candidates uniformly from a list of length $N\ge m$, score each candidate once per judge, and average the deployment contrast over all size-$K$ subsets for fixed $K\le m$. This evaluates the specified best-of-$K$ target at cost $m$ scalar calls. It does not estimate best-of-$N$ if $K<N$.
2. Draw $m$ passes and $m$ failures independently and uniformly without replacement within each grade, then cross every pass with every failure using the stored scalar scores. This evaluates a pair target using $2m$ scalar calls. Increasing $m$ preserves that target.

Write $c=1$ or 2 for these examples. With total budget $B$ per judge assume $B/(cm)$ independent prompts is integral. The mean has variance $cF(m)/B$, where $F(m)=m\,\mathrm{Var}(U_m)$. For a pilot at size $m+1$ delete one candidate uniformly, or one per grade independently for the pair design. Write $J_m$ for the average squared change in $U$ over these deletions. The deleted estimate has law $U_m$ and its conditional mean is $U_{m+1}$ since each retained subset gets equal weight. Total variance gives

$$
\boxed{F(m+1)-F(m)=\mathrm{Var}(U_{m+1})-m\,\mathbb E[J_m].}
$$

Compare across-prompt sample variance at $m+1$ to $m$ times the average deletion variance on a separate pilot. The difference is unbiased under the stated prompt law. A positive value favors spending on more prompts and a negative value favors more candidates per prompt. A fixed per-prompt setup cost of $h$ units of $c$ calls changes $m$ to $m+h$ in the multiplier. If costs vary with tokens or reuse, compare actual budgets and report the distinction. No extra judge calls are needed to compute deletions on stored scalar scores. A joint judge needs the missing pair calls to form a grid. At fixed $K$ it needs a separately specified aggregation and cost for a list decision.

The objective in both examples is discretely convex, so a first nonnegative **population** increment locates a minimum. An estimated crossing on a small pilot can be wrong. For multiple contrasts, the maximum of the variance curves with fixed positive weights is convex by linear interpolation or the discrete midpoint inequality. Treat the pilot as part of the cost when comparing adaptive designs. Use the actual number of draws after rounding. Irregular rounding can change the optimum.

### Direct evaluation proof for finite candidate pools

This uses the [orthogonal decomposition of finite population statistics](https://doi.org/10.1214/aos/1009210694). We include a derivation to specify the coefficients. Fix a prompt with $N$ slots. The kernel on a $K$-subset is any symmetric function of that subset, for example the difference between grades returned by the two judges. Write $S_m$ for the first $m$ slots of a uniform random permutation.

For $s\ge1$ let $g_s(S_s)$ have mean zero conditional on $S_{s-1}$, and let $V_{m,s}$ be its average over $s$-subsets of $S_m$. Every kernel on $K$-subsets can be written as a constant plus a sum of such $V_{K,s}$. To see this, project on the kernel of the conditional expectation from level $K$ to level $K-1$. Its orthogonal complement is the range of the adjoint, which averages functions on all immediate subsets. Repeat at the lower level. Repeated averaging is uniform subset averaging. Consequently $U_m$ has the same expansion with $K$ replaced by $m$ in the first index.

For $m>s$, deleting a random item gives $\mathbb E[V_{m-1,s}\mid S_m]=V_{m,s}$. Conversely

$$
\mathbb E[V_{m,s}\mid S_{m-1}]
=\frac{m-s}{m}\frac{N-m+1-s}{N-m+1}\,V_{m-1,s}.
$$

Indeed, for any $(s-1)$-subset, its kernel sum over all possible single additions is zero. Summing over such subsets of $S_{m-1}$, the missing additions outside the sample sum to minus $s$ times the current sum of $s$-subset kernels. Include the old terms and divide by $\binom m s$. This proves the formula. For any lower-order component $t<s$, the product expectation at $m=s$ vanishes by conditioning on $S_{s-1}$ and the delete-one identity for $t$. The two identities propagate orthogonality to all larger $m$.

Taking cross moments of successive $V_{m,s}$ now gives the variance ratio equal to the displayed coefficient. Terms with $2s>N$ vanish. For $s=N$ the kernel has only one value. Otherwise a nonzero variance would make the next variance negative, since the first ratio has the sign of $N-2s$. For the remaining components telescoping gives

$$
\mathrm{Var}(V_{m,s}\mid\mathrm{prompt})=
\frac{\binom{N-m}{s}}{\binom{m}{s}\binom{N-s}{s}}\,
\mathrm{Var}(g_s(S_s)\mid\mathrm{prompt}).
$$

Binomials with insufficient upper argument are zero. After multiplication by $m$ the varying factor is proportional to $\binom{N-m}{s}/\binom{m-1}{s-1}$. The numerator is nonnegative decreasing and convex by Pascal's identity, and the reciprocal denominator has the same properties by the successive ratios $(m-s+1)/m$. Products of nonnegative decreasing convex sequences are convex by taking differences. The between-prompt term is linear in $m$. Averaging over the fixed prompt law proves the claim. For iid candidate draws the usual [Hoeffding decomposition](https://encyclopediaofmath.org/wiki/Hoeffding_decomposition) replaces the finite ratio by $1/\binom m s$, also giving convexity.

### Crossed pairs and the original rectangle interaction

On a fixed prompt write the contrast matrix as its mean $\mu$ plus centered row and column effects and a doubly centered residual. Let $P,Q,W$ be the respective three mean squares under a uniform pair, and $\tau^2=\mathrm{Var}(\mu)$ across prompts. Only $W$ survives the rectangle exchanges of the original ranking construction. Write $N_+,N_-\ge2$ for the grade counts and $b_\pm=1/(N_\pm-1)$, $a_\pm=1+b_\pm$. For sampling with replacement set $b_\pm=0$. The finite sample factors are $f_\pm=a_\pm/m-b_\pm$.

The conditional variance of the crossed estimator is $P f_++Q f_-+W f_+ f_-$. This follows by applying the simple-random-sample variance formula within each grade. The cross terms vanish by centering. For a matched sample with random assignment instead of crossing, replace $W f_+ f_-$ by $W[1+(m-1)b_+b_-]/m$. Two decisions with distinct row and column indices have residual covariance $W b_+ b_-$ by double centering. Adding between-prompt variation gives

$$
F_{\rm cross}(m)=mG+C+D/m,\quad
G=\tau^2-\mathbb E[P b_++Q b_- - W b_+ b_-],\quad
D=\mathbb E[W a_+a_-],
$$

where $C=\mathbb E[P a_++Q a_- - W(a_+ b_-+b_+ a_-)]$. In contrast $F_{\rm match}$ is linear with slope $G$. For crossing, increasing $m$ strictly improves precision exactly when $D>m(m+1)G$. For iid draws with replacement and positive $\tau^2$ the continuous optimum is $\sqrt{\mathbb E[W]/\tau^2}$ before clipping to the feasible domain. More generally $p$ passes and $n$ failures give cost times variance

$$
(p+n)\bigl(\tau^2+\mathbb E[P]/p+\mathbb E[Q]/n+\mathbb E[W]/(pn)\bigr)
$$

for iid draws. Holding $p/n$ fixed and optimizing the geometric mean shows $pn=\mathbb E[W]/\tau^2$ at any interior optimum. These predictions concern precision of a fixed pair target. Even perfect precision can favor a judge with low deployment utility.

## 4. When precision translates into a better decision

For a two-judge contest orient the contrast $X$ so that the better deployment model is positive. Write $\delta>0$ for its true deployment advantage. With $n$ independent selection prompts, expected regret is $\delta$ times the probability of selecting the other judge. For direct evaluation with $\mathbb E[X]=\delta$, variance $v>0$ and cost $c$ per prompt, the Gaussian approximation to this probability is $\Phi(-\delta\sqrt{B/(cv)})$. Under local alternatives $\delta=d/\sqrt B$, bounded observations and a positive limiting variance, this follows from the central limit theorem. For a biased proxy the sign and size of $\mathbb E[X]$ take the place of $\delta$ inside the probability only. With opposite sign, error tends to one.

For fixed positive mean, define $I(X)=-\log\inf_{t\ge0}\mathbb E[\exp(-tX)]$. Chernoff's bound gives error at most $\exp(-nI)$, counting ties as errors. With both signs present this gives the exact limiting exponential rate by Cramér's theorem. For several judges and a unique deployment winner, apply the contrast against every rival. If the winner also leads in the population metric and all contrasts have both signs, the slowest rate controls the overall wrong-winner exponent by the largest-event lower bound and union upper bound. Dependence between contrasts remains important at finite $n$. This is the standard [large deviations framework for selection](https://web.stanford.edu/~glynn/papers/2004/GJuneja04.pdf), applied to paired observations.

For a direct binary-grade difference with discordance $q=\Pr(|X|=1)$,

$$
I=-\log(1-q+\sqrt{q^2-\delta^2}).
$$

This follows by minimizing the three-point moment generating function. At equal margins a larger discordance makes the decision harder. For exact finite risk draw the number of discordant prompts as $\mathrm{Bin}(n,q)$. Conditional on that number $k$, wins are $\mathrm{Bin}(k,(1+\delta/q)/2)$ for $q>0$. Use the lower tail at $k/2$ with the chosen tie convention. This is a prospective comparator against margin-only and empirical resampling. A plug-in estimate can be unstable when the pilot sees few disagreements. A fixed population sampled without replacement requires a finite-population law.

**Averaging can hurt at small budgets.** Conditional averaging of the row contrast reduces $\mathbb E[e^{-tX}]$ by Jensen and improves or preserves the exponent if the mean is positive. It need not reduce the exact probability of choosing poorly. Consider two equiprobable prompt types, three passes numbered 0–2 and three failures 3–5. On type one the two descending orders are $(0,3,4,1,5,2)$ and $(3,0,1,4,2,5)$. The six matching gaps in wins are $(-1,1,-1,0,0,-1)$. On type two let every pass beat every failure for the first judge and the opposite hold for the second. The first judge always deploys correctly and has positive population pair advantage. On a single selection prompt with fair tie breaking, the random file gives regret $1/3$ and the conditional mean gives $1/2$. The mean removes a chance to escape the wrong recommendation on type one.

**Repeating joint calls.** If $r$ calls are conditionally iid given a prompt, setup costs vanish and the target is the same call average, spending those calls on independent prompts has at least as large a positive-mean exponent per call. For the conditional Laplace transform $g(t)$, a group of repeats has transform $\mathbb E[g(t)^r]\ge(\mathbb E[g(t)])^r$. This does not cover antithetic or mirrored pairs, changes in the estimand, finite prompt exhaustion or heterogeneous costs.

### Prespecified tests worth running

1. Hold deployment $K$ fixed. Choose a contrast on development data. Forecast the sign and size of the deletion criterion using a separate pilot. On unseen prompt groups compare the realized variance of the mean and regret against direct evaluation at $m=K$, a larger fixed $m$, full crossing, raw random pairs and conditional averaging at equal scoring cost. Count pilot calls. Include the case where the cheaper pair proxy wins through more prompts.
2. Predict two-judge risk from the pilot using the discordance model, margin-only prediction and direct prompt resampling. Use a fixed reference winner on independently graded prompts, report signed utility and two-sided grade changes separately, and quantify reference uncertainty. With multiple generators per prompt use joint prompt resampling and retain the model covariance.
3. For strict distinct balanced lists report local and pooled identification intervals, model-level observed direct accuracy, the score range across files and whether all deployment orders remain compatible. Include invalid cases and the retained fraction. Do not interpret the interval width as an estimated loss.

Pairwise accuracy and best-of-$K$ are established comparators. [Wen et al.](https://arxiv.org/html/2410.05584v5) already compare prompt and response budgets using rank correlation, [Gui et al.](https://arxiv.org/html/2610.34375v1) study tail calibration and budget caps, and [Viola](https://arxiv.org/html/2611.41627v1) derives sharp regret guarantees for evaluator summaries. The narrower contribution here concerns all indexed fixed-exposure reports jointly, indistinguishable deployment choices across judges, and a checkable decision about allocating calls at a fixed downstream target. A new empirical gain requires independent evidence.

## 5. Reproduction

Run the synthetic checks from the repository root.

~~~sh
OPENBLAS_NUM_THREADS=1 python3 -m rank2.theory_test -v
~~~

The tests enumerate strict **labeled** orders locally for several balanced and unequal panels through six candidates. They compare pooled equivalence classes for every pair of four-candidate rows without assuming rotational equivalence. They check integer exposure schedules and probe requirements with two candidates per grade, both signs in a one-sided additive change, every local balanced grade string through eight candidates, attainable witnesses, budget-specific dynamic programming against enumeration, the optional NumPy implementation, the counterexample, and finite-sample allocation identities with rational arithmetic.

~~~python
from rank2.rotation import bounds, curve_bounds, witness
rows = [[1, 0, 0, 1], [0, 1, 1, 0]]
print(bounds(rows))                  # counts, not proportions
print(witness(rows, [0, 0]))         # left-rotation lengths
print(curve_bounds(rows, 3))         # exact numerator bounds and denominator
~~~

The API consumes grades already sorted by a strict scalar order. Carry the same cuts to the corresponding labeled response lists when checking a witness. A different latent order is a mathematical possibility under the restricted observables. It is not an assertion that the original model scores actually changed.
