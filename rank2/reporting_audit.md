# Adversarial audit of [the reporting game](reporting_game.md)

The scalar and indexed minimax formulas hold as stated for fixed budgets, exact indexed totals and the specified strict balanced experiment. The most consequential extensions are an exact decision loss with several judges and a matching adaptive lower bound after all indexed reports. All examples below are synthetic.

## Scope that matters

* Keep the full independent row assignment family, equal exposures, fixed identities, free strict orders and common stratum. Equality of indexed totals then identifies each circular word. Conversely rotating the **labeled** ranking changes every assignment by a row constant. That constant is its change in mean assignment. As the grade counts are fixed, the only pooled cancellation needed is $w_2d=0$. For balanced strict lists, file mean accuracy $q$ gives $F_2=[\binom P2+P^2 q]/\binom T2$.
* For literal nearest rounding the central cell must contain the claimed open tolerance interval on **each** rounded coordinate. Use $1/20000$ in probability units for two-decimal percentages. Common rational contraction handles every half-step convention and preserves exact answers. Grid alignment is substantive. With $T=2$, exact $F_1$, and $F_2$ rounded to 0 or 1 at threshold $1/2$, the interval-noise formula at tolerance $1/2$ gives radius $1/2$. The actual rounding radius is $1/4$ because each bin has width $1/2$, attainable in the limit at $F_1=1/2$.
* The supremum allows unbounded finite populations. A known small prompt count, a fixed empirical grade composition, common duplicate constraints or known score relationships across judges can improve the radius. The table-only box requires freedom to vary the grade composition, or balanced rows for the central lower bound with even $T$. A single complete grid with no repetitions allowed reveals no rectangle contrasts.
* With half-credit ties the strict lower bound survives. The strict upper-bound proof can fail, as shown below. A fixed tie priority shared across every comparison and deployment is equivalent to a strict ranking.

## Exact decision loss with multiple judges

Suppose $J\ge2$ judges have arbitrary independent permissible score arrays on the same balanced labeled slots. Each judge has the same fixed report design including **all** indexed totals. Write $B=B_k^{\rm files}(S)$, or use $B_k(S)$ in the table-only experiment. The loss is the best judge's true $F_k$ minus the selected judge's $F_k$. Then

$$
\inf_{\text{deterministic choice}}\sup \mathrm{loss}=2B,\qquad
\inf_{\text{mixed choice}}\sup E[\mathrm{loss}]=2B(1-1/J).
$$

**Proof.** The minimax construction supplies a common transcript attaining low and high values separated by arbitrarily close to $2B$. Copy it across judges, independently selecting either array on identical slots. Place the high value on a judge of least selection probability and the low value on everyone else. The observations are unchanged. This proves both lower bounds, including selection by a deterministic tie rule.

For the deterministic upper bound take a maximizer of the estimated centers $c_j$, each within $B$. For $B>0$ let $p_j=(c_j-\tau)_+/(2B)$ with $\tau$ chosen so $\sum p_j=1$. Against true winner $i$ expected loss is at most
$$
c_i-\sum_j p_j c_j+2B(1-p_i)
\le \tau-\sum_j p_j c_j+2B
=2B(1-\sum_j p_j^2).
$$
This is at most the claimed value. If $B=0$ take an exact maximizer.

This also gives the exact worst budget's expected regret for a rule that chooses a judge separately at each $k$ from the same fixed reports. Replace $B$ by $\max_k B_k$. The order is $\max_k E$, with no assertion on $E\max_k$. A single judge committed for all unknown budgets is another problem.

**Observed reports.** For each judge bound the compatible utility by $[l_i,u_i]$. A robust choice minimizes $\max_i[(1-p_i)u_i-\sum_{j\ne i}p_jl_j]$ over the simplex, a small linear program. This is exact with tight extrema because each judge's compatible array can be varied separately. It remains safe with conservative intervals. A reported winner is certified when its lower endpoint exceeds all competitors' upper endpoints.

## Adaptivity after seeing the indexed reports

Let $C$ denote an orbit of balanced words under rotation, $\lambda_C$ its observed frequency, and set
$$
D_C=\operatorname{conv}\{a-b:a,b\in C\},\qquad
D_\lambda=\sum_C\lambda_C D_C
$$
using a Minkowski sum. Define $B_{\lambda,k}(S)$ by replacing $D$ in the files formula by $D_\lambda$. Its support function is the frequency-weighted **mean** of the within-circle residual ranges. This immediately gives a potentially smaller computable upper bound on each actual report.

With exact $1,2$ free and at most $m$ further deterministic queries, the minimax sup-norm radius after the complete files is exactly
$$
\sup_{\lambda\ \mathrm{rational}}\ 
\min_{\substack{S\supseteq\{1,2\}\\|S|\le m+2}}
\max_k B_{\lambda,k}(S).
$$

**Upper bound.** Read $\lambda$ from the files, choose the minimizing set, then apply the residual-midpoint rule. Every compatible profile difference lies in $D_\lambda$.

**Lower bound.** Fix rational $\lambda$. Since $D_{1-C}=D_C$, replace the frequencies by their average with the complemented frequencies, preserving $D_\lambda$. For each orbit put paired rows with labeled reference words $u,1-u$ on the panel. The frequencies now match the symmetrized law. Show the algorithm all files of this reference panel and answer each additional query with $1/2$.

For each possible final set $S$ choose its worst $k$ and a feasible rational near-optimizer $d=\sum_C\lambda_C d_C$. Decompose each $d_C$ into rational mixtures of $a-b$ in that orbit. For each pair of reference rows assigned to $a-b$, use the two worlds
$$
(a,\,1-b)\qquad\text{and}\qquad (b,\,1-a).
$$
Each row is obtained by rotating its own reference ranking with labels attached. The mean profiles are $\mathbf1/2\pm d/2$. Because $w_2d=0$, both worlds agree with **the same reference panel** on every indexed file. Contract $d$ rationally for rounding, using zero within every $D_C$. Clear denominators across the finitely many sets $S$ before announcing the panel size. Every branch needed for the central transcript is now possible on the same labeled reference panel. This proves sharpness over arbitrary finite sizes. The order of sup and min matters. The bound need not coincide with the best globally fixed budget set.

Consequently additional adaptation to the table entries cannot improve worst-case accuracy beyond choosing a set from the observed orbit frequencies. For table-only queries the identical central path yields $\min_S\max_k B_k(S)$ outright.

**Two judges, one shared adaptive budget set.** The exact factors 2 for deterministic choice and 1 for mixed choice carry over even if their initially observed files differ. Use $\bar\lambda=(\lambda_1+\lambda_2)/2$ to choose the minimizing set. Averaging feasible differences proves
$$
H_k=B_{\lambda_1,k}(S)+B_{\lambda_2,k}(S)\le2B_{\bar\lambda,k}(S).
$$
The estimated gap $g=c_1-c_2$ has error at most $H_k$. Choosing by its sign costs at most $H_k$. For $H_k>0$ choose judge one with probability $(1+g/H_k)/2$ clipped to $[0,1]$. This costs at most $H_k/2$ in expectation by checking the gap endpoints. Lower bounds use the same central reference panel twice and choose opposite endpoints at the worst budget. Hence the exact adaptive **curve** radius above is precisely the worst budget's randomized selection cost for two judges. Queries themselves remain deterministic.

For $J>2$ differing frequency vectors, the single-judge adaptive radius times the decision factors is still a lower bound. A safe upper bound uses $\sup_{\lambda_1,\ldots,\lambda_J}\min_S \max_{j,k}B_{\lambda_j,k}(S)$ times those factors. With a single designated target $k$ and separate query allowances per judge, independent designs give exact equality.

## What the factor of two buys

**A slight universal improvement.** In the averaging argument omit the zero shift. Then $d=Tz/(T-1)\in D$, and the report constraints still hold. Thus
$$
\frac{T}{2(T-1)} B_k(S)\le B_k^{\rm files}(S)\le B_k(S).
$$
This permits a reduction by a factor at most $2-2/T$. A larger claim about sharpness specifically for best-of-$k$ weights needs further proof.

**No gain at $S=\{1,2\}$.** All $w_k$ are discretely convex. For $T\ge4$ write $m=\lfloor T/4\rfloor$. Make $d$ symmetric by putting $+1$ on the outer $m$ coordinates at each end, $-1$ on the middle $2m$, and zero at the two intervening positions if $T=4m+2$. Then $w_1d=w_2d=0$, and a half turn sends $d$ to $-d$. Subtract the affine chord of $w_k$ at one-based indices $m+1,T-m$. The residual is nonnegative on the outside and nonpositive inside, so $d$ attains the table dual optimum in difference units. Also $d=(I-R_{T/2})(\mathbf1/2+d/2)\in D$. The two radii coincide.

**Strict gain at six slots.** For $S=\{1,2,3\}$ with only $F_3$ uncertain by $e$, target $k=4$, and $0\le e\le3/80$,
$$
B_4=1/10+(16/9)e,\qquad B_4^{\rm files}=1/15+2e.
$$
Table dual coefficients on $(2,3)$ are $(-2/3,16/9)$. The matching difference is $(4,-5,-5,5,5,-4)/5+e(16,0,0,-40,0,24)/3$. For files use $(-7/6,2)$, giving support $2/15$. Pair the words 100110 and 010110 each with its own left rotation by two, mixing their differences with weights $1/2+10e,1/2-10e$. The centered twins handle literal rounding by contraction. At $e=0$ the file family cuts worst error by one third.

**Sharp for a broader class.** The factor two is asymptotically sharp for arbitrary nonnegative normalized rank weights. Take $T$ divisible by four and a balanced palindromic sign vector $s$ whose maximum Hamming distance to a rotation is $T/2+O(\sqrt{T\log T})$ or less. Such signs exist. Reflect $T/2$ independent fair signs. Each distance has expectation at most $T/2$ and changing one sign affects at most four indicators. Bounded differences and a union bound at $4\sqrt{T\log T}$ give failure probability at most $T^{-3}$, smaller than the probability of exact balance, at least $1/(T/2+1)$. For target $v=(\mathbf1+s)/T$, $S=\{1,2\}$ gives table radius $1/2$ by the two profiles $(\mathbf1\pm s)/2$. Both have equal first moments by symmetry. The file radius is at most $h_D(v)/2$, where $h_D(v)$ equals the maximum rotation distance divided by $T$. These weights can be highly irregular. I would prioritize the decision theorem and six-slot example for the main paper.

## Half-credit ties need a larger set

Use six slots, first three labels passing. Repeat row A three times and row B twice.

| Row | World A | World B |
|---|---|---|
| A | Strict grade order 110001 | Its labeled left rotation by three |
| B | Scores $(3,1,1,3,2,2)$ | Scores $(2,3,3,3,1,1)$ |

For every matching the changes in average pair credit are $+1/3,-1/2$, cancelling in the pool. For $v=(-2,-1,-3,-2,-1,0)$ the pooled difference in the rank-linear functional is $16/5$ while $h_D(v)=3$. Thus even after exact $F_2$ matching the weak-order difference can lie outside $D$. This counterexample is to the feasible-set proof. It does not establish a larger radius for a particular $w_k$.

An exact finite replacement is the convex hull of all differences of weak-order tie-averaged profiles whose labeled pair-credit matrices agree after double centering. Zero interaction difference is equivalent to constant change across assignments with the full rectangle family. Complementing exchanges pass and fail and sends the credit matrix to $\mathbf1-W^\top$, preserving the condition. The same pooled cancellation and twin proof therefore give the sharp half-credit radius with this enlarged set. The small strict-order extended formulation does not follow.

## Check

`python3 -B -m unittest rank2.test_reporting_audit -v` uses exact fractions for the six-slot examples, tests the two-budget chord through $T=22$, and checks randomized decisions at interval corners.
