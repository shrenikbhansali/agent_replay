# How much does monotonicity buy?

A monotone **mean** rank profile can leave a one-third gap in full-list accuracy even with every indexed balanced matching total. A second phenomenon concerns sensitivity to the assumption itself. At 64 ranks, a single one-point upward step can expand an otherwise point-identified upper endpoint by 15.5 percentage points. These results concern different moment pairs.

## Information and assumptions

Rank the same number $T$ of candidates per prompt in descending judge order. Use a fixed strict tie order or average uniformly over tied slots. Write $x_i$ for the mean grade at rank $i$, with a common prompt weighting throughout. A uniform size-$K$ subset without replacement has accuracy

$$
 F_K=w_K x,\qquad w_{Ki}=\binom{T-i}{K-1}/\binom{T}{K}.
$$

The highest selected rank is $i$ exactly when the other $K-1$ slots are below it. In particular $F_T=x_1$. This formula averages over subset draws within each pool. Extrapolating to another generator, a different prompt population, or fresh pools requires separate assumptions.

Measure departures from nonincreasing mean grades by
$V(x)=\sum_{i<T}(x_{i+1}-x_i)_+$ in probability units. Our class is $[0,1]^T$ intersected with $V(x)\le b$ and specified intervals $l_s\le F_s\le u_s$. Thus $b=0$ gives monotonicity, $b=.01$ allows one upward point in total, and $b\ge\lfloor T/2\rfloor$ is unrestricted. A cap on each individual step or on the average variation of individual prompts describes a different class.

A sufficient population assumption for monotonicity is that conditional on the prompt and **all** scores, expected grades respect the score order. For instance this holds if those conditional means are a nondecreasing function of the candidate's own score within each prompt. Averaging then preserves the order. Pooled calibration is insufficient. In eight two-slot prompts take two scored $(.75,.25)$ with grades $(0,1)$, three scored $(.75,.75)$ with grades $(1,1)$ and three scored $(.25,.25)$ with grades $(0,0)$. Every score is calibrated, yet $x=(3/8,5/8)$. Neither a good pair score nor increasing deployment accuracies suffice. The word $1010$ gives accuracies $(1/2,2/3,3/4,1)$ and $V=1$.

The bounds are sharp for the stated mean-profile class. Every profile with sum $P$ an integer is realizable by a mixture of strict binary rankings each with exactly $P$ successes. The vertices of $[0,1]^T\cap\{\sum_i x_i=P\}$ are binary since two fractional coordinates can be perturbed in opposite directions and a single fractional coordinate is impossible. Rational mixtures can be realized by replication. Specifying a fixed prompt count, per-prompt heterogeneous success counts, tie patterns, or the full indexed comparison archive can add restrictions. For instance, if prompt $r$ has $P_r$ successes then the sum on any $j$ ranks cannot exceed the prompt average of $\min(j,P_r)$. Unless explicitly stated, our LP uses only the reported $F_s$ intervals and the mean shape restriction.

## Exact monotone envelope from two reports

**Theorem.** Given exact $F_1,F_2$ and monotonicity, a single profile simultaneously attains the lower endpoints at every budget. Another profile simultaneously attains all the upper endpoints. Both have at most three cutoff atoms.

For $x_0=1,x_{T+1}=0$ set $\pi_l=x_l-x_{l+1}$, $0\le l\le T$. The $\pi_l$ sum to one. Under monotonicity they are the law of a latent cutoff $L$ with $x_i=\Pr(L\ge i)$. This represents the **mean profile** even when individual prompts have errors near the top. Put
$$
 U_K(l)=1-\binom{T-l}{K}/\binom{T}{K},\qquad F_K=\sum_l\pi_l U_K(l).
$$
The telescoping identity follows from $U_K(i)-U_K(i-1)=w_{Ki}$. For all $x$, including those with signed $\pi$, the first two cutoff moments are
$$
 m=TF_1,\qquad z=(2T-1)m-T(T-1)F_2=\sum_{i=1}^T(2i-1)x_i.
$$

For $0\le m\le T$, feasibility is equivalent to
$(2a+1)m-a(a+1)\le z\le Tm$ with $a=\lfloor m\rfloor$. Necessity follows from $(L-a)(L-a-1)\ge0$ on integers and $L^2\le TL$. For sufficiency, if $m=0$ take the point mass at zero. Otherwise define $h=\max(1,\lceil z/m\rceil-1)$, so $1\le h<T$. The lower law is

$$
 p_h=((h+1)m-z)/h,\qquad
 p_{h+1}=(z-hm)/(h+1),\qquad
 p_0=1-p_h-p_{h+1}.
$$

The first two entries are nonnegative by construction. The last is nonnegative because $z\ge(2h+1)m-h(h+1)$, with the tightest integer bound at $a$. The law gives precisely the required moments. For the upper law apply the same recipe to $T-m,T^2-2Tm+z$ and reflect each atom $l\mapsto T-l$.

To prove optimality, $\Delta^3 U_K(l)=\binom{T-l-3}{K-3}/\binom{T}{K}\ge0$ for $K\ge3$ and $0\le l\le T-3$. At $K=1,2$ the third differences vanish. The quadratic $q$ interpolating $U_K$ at $0,h,h+1$ lies below $U_K$ at every integer. Indeed the interpolation residual at a new integer $y$ equals $y(y-h)(y-h-1)$ times the third divided difference on the four nodes. Arbitrary third divided differences are nonnegative here. If the nodes $a<b<c<d$ have a missing interior integer $v$, the divided difference is the average of those on $(a,b,c,v)$ and $(v,b,c,d)$ with weights $(v-a)/(d-a)$ and $(d-v)/(d-a)$, respectively. This identity follows by subtracting the two second divided differences sharing $b,c$. Both new spans are smaller, and consecutive nodes give $\Delta^3/6$. Thus integration of $q$ gives the common lower bound, attained on its interpolation nodes. Apply the argument to $-U_K(T-l)$ for the upper bound. When $T=2$ the two given moments already fix the profile.

In particular, for $m>0$ the sharp full-list endpoints are
$$
 \frac{(2h+1)m-z}{h(h+1)},\qquad
 \min\left(1,\frac{(T+1)m-z}{T}\right).
$$
The first is $1-p_0$. For the second, when $0<m<T$ and $z\le(T+1)m-T$ the reflected moment ratio is at most $T-1$, so the upper law assigns no mass at zero. If $z>(T+1)m-T$, the reflected ratio exceeds $T-1$, giving upper support contained in $0,1,T$ where $U_T(l)=l(T+1-l)/T$. At $m=0$ both endpoints are zero and at $m=T$ both are one.

### Sharp witness with every indexed matching total

Let $T=4d$, $d\ge1$. Each digit below denotes $d$ distinct slots of that grade, with strict scores. Three equally weighted prompts have descending grade words

| World | Prompt 1 | Prompt 2 | Prompt 3 |
|---|---|---|---|
| A | 1100 | 1010 | 1001 |
| B | 1100 | 1010 | 0110 |

Keep candidate identities fixed by moving the first two blocks of the last prompt to its end, preserving internal order. For any perfect matching of positives to negatives the number of wins lost equals the number gained. Each equals $d$ minus the number of matched edges internal to the moved prefix. Thus every indexed matching total agrees, even per prompt. The identities of the winning pairs can change.

Both mean profiles are nonincreasing. In blocks they are $(1,1/3,1/3,1/3)$ and $(2/3,2/3,2/3,0)$. Both have $F_1=1/2$ and mean within-prompt AUC $3/4$, hence $F_2=[\binom{2d}{2}+3d^2]/\binom{4d}{2}$. This AUC conversion uses the common grade counts. The cutoff laws are respectively masses $(2/3,1/3)$ at $(d,T)$ and $(1/3,2/3)$ at $(0,3d)$. They are exactly the two extremizers above. Even the stronger indexed matching information therefore leaves the entire **endpoint gap** at every budget for this instance, with no assertion of interval filling for discrete matching data. For $K\ge3$ the gap is

$$
 \frac13-\frac{2\{\binom{3d}{K}-\binom{d}{K}\}}{3\binom{4d}{K}}>0
$$

since $\binom{3d}{K}/\binom{4d}{K}\le (3/4)^K<1/2$. At $T$ the gap is exactly $1/3$. The sharpness statement is conditional on these moments.

Strictly decreasing mean grades can approximate the same gap. Mix both worlds with a common rational fraction $\eta>0$ of additional balanced prompts whose mean profile is $1/2+3T(T+1-2i)/[8(T^2-1)]$. This profile lies inside the cube, has the same two moments by summation, and is realizable by the fixed-count argument above. Identical added rankings preserve all indexed agreements. The gap is multiplied by $1-\eta$.

## A sharp sensitivity calculation

The signed cutoff masses obey $\sum_l(-\pi_l)_+=V(x)$. For the full-list indicator $U_T$ use two polynomials
$$
 q_-(l)=U_2(l),\qquad q_+(l)=l(T+1-l)/T.
$$
For $l\ge1$ the residuals $U_T-q_-$ and $q_+-U_T$ are respectively $\binom{T-l}{2}/\binom{T}{2}$ and $(l-1)(T-l)/T$. Both vanish at zero. Bounding their integrals under the signed masses yields

$$
 F_2-b(T-2)/T\le F_T\le
 (T-1)F_2-(T-2)F_1+b C_T,\qquad
 C_T=\lfloor(T-1)^2/4\rfloor/T.
$$

These inequalities apply to any two reports, with endpoints also clipped to $[0,1]$. The constants are sharp. For $T\ge6$, $F_1=F_2=1/2$ and every $b\ge0$, **both clipped endpoints are attained**. Write $p=1/2$, $c=(T-2)/T$. For the lower endpoint take $v=\min(b,p/c)$ and set the first and last ranks to $p-cv$ and all middle ranks to $p+2v/T$. For the upper endpoint put $l=\lfloor(T+1)/2\rfloor$, $a=l(l-1)/[T(T-1)]$ and $v=\min(b,p/C_T)$. Use

$$
 x_1=p+C_Tv,\quad x_{2:l}=p-(1-a)v,\quad x_{l+1:T}=p+av.
$$

There is one upward step of size $v$ in each construction when $v>0$. The vectors are in the cube since $C_T\ge1$ and $T\ge6$. Direct substitution gives both required moments. For example the upper perturbation in cutoff masses divided by $v$ is $-C_T\delta_0+(1-a+C_T)\delta_1-\delta_l+a\delta_T$, with zero moments of orders zero, one and two. The profiles admit fixed-count realizations for even $T$.

At $T=64$, exact chance-level reports and $b=0$ identify $F_T=1/2$. At $b=.01$ the interval is $[.4903125,.655]$ and $b=1/31$ already permits $F_T=1$. This is a worst-case sensitivity example. It does not predict the average size of empirical intervals at other moments.

### Local slope at general monotone-compatible moments

For the lower quadratic $q$ above define $D=U_K-q$ and $C=\max_{1\le j<h}D(j)$, using zero for an empty set. The exact monotone lower endpoint decreases by **at most** $bC$. Indeed $D\ge0$ and is nondecreasing from $h$ onward. Its second difference at $h-1$ equals $D(h-1)\ge0$, third differences are nonnegative, and $D(h+1)=D(h)=0$. Therefore $\sum_{l>h+1}\pi_lD(l)=\sum_{l>h+1}x_l[D(l)-D(l-1)]\ge0$. Only interior negative masses can decrease the integral.

For $z$ strictly above its feasible minimum this bound is attained for sufficiently small $b$. The case $C=0$ needs no change. Otherwise take an interior maximizer $j$ and let $\lambda_s(j)$ be the quadratic Lagrange evaluation weights on $s\in\{0,h,h+1\}$. Add $b(\sum_s\lambda_s(j)\delta_s-\delta_j)$ to the lower law. The first three moments including total mass stay fixed. Both $p_0,p_{h+1}$ are positive by the knot convention, and $\lambda_h(j)>0$. Thus only the new atom is negative, all affected profile entries are initially strictly between zero and one, and small $b$ is feasible. The objective falls by exactly $bD(j)$. Reflection and negation give the corresponding upper slope. At the minimum possible $z$ the packed leading profile is uniquely determined even over the whole cube by strict rank ordering of the $F_2$ weights.

## Exact LP for arbitrary report intervals

The two-report formulas and the interval LP are independent calculations. The LP covers arbitrary subsets of budgets, exact or interval-valued.

For $x\in[0,1]^T$, draw a single uniform threshold $Z$ and form the binary word $w_i=1\{x_i\ge Z\}$. Then $Ew=x$ and $E V(w)=V(x)$ by measuring each adjacent threshold interval. Conversely any mixture of words satisfies $V(Ew)\le E V(w)$ by convexity. Thus a mixture LP with a constraint on expected binary rises describes the exact mean class. At cap zero only prefix words are needed. This coupling is a mathematical representation and need not match the observed per-prompt words.

The solver uses a rational revised simplex with $1+2|S|$ equations plus one when a positive variation cap is below the unrestricted maximum. The constraints are total mass, two slacked inequalities per report, and the optional cap. For numerical economy each report row is multiplied by $\binom{T}{s}$. Phase one maximizes minus the sum of artificial lower-bound deficits. At objective zero a remaining zero-valued basic artificial variable can be replaced by its opposite slack. Subsequent objectives maximize $\pm F_K$ or $-E V(w)$. To price the exponentially many candidate columns, maximize $r\cdot w-\lambda V(w)$ with a two-state dynamic program. With previous prefix maxima $A,B$ ending in zero and one, the next values are $\max(A,B)$ and $r_i+\max(A-\lambda,B)$. Pricing costs $O(T)$ after forming the residual. The basis update uses integer determinant scaling and lexicographic ratio tests for degeneracies. No worst-case polynomial pivot count is assumed.

**Independent verification.** For any signed report coefficients $a$ write $H(a)=\sum_s\max(a_s l_s,a_s u_s)$. Let $r=\sigma w_K-\sum_s a_s w_s$, $\sigma=\pm1$. For $\lambda\ge0$,

$$
 \sigma F_K\le H(a)+\lambda b+
 \sup_{x\in[0,1]^T}\{r\cdot x-\lambda V(x)\}.
$$

With no cap set $\lambda=0$ and drop the cap term. For monotonicity restrict the supremum to monotone profiles. For the diagnostic objective $-V$ use target vector zero, omit the cap term and take the variation charge one. For infeasibility use target vector zero with the selected cap. A strictly negative upper bound on zero proves incompatibility. Dividing its magnitude by $\sum_s|a_s|$ gives a lower bound on the common amount by which all report intervals would need to be widened.

The verifier evaluates the residual bound by transferring positive coefficients backward. Starting with $h_T=0$, for $i=T,\ldots,2$ set $h_{i-1}=\min(\lambda,(r_i+h_i)_+)$, omitting the minimum for monotonicity. Take $h_0=0$ and sum $(r_i+h_i-h_{i-1})_+$ over $i$. This is an upper bound by telescoping each $h_{i-1}(x_i-x_{i-1})\le\lambda(x_i-x_{i-1})_+$. Equivalently, maximizing $(r_i+h_i)x_i-\lambda(x_i-x_{i-1})_+$ over $x_i\in[0,1]$ leaves that positive-part constant plus $h_{i-1}x_{i-1}$. Thus elimination is exact. Each reported endpoint must match the independently computed rational bound **and** an explicit feasible rational profile. Convexity fills each one-dimensional interval. Different targets may use different extremizers except where jointly attainable endpoints were established above.

## Independent full-list calculation for two exact reports

The function `full_list` intersects $O(T)$ affine inequalities in $u=x_1$. Put $n=T-1$, $r=m-u$, $d=\min(1,b)$ with $d=1$ if unrestricted, and $q=\min(1,u+d)$. The tail $y_j=x_{j+1}$ must have sum $r$ and lie in $[0,q]^n$. Require $0\le u\le1$ and $0\le r\le nq$. At each candidate $u$, $z=u+\sum_{j=1}^n(2j+1)y_j$ ranges over an interval by convexity.

The minimum packs $q$ into the earliest slots and at most one remainder. This respects the variation cap, and gives
$$
 z_{\min}=u+\max_{0\le h\le n}\{(2h+3)r-h(h+1)q\}.
$$
Indeed the maximizing integer is a packed slot count, as follows by consecutive differences. This also covers $q=r=0$.

At the maximum the tail is nondecreasing. Averaging an adjacent inversion strictly increases $z$ while preserving the sum and weakly decreasing $V$. For such a tail the cap is equivalent to $y_n\le q$ and $y_n-y_1\le d$. A step of size $\delta_h$ on the last $h$ tail slots adds $h(n-h)\delta_h$ to $z-u-(n+2)r$. Initially take $1\le h<n$ with $\delta_h=y_{n-h+1}-y_{n-h}$. The resources obey

$$
 \sum_h\delta_h\le d,\qquad \sum_h h\delta_h\le r,\qquad
 \sum_h(n-h)\delta_h\le nq-r.
$$

Conversely these constraints suffice by choosing the constant base $(r-\sum h\delta_h)/n$. We can pad the total step size to $d$ using zero-payoff steps at $h=0,n$, since the two residual resources sum to at least $n(d-\sum\delta_h)$. A step at $n$ just augments the constant base and one at zero changes nothing. For $d>0$ the normalized step sizes are now a law on $0,\ldots,n$ with mean between $n-(nq-r)/d$ and $r/d$, also restricted to $[0,n]$. At a fixed mean the maximum expected $h(n-h)$ is its concave piecewise linear interpolation, attained at adjacent integers. Choose the feasible mean nearest $n/2$. By symmetry the interpolant has slopes $n-2j-1$ and intercepts $j(j+1)$ on its rising half, giving

$$
 z_{\max}=u+(n+2)r+
 \min\left\{
 d\lfloor n^2/4\rfloor,
 \min_{0\le j<n/2}\left[dj(j+1)+(n-2j-1)\min(r,nq-r)\right]
 \right\}.
$$

For $d=0$ the tail is constant at the maximum and the formula still holds. Requiring $z_{\min}\le z\le z_{\max}$ is a collection of affine inequalities after expanding both choices of $q$. This proves the calculation. In particular $b=1$ exhausts full-list ambiguity from the two exact reports. The conclusion need not hold for additional reports.

## Use and interpretation

Run `python3 -B -m unittest rank2.test_shape -v` from the repository root. All tests use synthetic inputs. Only the standard library is needed.

```python
from fractions import Fraction as Q
from rank2.shape import diagnose, intervals, verify, verify_diagnosis
from rank2.shape import monotone_moments, full_list

span = {1: (Q(1, 2),)*2, 2: (Q(1, 2),)*2}
d = diagnose(64, span)
minimum = verify_diagnosis(64, span, d)
proof = intervals(64, span, cap=Q(1, 100), targets=[8, 32, 64])
bounds = verify(64, span, Q(1, 100), proof)
assert bounds[64] == full_list(64, '1/2', '1/2', '1/100')
assert monotone_moments(64, '.5', '.5')[64] == (Q(1, 2),)*2
```

- `span` uses the same integer-budget mapping as `reader.cells`. Endpoints are intersected with $[0,1]$ and empty individual cells are rejected. Use exact fractions for exact reports. Floats are interpreted by their decimal strings. Rounded displays use closed cells, which include boundary ties potentially excluded by a specific rounding convention.
- `intervals` returns JSON-safe certificates. By default it evaluates $2,\ldots,T$. An explicit list can include budget one. `verify` checks the target list embedded in the proof and returns a dictionary of rational endpoints, or an empty dictionary on certified infeasibility. Check the returned keys against the intended targets. `status` is `feasible` or `infeasible`. Infeasible reports include `relaxation_lower`.
- `verify_diagnosis` returns the minimum compatible $V$ or `None` if even the cube is infeasible. A zero minimum says the disclosed moments **permit** monotonicity. It does not establish monotonicity of the undisclosed profile. Measure the observed profile directly with `variation` when available. Report omitted-budget misses or incompatible caps explicitly.
- Exact archive reconstruction and statistical uncertainty answer separate questions. If simultaneous report bands cover all population $F_s$ and the chosen population cap is valid, every target lies in its identified interval on that same coverage event. This implication supplies no guarantee that the bootstrap attains its nominal coverage. Account for rounding, shared prompts, and the intended family of judges and budgets. For population inference $F_1$ also needs uncertainty unless known by design. Choosing $b$ to fit the observed moments does not provide a population guarantee. A prespecified sensitivity grid and a separate diagnosis preserve this distinction.
- An LP over simultaneous rectangular bands uses only their marginal bounds. Correlation structure can make such bands conservative. Pairwise winner claims from disjoint intervals are sufficient. Overlap can reflect lost joint information. The sharpness proofs above concern the specified class of a single mean profile.
