# Proofs for small-menu admission

Notation and equation numbers refer to [the main note](admission.md). Throughout \(1\le k<m,\ s=k/m\), and unspecified constants are numerical. The exact width weights count the best of a uniform subset without replacement. The proofs do not pass through an infinite-population sampling approximation.

## A. Marginal gains and (5)

Let \(a=1-s,\ q=m-k\). By (4) we are free to choose any rank grades \(y\) with \(f_1=0\) at the optimum, and need nonnegative increments to size \(k\).

### Small tested fraction

The upper bound \(L^\uparrow\le1-s\) always applies. For \(s\le1/8\) the converse \(L^\uparrow\ge1-4s\) suffices. The case \(k=1\) is immediate. Otherwise put
\[
R=\lfloor1/s\rfloor,\qquad
A=\frac1R\frac{\binom{m-1}{k-1}}{\binom{m-R}{k-1}} .
\]
The reciprocal binomial ratio is at least \((1-1/k)^{k-1}\ge1/e\), since \((R-1)/(m-k+1)\le 1/k\). In particular \(A\le es/(1-s)<1\). Set \(y_1=0,\ y_2=\cdots=y_R=1,\ y_{r>R}=1-A,\ b=w_1y\). Then
\[
w_t y=1-t/m-A\frac{\binom{m-R}t}{\binom mt},\qquad
m(f_t-f_{t-1})=-1+AR\,\frac{\binom{m-R}{t-1}}{\binom{m-1}{t-1}}\ge0\quad(2\le t\le k).
\]
The loss is \(b=1-1/m-A(1-R/m)\). Since \(k\ge2\) and \(s\le1/8\), \(1/m\le s/2\), \(A\le(8e/7)s\). Hence \(b\ge1-4s\ge e^{-8s}\).

### Upper bound near full width

For integer \(x\in[0,M]\), \(M=\lfloor m/4\rfloor\), define
\[
h_x=m(f_{m-x}-f_{m-x-1}).
\]
We can take \(m\ge8\). Write \((x)_j=x(x-1)\cdots(x-j+1)\). By (3),
\[
h_x=\sum_{j=0}^{m-1}y_{j+1}
\left(\frac{(x)_j}{(m-1)_j}
-\frac{(m-x-1)j(x)_{j-1}}{(m-1)_j}\right),
\]
omitting the second term at \(j=0\). When the second term is nonzero \(j-1\le x\), so \(m-x-1\le m-j\). The absolute summands are bounded by \(3^{-j}+j3^{1-j}\) on the integer grid. Truncating at degree \(d\) gives a polynomial \(P\) with \(|h_x-P(x)|\le C2^{-d}\). For \(x\ge q\) in the grid \(h_x\ge0\) by the promise.

**Grid fact.** If \(1\le q\le M\), a degree-\(d\) polynomial \(U\) nonnegative at the integers \(q,\ldots,M\) has \(\sum_{x=0}^M U(x)\ge0\) whenever \(d^2\le M/(32q)\).

*Proof.* Constants are immediate. Write \(H=\sup_{[0,M]}|U|\). The derivative is bounded by \(4d^2H/M\). To see this, at the right endpoint of \([-1,1]\) interpolate at the nodes \(\cos(j\pi/d)\), \(0\le j\le d\). The Lagrange basis derivatives there have signs \((-1)^j\) by their product formulas. Their absolute sum is \(T'_d(1)=d^2\), where \(T_d(\cos v)=\cos(dv)\). Reflect for the other endpoint, then take a subinterval of length at least \(M/2\) having the point of interest as endpoint and rescale. Assuming \(H>0\), a maximum of absolute value cannot be negative because some nonnegative grid value is within distance \(q\). Around a positive maximum there is a one-sided interval of length \(M/(8d^2)\ge4q\) with \(U\ge H/2\). These integer values cover the possible losses of at most \(q\) bad points. This proves the fact.

Choose \(d=\lfloor\sqrt{M/(32q)}\rfloor\) when \(q\le M\). Apply the fact to \(U=P+C2^{-d}\). We get
\[
m(f_m-f_{m-M-1})=\sum_{x=0}^M h_x\ge-2C(M+1)2^{-d}.
\]
Since \(f_{m-M-1}\ge0\), this is \(L^\uparrow\le C'\exp(-c/\sqrt a)\). For sufficiently small \(a\) absorb the prefactor by reducing \(c\). For remaining \(a\) use \(1-s\le e^{-s}\). This proves the upper bound of (5).

### Constructing realizable increments

Two elementary identities are useful throughout. For \(M\ge1\) and a polynomial \(Q\) of degree \(D\), the values on \(i/M\), \(0\le i\le M\), have an expansion
\[
Q(i/M)=\sum_{j=0}^{\min(D,M)} b_j\,\frac{\binom ij}{\binom Mj},
\qquad \sum_j|b_j|\le\|Q\|_{\rm coef},
\tag{11}
\]
where the right norm sums absolute monomial coefficients. For the monomial of degree \(h\) draw \(h\) labels independently and uniformly with replacement from \([M]\). Conditional on there being \(j\) distinct labels, the probability of all labels in \([i]\) is the ratio shown. This proves (11) by linearity. Also for \(0\le j<m\),
\[
\frac{\binom t{j+1}}{\binom m{j+1}}=
\sum_{r=0}^j(-1)^r\binom jr w_t(r+1).
\tag{12}
\]
It follows by differencing the binomial weights or by inclusion-exclusion for inclusion of \(j+1\) fixed identities.

Prescribe increments \(\Delta_t=Q((t-1)/(m-1))/m\). Use (11) and sum from \(1\) to \(t\). This gives \(\sum_{j} b_j\binom t{j+1}/[(j+1)\binom m{j+1}]\). Applying (12) produces a signed rank profile \(z\) with \(w_tz=\sum_{v\le t}\Delta_v\) and \(\|z\|_\infty\le2^D\|Q\|_{\rm coef}\). This works even if \(D\ge m\). Scaling by twice the last upper bound realizes the resulting gains around incumbent grade \(1/2\).

### Lower bound for the remaining fractions

Let \(N=\lceil4/\sqrt a\rceil\) and put
\[
F_N(v)=\frac{1-T_N(1-2v)}{2N^2v},\quad F_N(0)=1,\qquad
p(v)=(v-a)F_N(v)^4,\quad D=4N-3 .
\]
For \(v=\sin^2\theta\in[0,1]\), \(F_N(v)=\sin^2(N\theta)/(N^2\sin^2\theta)\), with \(\theta\in[0,\pi/2]\). Thus \(0\le F_N\le\min(1,1/(N^2v))\), and \(F_N\ge4/\pi^2\) for \(v\le1/(4N^2)\) by the chord bound for sine. Every increment \(p((m-t)/m)/m\) through \(k\) is nonnegative. Their total through \(m\) satisfies
\[
\frac1m\sum_{x=0}^{m-1}p(x/m)\le -10^{-4}a^2.
\]
Indeed the points \(x/m\le1/(4N^2)\) contribute negative magnitude at least \(a(4/\pi^2)^4/(8N^2)\ge a^2(4/\pi^2)^4/200\). The positive points \(x>q\) contribute at most \(\int_a^\infty N^{-8}v^{-3}\,dv\le a^2/(2\cdot4^8)\), using right endpoints of the grid.

Use \(Q(u)=p((m-1)(1-u)/m)\) above. The recurrence of Chebyshev polynomials gives \(\|T_N(1-2v)\|_{\rm coef}\le7^N\). Division by \(v\) in \(F_N\) just shifts coefficients after cancellation. Hence \(\|Q\|_{\rm coef}\le2^{D+1}7^{4N}\), including the affine substitution. After scaling the attainable loss is at least \(\exp[-C/\sqrt a]\). For \(s\ge1/8\) this proves the lower half of (5), and the small-fraction construction covers the rest.

## B. Exact numerical gains and (7)

### A discrete projection

On the \(M\) points \(0,\ldots,M-1\), let \(H\) be the ordinary Euclidean projection onto polynomials of degree less than \(d\), \(1\le d\le M\). Define
\[
P_d(M)=\prod_{i=1}^d\frac{M-i}{M+i-1}.
\]
Then \(H_{00}=1-P_d(M)\). Here is a verification. For forward difference \(\Delta\), set
\[
G_j(x)=\Delta^j\left[\binom xj\binom{x-M}j\right],\qquad 0\le j<M.
\]
Use polynomial binomials. The bracket vanishes at \(0,\ldots,j-1\) and \(M,\ldots,M+j-1\). By shifting each summand in the difference expansion, its inner product after differencing with any polynomial \(R\) is \((-1)^j\sum_{x=0}^{M-1}\binom xj\binom{x-M}j\nabla^j R(x)\), with \(\nabla\) the backward difference. This proves orthogonality to degrees below \(j\). The leading coefficient gives \(\nabla^jG_j=\binom{2j}j\). Vandermonde summation now gives
\[
G_j(0)=(-1)^j\binom{M-1}j,\qquad
\|G_j\|_2^2=\binom{2j}j\binom{M+j}{2j+1}.
\]
Specifically, the summand after cancelling signs is \(\binom xj\binom{M+j-1-x}j\). Thus the \(j\)-th contribution \(G_j(0)^2/\|G_j\|_2^2=P_j-P_{j+1}\) telescopes as claimed.

For \(d<M\),
\[
1-P_d\le d^2/M,\qquad
e^{-6d^2/M}\le P_d\le e^{-d^2/(2M)} .
\tag{13}
\]
For the first and last inequalities bound \(1-(M-i)/(M+i-1)=(2i-1)/(M+i-1)\) and sum. For the lower exponential bound use \(\log(1+u)\le u\) on the reciprocal factors when \(d\le M/2\). For larger \(d\), \(P_d\ge P_{M-1}=1/\binom{2M-2}{M-1}\ge4^{-(M-1)}\).

### Constructing a predictor and a hard pair

The \(k\) weight rows span all polynomials of degree \(<k\) on the ranks. Take \(d=\lceil k/2\rceil\), \(M=m\), and the squared projection column
\[
p_{r}=\frac{H_{r-1,0}^2}{H_{00}}\qquad(1\le r\le m).
\]
It is nonnegative, sums to one by idempotence, has degree at most \(k-1\) and first weight \(H_{00}\). Thus \(p=c^\top W\) and \(\sum c_t=1\). Its worst absolute bias is at most \(1-p_1=P_d\), since every signed rank profile has range at most one. This proves the exact upper rate.

For the lower bound use \(d=k,\ M=m\) and let \(u=e_0-He_0\) with coordinates indexed from zero. Then \(u_0=\|u\|_2^2=P_d\), and \(u\) has mean zero. Reindex \(u\) as ranks and divide by its range to obtain a feasible \(z\) annihilating all reported rows. Its first coordinate is at least \(\sqrt{P_d}/2\). Near one we can use the sharper estimate
\[
z_1\ge e^{-6d^2/M}.
\tag{14}
\]
For \(t=d^2/M\ge1/4\) use the preceding estimate and (13). For \(t<1/4\), \(H_{jj}\le2t\) at every point. Indeed leverage is the supremum of squared point evaluation over unit-norm polynomials in the space. Restricting the denominator to the longer subinterval having point \(j\) as endpoint bounds it by the endpoint leverage there, using (13). Thus \(|H_{j0}|\le\sqrt2t\) by Cauchy–Schwarz. The range is at most \(P_d+2\sqrt2t\), and \(P_d\ge1-t\). This gives (14). Consequently
\[
 e^{-6k^2/m}\le R_0\le e^{-k^2/(8m)} .
\]

When \(k^2\le m/2\), \(P_k\ge1/2\). The off-endpoint entries of \(u\) have total squared norm \(P_k-P_k^2\le P_k^2\), so rescaling \(u\) by \(1/P_k\) proves \(R_0^{\rm known}=1/2\). At \(k=m-1\) the nullspace is one dimensional, spanned by \((-1)^j\binom{m-1}j\) by (12). Its oscillation is \(B_m\) by Pascal's rule. This verifies the other boundary value of (7).

## C. Precision

For \(0<\epsilon\le s/2\), let \(L=\log_2(s/\epsilon)\ge1\), \(E=s\min(k,L)\). We prove
\[
e^{-768E}\le R_\epsilon\le e^{-E/3072}.
\]
The constants serve only to make the regime checks explicit.

### Stable upper construction

We first need a coefficient bound valid on *any* length \(M\). A nonnegative polynomial vector \(p\) on the \(M\) ranks with degree less than \(d\le M\), \(\sum p=1\), can be written using the width \(1,\ldots,d\) rows on those ranks with \(\ell_1\) coefficient sum at most \(256^d\).

For \(d=1\) this is immediate. On the grid \(u=(M-r)/(M-1)\) let \(Q(u)=Mp_r\). Choose \(d\) ordered points with separation between indices \(i,j\) at least \(|i-j|/(4d)\) in \(u\), and values at most \(4d\). When \(M\ge2d\), split the first \(2d\lfloor M/(2d)\rfloor\) grid points into \(2d\) consecutive equal runs. Choose a minimum from each alternate run. Their spacing suffices and each value is bounded by \(M/\lfloor M/(2d)\rfloor\le4d\). For \(M<2d\), take any \(d\) points. Lagrange interpolation then gives
\[
\|Q\|_{\rm coef}
\le 4d\,\frac{(16d)^{d-1}}{(d-1)!}\le256^d .
\]
Indeed each numerator has coefficient norm at most \(2^{d-1}\), and the reciprocal denominator at point \(i\), indexed from zero, is at most \((4d)^{d-1}/(i!(d-1-i)!)\). Apply (11) with grid denominator \(M-1\), noting \(M w_t(r)=t\binom{M-r}{t-1}/\binom{M-1}{t-1}\) at width \(M\). Division by \(t\) cannot enlarge the coefficient sum.

For any \(1\le d\le k\), partition the challengers into \(M=\lceil m/\lfloor k/d\rfloor\rceil\) nonempty blocks of size at most \(\lfloor k/d\rfloor\). The best challenger per block is a virtual challenger, and a union of at most \(d\) blocks is a released menu. We have \(d\le M\le3d/s\). Apply the exact upper predictor to this \(M\)-candidate list at degree less than \(d\). The error is bounded by
\[
e^{-sd/24}+\epsilon\,256^d.
\tag{15}
\]
The block averages can also be averaged over random permutations of the original identities to get a predictor from reported layer means alone.

For \(L<64\), \(R_\epsilon\le1-s+\epsilon\le e^{-s/2}\) suffices. Otherwise take \(d=\min(k,\lfloor L/32\rfloor)\). Then \(d\ge\min(k,L)/64\) and \(\epsilon256^d\le s2^{-24d}\). The gap \(e^{-sd/48}-e^{-sd/24}\ge(sd/48)e^{-sd/24}\) absorbs that term. This proves the upper bound.

### Robust lower construction

We will also ensure that the constructed \(z\) has
\[
|m(w_t-w_{t-1})z|\le1\quad(1\le t\le k),\qquad w_0=0.
\tag{16}
\]
This derivative control matters under a true monotonicity promise. Exact lower profiles satisfy it immediately.

**Case \(s\le1/64\).** Let \(d=\lceil L\rceil\). If \(d\ge k\), the exact lower profile works since \(k\le2L\). Otherwise take \(M=\lfloor d/(32s)\rfloor\) and use the projection residual from (14) at degree \(d\) on the first \(M\) ranks. Extend by zeros. Here \(2d\le M\le m\), \(M\ge d/(64s)\), so \(z_1\ge e^{-768E}\). Also
\[
\|z\|_1\le(1+d)/P_d(M)\le(1+d)e^d,
\]
since \(\|He_0\|_1\le\sqrt{M(1-P_d)}\le d\), and summing \(\log(1+(2i-1)/(M-i))\) gives \(-\log P_d\le2d^2/M\le d\).

For rank \(r+1\) let \(J\) count the \(r\) preceding slots in a sample of \(t-1\) of the other \(m-1\) slots. Then
\[
w_t(r+1)=\tfrac tm\Pr(J=0),\qquad
m(w_t-w_{t-1})(r+1)=\Pr(J=0)-\Pr(J=1).
\]
The second formula follows by adding one item to a random size-\((t-1)\) menu, or by differencing. For \(r<M,\ t\le k\) the factorial moments satisfy
\[
E\binom Jd=\binom rd\frac{\binom{t-1}d}{\binom{m-1}d}\le(e/32)^d.
\]
Truncate the binomial inclusion-exclusion series for the two probabilities before degree \(d\). The errors are bounded by \(E\binom Jd\) and \(dE\binom Jd\), respectively. Indeed the second expansion uses \(J\mathbf1\{J-1=0\}\) at \(J\ge1\) and the error is at most \(J\binom{J-1}{d-1}\). The retained terms are polynomials of degree less than \(d\) in \(r\) and vanish upon summing against \(z\). Therefore
\[
|w_tz|\le s(2e^2/32)^d\le s2^{-d}\le\epsilon,
\qquad
|m(w_t-w_{t-1})z|\le(4e^2/32)^d\le1,
\]
where \(1+d\le2^d\).

**Case \(s>1/64\).** Take \(r=\lceil3L\rceil\). If \(r\ge k\), use the exact profile from (14), since \(k\le4L\). Otherwise take \(z_{i+1}=(-1)^i\binom{r-1}i/B_r\) for \(0\le i<r\), zero elsewhere. Its range is one. Equation (12) gives
\[
w_tz=\frac{\binom tr}{B_r\binom mr}\le s/B_r\le\epsilon,\qquad
m(w_t-w_{t-1})z\le r/B_r\le1 .
\]
The difference is nonnegative. We used \(B_r\ge2^{\lfloor r/2\rfloor}\ge 2^L\), which follows by taking one element in each of \(\lfloor r/2\rfloor\) disjoint pairs. Finally \(z_1\ge2^{-r}\ge e^{-768E}\). This proves the lower bound and (16).

## D. Joint lower bound with true monotonicity

The upper bound of (9) is immediate from \(A_\epsilon(K^\uparrow)\le\min(R_\epsilon,L^\uparrow_{m,k})\) and (5), (7). When \(\epsilon>s/2\) the omitted logarithmic contribution to the exponent is at most \(s\), already covered by (5).

For the other direction choose the profile \(z\) from section C, replacing \(\epsilon\) by \(\min(\epsilon,s/2)\) for positive error, and the exact profile from section B at zero error. It has range at most one including zero and satisfies (16). We need a common profile \(v\) with \(v_1=0\), increments \(m(w_t-w_{t-1})v\ge1\) through \(k\), and small range \(B=\operatorname{osc}(v,0)\). Then
\[
z^\pm=\frac{v\pm z}{1+B}
\]
both belong to \(K^\uparrow\), agree to within \(2\epsilon\) on all tested widths, and have opposite full effects of magnitude \(z_1/(1+B)\). Applying the same uniform permutations gives the corresponding named-menu worlds.

If \(s\le1/8\) and \(k\ge2\), use the profile equal to one on ranks \(2,\ldots,R=\lfloor1/s\rfloor\), zero otherwise. Its increments times \(m\) are
\[
R\binom{m-R}{t-1}/\binom{m-1}{t-1}-1\ \ge R/e-1
\quad(1\le t\le k)
\]
by the argument in section A. Divide by \(R/e-1\) to obtain \(B=O(s)\). For \(k=1\) use \(R=m\), divide by \(m-1\), and the same bound follows.

For remaining \(s\) let \(z^*\) attain loss \(L^\uparrow\) in (4) as a signed rank profile. Use \(v=e_1+z^*/L^\uparrow\). Its full gain vanishes and the \(e_1\) term provides the required slopes. The range is at most \(1+1/L^\uparrow\). Thus in all cases \(\log(1+B)=O(s/\sqrt{1-s})\) by (5). Combined with the lower bounds on \(z_1\), this proves (9), including when the precision substitution adds at most \(s\) to the exponent.

The hard pairs share all score orderings and can be realized with an identical incumbent of mean \(1/2\) by halving both effects and setting the rank means to \(\mathbf1/2+z^\pm/2\). This last restriction costs only a factor of two in the lower bounds on the **magnitude**, which matters when the unrestricted loss tends to one.
