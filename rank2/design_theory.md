# Which best-of-K budgets should a leaderboard report?

## Main results

Suppose each reported success probability is available to within \(\epsilon\), and a reader wants absolute error at most \(\delta\) at **every** budget from 1 to T. Use the same prompt law and the same T candidates per prompt, with uniform sampling without replacement. Count budgets in the table, including any free exact entries at 1 and 2. All logarithms are natural.

**Theorem 1.** For \(0\le\epsilon<\delta\le1/16\), write

\[
L=\log(1/\delta),\qquad n=\frac{L}{\sqrt{1-\epsilon/\delta}}.
\]

The minimax number of reports satisfies

\[
\boxed{\quad m_*(T,\delta,\epsilon)\asymp n\log(1+T/n).\quad}
\]

The constants are absolute. This includes the saturation at order T when n exceeds the list length. The result is uniform over arbitrary population mixtures of grade words. The lower bound already holds for even T, strict rankings, exactly T/2 correct candidates in every prompt, and known \(F_1=F_2=1/2\). Both adversarial bounded errors and literal rounding to a uniform grid of step \(2\epsilon\) containing 1/2 are covered. A deterministic adaptive choice of budgets cannot improve the worst-case radius. The precision penalty becomes substantial when the requested accuracy approaches the rounding half-step.

**Theorem 2.** The leading constant is sharp both at high precision and as the requested accuracy approaches the rounding floor. Write \(c=\epsilon/\delta\), \(\eta=1-c\), \(\theta=\arccos c\), and \(A=\operatorname{arcosh}(1/c)\), with \(A=\infty\) for exact reports. In the regime

\[
L\longrightarrow\infty,\qquad L=o(\log T),\qquad \log(1/\eta)=o(L),
\]

the following brackets hold, allowing c to vary,

\[
\boxed{\quad
\frac{1-o(1)}{\pi\min(\pi/2,A)}
\le\frac{m_*}{L\log T}
\le\frac{1+o(1)}{\pi\theta}.
\quad}
\]

A geometric grid with log spacing \((1-o(1))\pi\theta/L\) works in the central range with smaller-order endpoint corrections. The leading constants differ by a factor below 1.354, or below 1.069 at \(c=0.1\).

* As \(c\to0\), \(m_*\sim(2/\pi^2)L\log T\).
* As \(c\to1\), \(m_*\sim L\log T/(\pi\sqrt{2(1-c)})\).

In either limit, in any asymptotically optimal table the fraction of budgets between \(T^a\) and \(T^b\) tends to \(b-a\) for every \(0<a<b<1\). This constrains the density on a log scale. It does not require identical neighboring ratios.

**Two sharp endpoints.**

* If \(0<\delta=\epsilon<e^{-63/20}/20\approx0.00214\), every budget must appear, even with 1 and 2 exact. This includes a publication rounding to 0.01 percentage points with target error 0.005 percentage points.
* With exact reports, \(T\ge4\), and all but one budget allowed, the best budget to omit is the nearest integer to \(2T/3\).

These are statements about reporting a finite-width **population curve**. They distinguish precision costs from model calls. Scoring a retained candidate once can supply every budget. An accuracy gap greater than \(2\delta\) between reconstructed values certifies the true order, and choosing the reconstruction leader loses at most \(2\delta\) against the best judge at the same budget. Sampling uncertainty and shifts in proposals are separate issues.

## 1. Model and the central transcript

For a descending rank profile \(x\in[0,1]^T\) write

\[
w_{k,i}=\frac{\binom{T-i}{k-1}}{\binom Tk},\qquad F_k=w_kx.
\]

The grade at a tied rank is the pass fraction in its score block. Population averages are linear. The whole cube is realized by mixtures of strict binary grade words. Imposing \(\sum_i x_i=P\) with integer P gives exactly the convex hull of words with P passes. A vertex cannot have two fractional entries since they can be perturbed oppositely, and a single fractional entry contradicts the integer sum. Thus fixing the total and using arbitrary within-grade assignments realizes the required populations without changing the label count.

Let E be the free exact budgets, empty or a subset of \(\{1,2\}\), and let S include them. The tolerance \(\epsilon_s\) is zero on E and \(\epsilon\) elsewhere. For a fixed design the worst-case radius at k is

\[
r(k,S)=\max_{\substack{\|z\|_\infty\le1/2\\|w_s z|\le\epsilon_s,\ s\in S}} |w_kz|
=\min_c\left\{\frac12\left\|w_k-\sum_{s\in S}c_s w_s\right\|_1+
                         \sum_{s\in S}\epsilon_s|c_s|\right\}.
\]

The equality is ordinary linear programming duality. The upper estimate is \(1/2+\sum_s c_s(\widehat F_s-1/2)\). For the lower bound the profiles \(1/2\pm z\) have a common all-half transcript. For literal rounding scale z slightly toward zero to avoid bin boundaries and take a supremum. Exact extra constraints at 1 or 2 are enforced by including them in E. The same proof applies to the centered balanced population class with these two exact entries. See [the prior note](interpolation_prior.md) for the optimal-recovery literature. The fixed-design radius itself is not the proposed contribution.

**Adaptivity.** Follow any deterministic strategy on all-half answers and use the resulting S in the lower bound. The two profiles force exactly that path. Conversely the best fixed S and its coordinate predictors attain \(\min_S\max_k r(k,S)\). This also covers a guarantee required for every realization of a random design. Expected loss over random designs is a different criterion. The argument concerns querying a table of values. It excludes a publisher encoding additional information in a choice of budgets made after seeing the entire hidden curve.

### The exact last omission

Reverse the coordinates by writing \(X_j=x_{T-j}\) for \(0\le j<T\). The coefficients of \(\sum_j X_j(1+u)^j\) are \(\binom Tk F_k\) at powers \(u^{k-1}\). If only k is absent, a unit change in \(F_k\) changes \(X_j\) by \((-1)^{k-1-j}\binom Tk\binom{k-1}j\) for \(j<k\), zero otherwise. The central radius is therefore

\[
\left(2\binom Tk\binom{k-1}{\lfloor(k-1)/2\rfloor}\right)^{-1}.
\]

The ratio of consecutive denominator products at \(k+1,k\) is \(2(T-k)/(k+1)\) for even k and \(2k(T-k)/(k+1)^2\) for odd k. Checking T modulo three gives the stated optimum. The omitted budget is at least three for \(T\ge4\).

## 2. Stable finite-width interpolation and the upper bound in Theorem 1

There is a useful **exact error identity** with no continuum approximation. Take distinct knots S excluding k, and let \(\ell_s\) be the ordinary Lagrange polynomials. Interpolate \((F_s-1/2)/s\) and multiply by k, giving coefficients \(c_s=k\ell_s(k)/s\). Then

\[
\boxed{\ \left\|w_k-\sum_{s\in S}c_sw_s\right\|_1
       =\left|1-\sum_{s\in S}c_s\right|
       =\prod_{s\in S}\frac{|k-s|}{s}=:\beta.\ }
\]

For each i the sequence \(g_i(k)=w_{k,i}/k\) has alternating forward differences. Indeed \(Tg_i(k)\) is the probability the first k−1 items of a random permutation of the other T−1 items all rank below i. By inclusion-exclusion \(T(-1)^d\Delta^d g_i(k)\) is the probability of that event and that the next d items all rank above i. Every divided difference on integer knots of order d has that same weak sign. To see this, insert a missing interior integer y between the smallest and largest knots a,b. The original difference is the convex combination of the differences obtained by inserting y and dropping b or a, with respective weights \((y-a)/(b-a)\) and \((b-y)/(b-a)\). Iterate down to consecutive knots. The interpolation errors thus have the same sign in every coordinate. Summing reduces to interpolation of \(1/k\), which gives the product by multiplying by k and evaluating at zero.

### Universal integer design

The point of the next construction is stability uniformly in the requested precision. At small T its constants can be conservative. Use a finite optimized design when available.

Set
\[
d=\lceil\log_4(1/\delta)\rceil,\qquad
q=\max\left(2,\left\lceil\sqrt{\frac{\delta+16\epsilon}{\delta-\epsilon}}\right\rceil\right),
\qquad M=dq.
\]

For every desired k, let A be the largest power of two at most \(\min(k,T+1-k)\), and \(h=\max(1,\lfloor A/(4M)\rfloor)\). If h divides k, report k. Otherwise let \(b=h\lfloor k/h\rfloor\), and include

\[
b+jqh\quad(-d\le j\le d),\qquad b+h.
\]

The table is the union of all these stencils, plus E. Predict each unreported k from its own stencil. All nodes lie in \([1,T]\) since their distances from k are at most \((M+1)h\le3A/8\). This argument only uses \(h>1\). On each dyadic shell the union lies on one lattice in two intervals of total length \(O(A)\), hence uses \(O(M)\) points there. The small shells \(A<8M\) together use \(O(M)\). Since \(M\asymp n\) this costs \(O(n\log(1+T/n))\), using the trivial T bound when n is large.

### Why include the nearby extra point?

Write \(k=b+th\) with \(0<t<1\). Every denominator s is at least \(5A/8\). In the product identity the two inner nodes contribute at most \(1/(25M^2)\) together. Each outer pair contributes at most \((2/5)^2\). Thus \(\beta\le\delta/q^2\).

For the symmetric nodes alone, in units qh with \(x=t/q\), the absolute cardinal weight at j different from zero equals

\[
\prod_{v=1}^d (1-x^2/v^2)
\frac{x}{|j-x|}\frac{(d!)^2}{(d+j)!(d-j)!}.
\]

The extra node multiplies this by \((1-t)/|qj-1|\). With \(q\ge2\), the product is at most \(4t(1-t)/(q^2j^2)\le1/(q^2j^2)\). Multiplication by \(k/s\le2\) leaves total outer absolute weight at most \(8/q^2\). The two inner weights are nonnegative. Consequently \(\sum_s|c_s|\le1+\beta+16/q^2\), regardless of d. The total error is at most

\[
\beta/2+\epsilon(1+\beta+16/q^2)
\le \epsilon+(\delta+16\epsilon)/q^2\le\delta .
\]

The extra point changes a slowly decaying cardinal-weight bound into a summable one. This is important for deterministic rounding errors of unknown signs.

## 3. A product obstruction at every missing budget

The next construction gives a lower bound that applies to **every placement**, including poorly spaced designs with very large extrapolation coefficients.

**Exact continuum embedding.** Let h be a real function on \([0,\infty)\) bounded by \(1/2\) in absolute value. Sort T independent uniforms in descending order and put \(z_i=E[h(-\log U_{(i)})]\) using that order. Taking the maximum of a uniform size-k subset gives

\[
w_k z=k\int_0^\infty e^{-kt}h(t)\,dt.
\]

This equality is exact at finite T. It embeds a convenient subclass of the cube. It does not assert that all finite profiles are smooth.

**Interpolation zeros.** For \(s>0\) define
\[
(A_sg)(t)=g(t)-2s\int_0^t e^{-s(t-u)}g(u)\,du.
\]
This multiplies a Laplace transform at v by \((v-s)/(v+s)\) and preserves the \(L^2\) norm. For the latter claim write y for the integral so \(g=y'+sy\) and \(A_sg=y'-sy\). The difference of squared norms is the integral of \(2s(y^2)'\), zero for the exponentially decaying functions used here.

Take \(g(t)=e^{-kt}\), \(u=(\prod_{s\in S} A_s)g\), and \(h=k(g*u)\) using convolution on the positive half-line. Cauchy–Schwarz bounds \(|h|\) by \(k\|g\|_2^2=1/2\). The embedded perturbation vanishes exactly on S and gives

\[
\boxed{\quad r(k,S)\ \ge\ \frac14\prod_{s\in S}\left|\frac{k-s}{k+s}\right|.\quad}
\]

The inequality holds even for exact answers. It is a useful certificate against a candidate placement with a large multiplicative hole.

**A total information bound.** For every omitted k, error at most \(\delta\) forces
\[
\sum_{s\in S}\log\frac{k+s}{|k-s|}\ \ge\ \log(1/(4\delta)).
\]
One reported budget s contributes at most \(\pi^2/2\) to the sum over all other k weighted by \(1/k\). Indeed \(g(t)=t^{-1}\log((1+t)/|1-t|)\) increases on \(0<t<1\) and decreases on \(t>1\), with an integrable singularity at 1. Bounding the two rectangular sums by the corresponding integrals gives
\[
\sum_{k\ne s}\frac1k\log\frac{k+s}{|k-s|}
\le\int_0^\infty g(t)\,dt=4\sum_{j\ge0}\frac{1}{(2j+1)^2}=\pi^2/2.
\]

Thus, with \(H_t\) the harmonic numbers,
\[
m\pi^2/2\ \ge\ \log(1/(4\delta))(H_T-H_m).
\]
For \(\epsilon\le\delta/2\) this already proves the lower-order rate in Theorem 1. Explicitly, charge each integer k weight \(n/(n+k)\). Reported integers contribute at most m and the remainder at most \(n m\pi^2/(2\log(1/(4\delta)))=O(m)\). The total weight is at least \((n/(n+1))n\log(1+T/n)\) by integral comparison.

## 4. Why approaching the rounding floor requires denser reports

The product obstruction uses zero perturbations at observed entries. Near the rounding floor we can hide a larger perturbation whose responses at other budgets are merely small.

**Bounded log frequencies.** A real function \(f(x)=\int e^{i\omega x}\,d\nu(\omega)\) for a symmetric probability measure supported on \([-B,B]\) is an embedded response at \(x=\log k\) after scaling by any factor up to \(\frac12 e^{-\pi B/2}\). Use the profile function
\[
h(t)=\int t^{-i\omega}/G(\omega)\,d\nu(\omega),\qquad
G(\omega)=\int_0^\infty e^{-v}v^{-i\omega}\,dv,
\]
then scale h. Substitution \(v=kt\) gives the response. To bound its size, approximate \(e^{-v}\) by \((1-v/m)^m\) on \([0,m]\), zero elsewhere. Dominated convergence and repeated integration by parts give
\[
|G(\omega)|=\prod_{j\ge1}(1+\omega^2/j^2)^{-1/2}\ge e^{-\pi|\omega|/2}.
\]
Indeed the sum of the logarithms is bounded by the integral of \(\log(1+\omega^2/t^2)\) over positive t, equal to \(\pi|\omega|\) by integration by parts. Translating f multiplies the integrand by a unit phase and leaves this bound unchanged.

**A narrow peak with controlled sidelobes.** For \(b,D>0\) the function
\[
p_{b,D}(x)=\frac{\cosh\sqrt{D^2-b^2 x^2}}{\cosh D}
\]
is a characteristic function of a symmetric probability supported on \([-b,b]\). At zero its value is one. Outside \(|x|<D/b\) its absolute value is at most \(1/\cosh D\).

For a direct proof let \(V_0\) be uniform on \(\{-1,1\}\) and \(V_j\) have density proportional to \((1-v^2)^{j-1}\) on \([-1,1]\) for \(j\ge1\). The even moments by integration are
\[
E V_j^{2r}=\prod_{\ell=1}^r\frac{2\ell-1}{2j+2\ell-1}
=\binom{j+r}r\frac{(2j)!(2r)!}{(2j+2r)!}.
\]
Expand the hyperbolic cosine in its power series and group terms by powers of D. The result is
\[
p_{b,D}(x)=\sum_{j\ge0}\frac{D^{2j}}{(2j)!\cosh D}\,E\cos(bxV_j),
\]
a positive mixture on the required support. The rearrangement is absolutely convergent for every real x.

**A necessary local covering test.** Put \(B_0=(2/\pi)\log(1/(2\delta))\). For a missing k let
\[
B_k=B_0-\sum_{e\in E}\frac{\pi}{2|\log(k/e)|}.
\]
If \(B_k>0\) and \(0<\epsilon\le\delta\), a successful design must have some noisy report s with
\[
\boxed{\quad|\log(k/s)|\le A/B_k.\quad}
\]
If this fails, take \(b<B_k\) and \(D>A\) sufficiently close that every such distance exceeds \(D/b\). Center the following response at k,
\[
f(x)=p_{b,D}(x)
\prod_{e\in E}\cos\left(\frac{\pi x}{2|\log(k/e)|}\right).
\]
Cosine factors add independent symmetric two-point frequencies. Total frequency support is strictly inside \([-B_0,B_0]\). By the embedding, a scale slightly larger than \(\delta\) is admissible. All exact entries vanish. Every noisy report is strictly inside tolerance because \(1/\cosh D<\epsilon/\delta\). The center exceeds the target, a contradiction.

For \(k\ge64\) and \(\delta\le1/16\), \(B_k\ge B_0/3\ge L/(2\pi)\) even with both exact entries. When \(c\ge1/2\), the inequality \(\cosh A\ge1+A^2/2\) gives \(A\le2\sqrt{1-c}\). Thus the necessary log distance is at most \(4\pi/n\). One report covers weight at most \(1+8\pi\) under \(n/(n+k)\), by bounding the corresponding interval sum with its first term plus an integral. The first 63 integers cost at most 63 additional weight. This proves the remaining lower bound in Theorem 1.

### At the noise floor

A simpler construction handles all missing \(k\ge3\) at practical rounding precision. For \(\tau>0\) use a profile zero before \(\tau\) and equal to
\[
\frac12[1-6(e^{-u}-e^{-2u})],\qquad u=t-\tau,
\]
afterward. Its absolute value never exceeds \(1/2\). Its embedded response is
\[
f(s)=\frac12 e^{-\tau s}\frac{(s-1)(s-2)}{(s+1)(s+2)}.
\]
Set \(\tau=2/(k^2-1)+4/(k^2-4)\). On \(s>2\), the logarithmic derivative is strictly decreasing and vanishes at k. The peak \(f(k)\) is at least its value for \(k=3\), namely \(e^{-63/20}/20\), since both the rational factor and \(e^{-k\tau}\) increase with k under this choice. When \(\delta=\epsilon\) is smaller than that value, scale down to put the response at k just above \(\epsilon\). Every other entry then lies strictly inside its rounding cell or is exactly zero at an exact anchor. Omitting k fails. Reporting everything suffices. This proof counts the two exact anchors as reported.

## 5. Leading constants and why log spacing is necessary

Assume the regime of Theorem 2. By Section 1 it suffices to study a centered profile z in the cube with \(|w_s z|\le\epsilon_s\) at all sampled budgets. We show \(|w_kz|\le\delta\) everywhere. The optimal-recovery predictors can then be obtained from the finite dual.

### Upper bound in the bulk

Extend z to a step function g on \([0,1]\) by putting rank i in the i-th bin from the top. For real x define
\[
f(x)=\int_0^\infty e^x e^{-e^x v}g(e^{-v})\,dv .
\]
This is analytic for \(|\Im x|<\pi/2\) with absolute value at most \(1/(2\cos(\Im x))\) by integration. Its derivative on the real line has absolute value at most one by differentiating the kernel. At \(x=\log k\), f averages the best of k draws of bins **with replacement**. Conditional on M distinct bins these form a uniform M-subset. Couple this with a uniform M-subset of a uniform k-subset, retaining the latter maximum with probability \(M/k\). The discrepancy from the true centered target is bounded by \(E(k-M)/k\le(k-1)/(2T)\) by counting colliding pairs.

**A sampling inequality.** Let u be analytic on a neighborhood of the strip \(|\Im z|\le r\), real on the real line, bounded by C throughout, decaying to zero at both ends uniformly on the strip. Let \(M=\max_{t\in\mathbb R}|u(t)|>0\). At a maximum of absolute value, the magnitude at a real distance d is at least
\[
M\cos\left(d\log(1+2C/M)/r\right)
\]
as long as the cosine argument is at most \(\pi/2\).

Here is a direct proof. On the complement of \([-1,1]\) let \(G(w)=\log|w+\sqrt{w^2-1}|\) with the branch of modulus above one. It is harmonic there, vanishes continuously on the segment and is at most \(\log(1+2|w|)\). Apply the maximum principle to \(G(u(z)/M)\) on the upper half-strip wherever \(u(z)/M\notin[-1,1]\). It vanishes on the lower and internal boundaries, stays below \(\log(1+2C/M)\) at the upper boundary, and tends to zero at both ends. Comparison with the linear function yields
\[
G(u(t+iy)/M)\le (y/r)\log(1+2C/M).
\]
For \(|u(t)|<M\), use \(G(w)=|\Im\arccos w|\) locally and divide by y as \(y\downarrow0\). This bounds the absolute real derivative of \(\arccos(u(t)/M)\) by \(\log(1+2C/M)/r\). The function is continuous through the isolated points with \(|u|=M\), so this is also a Lipschitz bound. Flip u's sign if needed and integrate from a positive maximum.

**Design.** Take
\[
r=\pi/2-1/L,\qquad h=\frac{2r\theta}{L+3\log L}.
\]
Include each nearest integer to \(e^{jh}\) for integer j with \(2L\le jh\le\log T-2L\). Suppose a bulk target \(3L\le x=\log k\le\log T-3L\) violates the guarantee. Apply the sampling inequality to \(u(z)=f(z)\exp(-(z-x)^2)\). Then \(C=e^{r^2}/(2\cos r)=O(L)\) and \(M\ge|f(x)|>\delta-O(\delta^3)\). At every real grid point \(jh\) we have \(|u(jh)|\le\epsilon+O(\delta^2)\). Indeed in the sampled interval, rounding the budget to an integer changes f by \(O(e^{-2L})\) by the derivative bound, and the with-replacement correction is \(O(e^{-2L})\). Outside this interval the Gaussian is at most \(e^{-L^2}\).

The nearest grid point to an absolute maximum is at distance at most h/2. Its cosine argument is at most \((1-\log L/L)\theta\) eventually, since \(\log(1+2C/M)\le L+\log L+O(1)\). By concavity of cosine on \([0,\pi/2]\), its absolute value must be at least
\[
M\left(c+\eta\,\log L/L\right)>\epsilon+O(\delta^2),
\]
where the excess over \(\epsilon\) dominates every fixed multiple of \(\delta^2\) because \(\log(1/\eta)=o(L)\). This is a contradiction. The bulk uses at most \(\log(T)/h+O(1)\sim L\log T/(\pi\theta)\) reports.

### Boundary corrections

The bottom range \(k<e^{3L}\) uses Section 2 on just these targets. All are below \(T/2\) eventually. Its \(O(L)\) shells need \(O(L/\sqrt{\eta})\) reports each. For \(k>Te^{-3L}\) partition from the upper end into intervals \([a,3a/2]\) until covering that range. There are \(O(L)\) intervals and the smallest a grows faster than any fixed power of \(L/\sqrt{\eta}\).

On one such interval, define a polynomial p of degree at most \(d=\lceil\log_2(16/(\eta\delta))\rceil=O(L)\) by interpolating \((w_kz)/k\) at any d distinct integers in the interval and multiplying by k. This is a proof device. The product identity bounds the error at every integer in the interval by \(2^{-d}/2\le\eta\delta/32\). Sample the integers nearest to \(a(5+\cos v)/4\) for a uniform v-grid including 0 and \(\pi\) of mesh at most \(\sqrt{\eta}/(8d)\). Round inward at the interval endpoints. Rounding changes the angles by \(O(1/\sqrt a)=o(\sqrt{\eta}/d)\), as follows from the cosine difference formula.

Write \(q(v)=p(a(5+\cos v)/4)\) and \(M=\max_{\mathbb R}|q|\). This trigonometric polynomial of degree d satisfies \(|q(v+iy)|\le Me^{d|y|}\). Indeed, multiplying its Laurent representation in \(e^{iv}\) by \(e^{idv}\) yields a polynomial bounded by M on the unit circle. Apply the maximum principle in the disk and use conjugation for the other half-plane. Cauchy's inequality at radius \(1/d\) gives \(\|q''\|_\infty\le2ed^2M\) on the real line. The derivative vanishes at a maximum of absolute value, so some rounded sample has absolute value at least \((1-\eta/4)M\) by Taylor's formula. Each sample is at most \(\epsilon+\eta\delta/32\). Hence \(M+\eta\delta/32\le\delta\), proving the target bound.

The two boundary corrections cost \(O(L^2/\sqrt{\eta})=o(L\log T/\theta)\) because \(\theta\asymp\sqrt{\eta}\). This proves the upper bracket without a noise amplification factor growing with L.

### Lower bounds and placement necessity

The constructed table has \(\log m=o(\log T)\). The weighted sum obstruction in Section 3 proves \(m\ge(2/\pi^2-o(1))L\log T\). More locally, fix \(0<a<b<1\). Restrict the sum to \(T^a\le k\le T^b\), omitting S. The required mass is at least \((1-o(1))(b-a)L\log T\). A report outside \([T^{a-\xi},T^{b+\xi}]\) for small fixed \(\xi>0\) contributes \(O(T^{-\xi}\log T)\), using \(\log((1+v)/(1-v))=O(v)\) at small v. Such reports together contribute \(o(L\log T)\). Inside, each contributes at most \(\pi^2/2\).

When \(A\le\pi/2\), the local covering test in Section 4 is stronger. On the same interior interval \(B_k=(1+o(1))2L/\pi\) uniformly. Each log integer is within distance \((1+o(1))\pi A/(2L)\) of a reported log budget. This covers the whole interval with the same leading radius since adjacent log integers are \(O(T^{-a})=o(A/L)\) apart. At least \((1-o(1))(b-a)L\log T/(\pi A)\) reports in the enlarged interval are necessary. Let a approach zero and b approach one to obtain the lower bracket.

The ratio of leading constants is \(\min(\pi/2,A)/\theta\). It tends to one at both endpoints. It is maximal at \(c=1/\cosh(\pi/2)\) since \(A=\int_0^\theta\sec v\,dv\) and \(A/\theta\) increases with \(\theta\). At this maximum it is about 1.35312. In the matching limits apply the local lower bounds to slightly smaller intervals and to the two complementary ranges, then send the margins to zero. This proves log equidistribution.

### Optional explicit bulk predictor for very small measurement error

When \(\epsilon\log L=o(\delta)\), the leading constant at \(c\to0\) is attainable without solving for the bulk predictors. Use \(h=\pi r/(L+3\log L)\) instead. For a bulk target x the predictor of its centered value is
\[
\sum_{|jh-x|\le\sqrt{2L}} e^{-(jh-x)^2}
\operatorname{sinc}\big(\pi(x/h-j)\big)\big(\widehat F_{\mathrm{round}(e^{jh})}-1/2\big),
\]
where \(\operatorname{sinc}(v)=\sin(v)/v\) with continuous extension at zero.

Replace the data by \(f(jh)\) and extend to all integers. Apply the residue theorem to
\[
\frac{f(z)e^{-(z-x)^2}\sin(\pi x/h)}
     {(z-x)\sin(\pi z/h)}
\]
on a rectangle with horizontal sides at \(\pm ir\) and vertical sides halfway between grid points. The residues are \(f(x)\) and the negatives of the corresponding terms. The vertical integrals vanish by Gaussian decay. On the horizontal sides the denominator sine has modulus at least \(\sinh(\pi r/h)\). Thus the error is \(O(e^{r^2}e^{-\pi r/h}/(r\cos r))=O(\delta/L^2)\). Truncation adds \(O((1+1/h)e^{-2L})\). The absolute weights sum to \(O(\log L)\) by the reciprocal distance bound away from the nearest node. Including measurement noise and the finite-population correction, the total error is \(o(\delta)\).

## 6. Finite certificates, panel size and limitations

**A practical lower certificate.** For actual T and precision, collect centered profiles \(z^u\) bounded by \(1/2\), zero at E and with some coordinate \(|w_kz^u|>\delta\). Each defines a set \(D_u=\{s\notin E:|w_sz^u|>\epsilon_s\}\). Every valid design must hit every set. For literal rounding scale the witnesses down slightly to eliminate boundary equalities while keeping the target strict. Nonnegative weights \(\lambda_u\) with \(\sum_{u:s\in D_u}\lambda_u\le1\) give a lower bound \(\lceil\sum_u\lambda_u\rceil\) on additional table entries. Rational perturbations and rational weights give a solver-independent check. Candidate profiles from failed designs or from the Laplace construction in Section 3 are both suitable. A limit of that construction is that every omitted k has its own obstruction. It does not by itself certify optimality of a particular small table.

**Fixed empirical panels.** An upper certificate for the cube applies verbatim to any empirical panel. The population lower bounds also apply when the panel size may be arbitrarily large. For strict violations, slightly contract the witness and approximate within the rational nullspace of all exact rows by rational coordinates. Rational balanced profiles can be realized by a finite equal-weight panel. For a prescribed small panel the lower bounds need care.

For a quantitative version take even T and even \(R\ge4\) balanced prompts. Let \(\|z\|_\infty\le1/2\), \(w_1z=w_2z=0\). Form the double prefix sums of \((R-4)z\). Positions T−1 and T are zero. Round each double prefix to the nearest integer and take the second differences, with two initial zeros. Each resulting integer has magnitude at most \((R-4)/2+2=R/2\). Divide by R to get \(z_R\). The two exact moments remain zero. Twice summing by parts as in [the crossing argument](crossing_theory.md) gives, for every k ≥ 3,

\[
\left|w_kz_R-(1-4/R)w_kz\right|\le
\frac{k(k-1)}{2RT(T-1)}.
\]

To realize either profile assign the \(R(1/2\pm z_{R,i})\) passes at rank i to consecutive rows in cyclic order, continuing from the previous rank. Every row receives T/2 passes. This transfer certifies a finite witness when the tolerances and target have enough slack. It gives no automatic exact-observation lower bound at a fixed R. Strict one-list feasibility is a genuinely different integer question.

**Critical assessment.** The finite interpolation identity, two explicit witness families, uniform order bound and leading-constant proof are the claims here. I see no remaining internal proof gap under the stated hypotheses. The log-density theorem assumes a long bulk, so it should not be used as a numerical forecast for width 32 or 64. The finite upper construction can include every budget at those widths. Actual placement should use rational fixed-design certificates and lower witnesses. The sharp asymptotic constant for fixed positive \(\epsilon/\delta\), optimal small grids, expected risk of randomized reports, and matching fixed-R lower rates remain open here. The approximation and complex analysis ingredients are classical. Priority for their combination in this observation model has not been established by an independent literature review.

[Small synthetic checks](test_design_theory.py) cover finite product identities, continuous witnesses embedded as exact rational profiles, stability, the two endpoint claims, boundary interpolation and finite-panel rounding. Run `python3 -B -m unittest rank2.test_design_theory -v` from the checkout.
