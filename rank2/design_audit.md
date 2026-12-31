# Independent audit of the report-design theorem

This review covers the population-curve theorem in [design_theory.md](design_theory.md), with arbitrary binary-word mixtures and adversarial errors. No panel data enter it.

**Verdict.** The strongest candidate for a new result is a uniform **integer report complexity** theorem, including the approach to the noise floor, with sharp constants at the two endpoint ratios and necessary density for *every* asymptotically optimal design. Geometric sampling, the product obstructions and the two limiting coefficient mechanisms have substantial precedents. I found no prior theorem giving the joint finite problem in the note. This is a targeted priority search, with one important gap in access to the original Sun papers.

**A stronger theorem is available.** Below I derive the two leading brackets when \(L\to\infty\) and \(T/n\to\infty\), with \(\log(T/n)\) replacing \(\log T\). This includes regimes with \(n=T^{a+o(1)}\), \(0<a<1\), where the old normalization would lose the factor \(1-a\). The proof uses the exact finite kernel and a polynomial localized near a potentially violating integer. It needs no with-replacement approximation. The section is an independent derivation to check before incorporation.

## The closest predecessors

1. **Optimal uniform lattice in a strip.** [Osipenko (1995), §4, Theorems 7 and 9, pp. 68 and 73](https://www.mathnet.ru/links/3d3264e6f486d07d78c2c39139b199e3/im770_eng.pdf#page=14) is the closest exact-information comparison. Theorem 7 gives uniqueness up to translation for \(2m\) exact samples of periodic bounded analytic functions. [Theorem 9](https://www.mathnet.ru/links/3d3264e6f486d07d78c2c39139b199e3/im770_eng.pdf#page=19) optimizes an infinite real-axis system among periodic node patterns with average step \(h\), for the unit ball analytic and bounded in \(|\operatorname{Im}z|<H\). The uniform net is optimal with error \(\sqrt{\kappa(e^{-4\pi H/h})}\). Here \(\kappa(q)\sim4\sqrt q\) by the elliptic modulus expansion on p. 58 and the [theta-function relation](https://dlmf.nist.gov/20.9.E1). The error is thus asymptotic to \(2e^{-\pi H/h}\). At \(H=\pi/2\) this already yields density \(2L/\pi^2\) in the continuous analogy. The proof uses an extremal elliptic product for the periodic class and conformal transformation of disc interpolation for the matching lattice upper bound. His noisy Theorem 5 concerns quadrature. Theorem 9 assumes exact observations.
2. **Variation-diminishing convolutions.** The paragraph immediately following Theorem 9 credits Sun Yongsheng for optimal uniform nets on convolution classes. The [Beijing Normal University publication list, records 1988067 and 1990105](https://math.bnu.edu.cn/kxyj/xzlw/205357.htm) confirms the 1989 paper and a longer 1990 treatment. This is directly relevant. With \(x=\log k\), \(u=-\log t\), the continuous response is \(K*H\) with \(K(v)=e^{v-e^v}\) and \(H(u)=h(e^{-u})\). The bilateral Laplace transform of \(K\) is \(\Gamma(1-s)\). Its reciprocal has the required real-zero product by the [Weierstrass formula](https://dlmf.nist.gov/5.8.E2), so this is a variation-diminishing convolution by [Schoenberg (1950), Theorem 2, pp. 99–100](https://acta.bibl.u-szeged.hu/13626/1/math_012_pars_b_097-106.pdf#page=3). I could verify the attribution and bibliographic entries, but could not inspect Sun's precise smoothness, symmetry or admissible-grid hypotheses. Do not claim priority for the continuum uniform-grid result or assert that Sun proves this finite theorem. Neither a periodic exact-information result nor its optimal lattice proves necessity for every nearly optimal finite design.
3. **The log-grid product is classical.** The change of variable \(x=\log k\) turns the obstruction into \(\prod_s|\tanh((x-\log s)/2)|\). [Tanaka, Okayama and Sugihara, Proposition 3.1, Eqs. (2.12)–(2.14), (3.1), Appendix A.1](https://arxiv.org/pdf/1511.04530#page=9) give the weighted strip product characterization, citing Sugihara's Lemma 4.3. Their factor is \(\tanh(\pi(x-a)/(4d))\) in a strip of half-width \(d\). In a second formulation, [Moussa, §3.1, Eqs. (3.2)–(3.4)](https://arxiv.org/pdf/1909.06911#page=7) gives Zolotarev's continuous symmetric-interval minimizers as elliptically transformed equally spaced points. For \(E=[1/T,1]\), \(F=-E\), the minimax over \(m\) positive real nodes of \(\sup_{x\in E}\prod_s |(x-s)/(x+s)|\) equals \(\sqrt{Z_m(E,F)}\). Squaring follows by reflection, and symmetric poles and zeros attain the unrestricted bound. The bounds in (3.4) give the same exponent \(-(\pi^2/2+o(1))m/\log T\) for small error. Neither a continuous maximum nor an exact strip minimax identity may simply be imposed on the finite integer targets. The discrete information sum and its localization in the note do real work.
4. **Müntz distances.** [Carothers, Lemma 10.2 and Theorem 10.4, pp. 102–104](https://fourier.math.uoc.gr/~mk/approx1011/carothers.pdf#page=108) gives the older von Golitschek product \(\prod_s|1-k/s|\) as a *uniform upper bound for monomial approximation*, and the classical exact Hilbert-space distance by a Gram determinant. The former is exactly the scalar product in the finite upper identity. Its occurrence is precedented. The entrywise same-sign residual and equality for the normalized finite rank weights, together with stable noisy stencils, are the more specific claims. The latter distance yields a short alternate proof of the obstruction below.
5. **Geometric samples, derivatives and Laplace inversion.** [Bardaro et al. (2022), §6.2, Theorems 18–19 and Corollary 2](https://publications.rwth-aachen.de/record/841128/files/841128.pdf#page=20) give exponential sampling, the geometric-grid Boas derivative formula and the Mellin Bernstein inequality. In their zero-weight convention the derivative is \(k\,d/dk\). The theory assumes Mellin band limitation, whereas the field in this note includes arbitrary finite grade profiles. [Bertero, Boccacci and Pike (1984), Eqs. (1.2), (1.5), (1.8), §§2–3](https://person.dibris.unige.it/bertero-mario/papers-PDF/LAPLACE-2.pdf#page=2) discuss log resolution and geometrically placed Laplace samples. They optimize conditioning in finite-dimensional inverse reconstructions. Our target is the transform curve itself under bounded observation errors.
6. **Exponential sums.** [McLean, Theorems 1–2](https://arxiv.org/pdf/1606.00123#page=5) uses log-spaced exponential rates to approximate a prescribed power law. Poisson summation produces a gamma multiplier for the relative quadrature error and separate truncation bounds. [Cao (2026), Theorem 4.7](https://arxiv.org/pdf/2604.07658#page=13) makes a geometric-spacing optimality claim for approximating \(t^{-\beta}\) on \([1,T]\) by exponential sums. Its target, admissible coefficients, and uncertainty model differ. Do not infer identical adjacent ratios from convergence of a log empirical distribution. A sequence of bounded alternating mesh distortions can have the same limiting distribution.
7. **The two cosine mechanisms.** [Olevskii and Ulanovskii, Lemma 1 and Theorem 3](https://arxiv.org/pdf/1106.0576#page=4) obtain the same cosine-from-a-peak bound and secant sampling constant for bandlimited functions. The strip proof in the note derives a usable effective frequency without hard band limitation. The lower peak is a scaling limit of [Tikhonov and Yuditskii, Theorem 1.1, Eq. (1.4)](https://arxiv.org/pdf/1809.09726#page=2). In their extremizer take the omitted arc \(s=2D/j\), argument \(bx/j\), and normalize at zero. Then
\[
\frac{T_{2j}(\sec(D/(2j))\cos(bx/(2j)))}{T_{2j}(\sec(D/(2j)))}
\longrightarrow\frac{\cosh\sqrt{D^2-b^2x^2}}{\cosh D}.
\]
The note also proves that the limit is a characteristic function with compact frequency support. That positivity is what makes direct gamma inversion cheap. The Remez bound by itself controls an entire excluded arc and does not require that a discrete budget set attain this extremum. The gap between \(\arccos c\) and \(\operatorname{arcosh}(1/c)\) at fixed intermediate \(c\) remains.
8. **LLM evaluation and fixed information.** [Gui et al., Lemma A.2](https://arxiv.org/html/2610.34375v1) already give the finite weights. [Dorner et al., revised Proposition 7](https://arxiv.org/html/2507.12399v3) establish failure of extrapolation to the infinite-budget limit from nearly matching early curves. [Dewasurendra, main theorem](https://github.com/andotheror/passk-forecasting-limits/blob/7611b0014e3c5c75d537f266350e895344bca095/main.tex#L87-L98) and [Singh and Singh](https://arxiv.org/html/2609.09245v1) address pass@k partial identification from fixed-depth binomial counts. Those count laws expose a prefix of moments of an arbitrary probability law. Here one chooses nonconsecutive noisy coordinates of the transform of a bounded rank profile. [Ettehad and Foucart, Theorem 4](https://foucart.github.io/publi/OR_Uncertainty_v2.pdf) covers the fixed-design optimal recovery formula. Reuse the existing bibliography keys `gui2026`, `rocbon`, `dewasurendra`, `singhpass` and `foucart`. Claims about a minimum number of *reports* should be kept separate from a minimum number of model calls or an experimental sample size.

## A short independent check of the product lower bound

Let \(r(t)=k e^{-kt}-\sum_s c_s s e^{-st}\). On \(L^2(0,\infty)\) the integral operator with kernel \(r(t+u)\) has norm at most \(\|r\|_1\) by the row and column integral bounds. Project its output off the span of \(e^{-st}\) for reported \(s\). Only the rank-one target survives, giving
\[
\|r\|_1\ge k\|e^{-kt}\|_2\,\operatorname{dist}_2(e^{-kt},\operatorname{span}\{e^{-st}\})
=\tfrac12\prod_s |(k-s)/(k+s)|.
\]
The unitary substitution \(x=e^{-t}\) sends \(e^{-kt}\) to \(x^{k-1/2}\), so the last step is exactly Carothers' Theorem 10.4. The order-statistic embedding in the note takes every bounded input function to a finite profile with the same response. Thus the discrete residual norm dominates \(\|r\|_1\) by testing the sign of \(r\). Taking the infimum and multiplying by the cube radius \(1/2\) proves the \(1/4\) obstruction. The note's all-pass filter proof provides explicit witnesses if needed.

## Checks and hypotheses in the original proof

* The rank-profile cube and balanced hypersimplex statements work for arbitrary population mixtures. When both half-valued anchors are known, represent them as exact constraints in the lower bound. A single strict list or a prespecified small number of prompts is a different feasible set. The exact-omission denominator ratio in the note checks out for both parities, including \(T=4\).
* The conditioning on the all-half path is sound for a deterministic query strategy with a worst-case cap on reports. Require rounding to nearest with a cell centered at \(1/2\) and take a strict contraction for boundary ties. Rounding to a different origin, choice of locations after observing the full curve, average-case randomization and confidence intervals involve other problems. Interpret \(\epsilon=0\) as exact observation.
* At \(\epsilon=\delta\) the argument explicitly covers missing \(k\ge3\). This suffices if both anchors must be printed. To cover any subset of exact anchors, add two cases. For missing 2 take \(h(t)=\tfrac12(1-2e^{-u})\) for \(u=t-2/3\ge0\) and zero earlier. Its response \(\tfrac12 e^{-2s/3}(1-s)/(1+s)\) vanishes at 1 and peaks in magnitude at 2. For missing 1 take \(h(t)=\tfrac12(1-\tfrac32e^{-u})\) for \(u=t-2\ge0\) and zero earlier. The response is \(\tfrac12e^{-2s}(1-s/2)/(s+1)\), zero at 2, equal to \(e^{-2}/8\) at 1 and bounded by \(e^{-6}/4\) for \(s\ge3\). Both peaks exceed the stated threshold. Scale as in the note.
* The finite interpolation identity uses weak signs even when some divided differences vanish. In the stencil proof the distance bound is needed only for \(h>1\). For literal rounding strictness follows from the slack before contracting a witness. The gamma modulus bound can also be read from [DLMF 5.4.3](https://dlmf.nist.gov/5.4.E3) and recurrence, giving \(|\Gamma(1+i\omega)|^2=\pi|\omega|/\sinh(\pi|\omega|)\).
* I found no substantive gap under the original leading-constant hypotheses. The coupling error is controlled only in the bulk. The original angular rounding bound assumes \(a\gg d^2/\eta\), which does follow under the original restrictions. Extending that proof verbatim would fail when \(n\) is comparable to or larger than \(\sqrt T\). The following argument handles that issue. The optional sinc predictor in the original note remains under its original assumptions.

## Strengthening the asymptotic theorem

Keep \(L=\log(1/\delta),\,c=\epsilon/\delta<1,\,\eta=1-c,\,n=L/\sqrt\eta,\,\theta=\arccos c,\,A=\operatorname{arcosh}(1/c)\) with \(A=\infty\) at zero. Suppose only
\[
L\longrightarrow\infty,\qquad U=\log(T/n)\longrightarrow\infty.
\]
Then
\[
\frac{1-o(1)}{\pi\min(\pi/2,A)}
\ \le\ \frac{m_*}{LU}\ \le\
\frac{1+o(1)}{\pi\theta}.
\]
For \(c\to0\) or \(c\to1\), the fraction of reports of any asymptotically optimal table in \([n e^{aU},n e^{bU}]\) tends to \(b-a\), for \(0<a<b<1\). These are the same leading constants but the operative log length is \(U\). If \(\log n=o(\log T)\), they recover the original statement. No sharp asymptotic claim is made for bounded \(T/n\).

### Exact continuation of the finite sample weights

Write \(z=(z_i)\) for a centered profile, \(\|z\|_\infty\le1/2\). For complex \(\zeta\) put \(w=e^\zeta\) and define
\[
P(\zeta)=\frac wT\sum_{i=1}^T z_i
\prod_{u=T-i+1}^{T-1}\left(1-\frac{w-1}{u}\right).
\]
The empty product is 1. Falling factorial cancellation gives \(P(\log k)=w_k z\) at all \(T\) integers, including zeros of individual weights near the end. This is an entire function of \(\zeta\), irrespective of \(T\).

Set \(W=\min(L,\sqrt U)\), \(r=\pi/2-W^{-1/2}\). On
\[
\log n+W\le\Re\zeta\le\log T-W,\qquad |\Im\zeta|\le r
\]
one has \(|P(\zeta)|=O(\sqrt W)\) with an absolute constant. Indeed, set \(R=|w|\), \(B=\Re(w-1)\ge R/(3\sqrt W)\) for large \(W\), and \(q=\lceil16R\sqrt W\rceil<T\). For \(u\ge q\),
\[
\left|1-(w-1)/u\right|^2
=1-2B/u+|w-1|^2/u^2\le1-B/u.
\]
The terms using only these factors contribute at most \((R/T)(1+2T/B)\) by geometric summation. Each remaining term includes the product from \(q\) to \(T-1\), bounded by \(\exp[-(B/2)\log(T/q)]\). Since \(\log(T/q)\ge W/2\) eventually, this is at most \(\exp(-R\sqrt W/12)\). All remaining factors together cost at most
\[
\exp\left(\int_0^q \log(1+2R/u)\,du\right)
\le \exp\left(2R[1+\log(1+q/(2R))]\right).
\]
The exponent is \(O(R\log W)\), so even multiplying the tail bound by \(R\) leaves a vanishing contribution. This proves the rectangle bound.

### Bulk sampling with no integer or coupling error

Set
\[
s=2L/W^2,\qquad h=\frac{2r\theta}{L+4\log L+12L/W^2}.
\]
Include the nearest integer to \(e^{jh}\) for each \(jh\in[\log n+2W,\log T-2W]\). These nodes cost at most \((1+o(1))LU/(\pi\theta)\). Suppose all reported centered responses satisfy the prescribed tolerances but \(|P(x)|>\delta\) at \(x=\log k\) in the smaller interval \([\log n+3W,\log T-3W]\). Apply the note's Green function argument to
\[
u(\zeta)=P(\zeta)e^{-s(\zeta-x)^2}
\]
in the rectangle with real part between the two grid cutoffs and imaginary part in \([0,r]\). Write \(M\) for the real-edge maximum of \(|u|\), so \(M>\delta\). On the rectangle \(|u|\le C=C_0\sqrt W\,e^{sr^2}\).

For completeness, the vertical sides require a boundary estimate. For any point on either side,
\[
|u|/M\le C_0\sqrt W\,\exp(L-2L+sr^2)=e^{-L+o(L)}.
\]
For heights \(y\ge1/2\) this gives \(G(u/M)=o(y)\), with \(G\) the Green function of the complement of \([-1,1]\) in the note. For \(0\le y\le1/2\), disks of radius \(1/4\) are inside the larger rectangle. The same estimate holds there with \(s(W-1/4)^2=2L-o(L)\) in place of \(2L\). Cauchy's estimate applied to \(\arccos(u/M)\), using its real value at height zero, again gives \(G(u/M)=o(y)\). The maximum principle therefore gives the same comparison as on the infinite strip,
\[
G(u(t+iy)/M)\le y\,\log(1+2C/M)/r .
\]

A real maximizer is at distance at most \(\sqrt{(L+O(\log W))/s}=(1/\sqrt2+o(1))W\) from \(x\), hence lies well inside the sampled interval. The nearest sampled log is within \(h/2+O(e^{-2W}/n)\), since integer rounding displaces a log by that much at most. Moreover \(h\asymp1/n\) and
\[
\log(1+2C/M)\le L+\tfrac12\log W+5L/W^2+O(1).
\]
The cosine argument at this sampled log is strictly less than \(\theta\) eventually. In fact \(e^{-2W}=o(W^{-2})\), so displacement is absorbed by the denominator slack in \(h\). Thus the sampled value has magnitude greater than \(M\cos\theta\ge\epsilon\). This contradicts the exact identity at that integer and \(|e^{-s(t-x)^2}|\le1\). No comparison of an additive approximation error with \(\eta\delta\) was needed.

### Boundary design, including very dense integer grids

At the lower end apply the universal stencils in §2 of the note only to \(k<n e^{3W}\). All targets are below \(T/2\) eventually. Shells through \(O(n)\) cost \(O(n)\), followed by \(O(W)\) shells costing \(O(n)\) each.

At the upper end cover \(T e^{-3W}\) through \(T\) by \(O(W)\) intervals \([a,3a/2]\), successively descending from the top. Write \(D=\lceil a\rceil\), \(E'=\lfloor3a/2\rfloor\), \(J=E'-D\), and
\[
d=\lceil \log_2(16/\delta)\rceil,\qquad
\kappa(v)=D+J(1+\cos v)/2,\qquad
\Delta=12\sqrt{d/J}.
\]
Uniformly \(J\gtrsim T e^{-3W}=n e^{U-3W}\gg d\). For each interval make two kinds of reports.

* Take a uniform angular mesh on \([0,\pi]\) containing both endpoints with spacing at most \(\sqrt\eta/(8d)\). Use the minimum number of equal subdivisions that works. Include **both** floor and ceiling of \(\kappa(v)\) at each mesh point.
* Include every integer whose angle is within \(2\Delta\) of either endpoint. This costs \(O(1+J\Delta^2)=O(d)\) by \(1-\cos v\le v^2/2\).

The combined cost per interval is \(O(d/\sqrt\eta)=O(n)\). Suppose an integer maximum \(M_0=\max_{D\le k\le E'}|w_k z|>\delta\) is attained at \(k_0=\kappa(v_0)\). It is unreported and \(v_0\) has distance at least \(2\Delta\) from the endpoints. The angular cell containing \(v_0\) supplies two measured integers bracketing \(k_0\). Use the inward roundings of its two images. Their angles also bracket \(v_0\), with separation at most the original mesh size. An equality to \(k_0\) would make it reported.

**Use a separate interpolant for this putative violation.** Choose any \(d\) distinct integer knots in \([D,E']\) including \(k_0\) and the two bracketing integers. Interpolate \((w_k z)/k\) and multiply by \(k\) to get a polynomial \(p\) of degree at most \(d\). These are proof knots, so the unreported target may be used. Each factor of the §2 product is at most \(1/2\). Hence the integer sup norm \(N\) of \(p\) satisfies
\[
M_0\le N\le M_0+\delta/32.
\]
The interpolant agrees **exactly** with the three values used for the final interpolation step.

**Local norm bound.** If \(p\) is nonconstant, it can exceed \(N\) in absolute value in at most \(d\) unit gaps, since each such gap contains a distinct interior critical point. The same bound is trivial for a constant. Apply [the classical real Remez inequality](https://arxiv.org/pdf/1809.09726#page=1) to the remaining set of length at least \(J-d\). This yields
\[
\|p\|_{[D,E']}\le N T_d((J+d)/(J-d))
\le N\exp(4d\sqrt{d/J}).
\]
The last step uses \(\operatorname{arcosh}((1+x)/(1-x))=2\operatorname{artanh}\sqrt x\) for \(x=d/J=o(1)\).

Use the trigonometric Chebyshev factor
\[
R(v)=
\frac{T_{2d}(\cos((v-v_0)/2)/\cos(\Delta/2))}
     {T_{2d}(\sec(\Delta/2))}.
\]
It has degree \(d\), satisfies \(R(v_0)=1,\ |R|\le1\), and has magnitude at most \(2e^{-d\Delta}\) outside circular distance \(\Delta\) from \(v_0\), since \(\operatorname{arcosh}(\sec t)\ge t\). Set \(Q(v)=p(\kappa(v))R(v)\), a trigonometric polynomial of degree at most \(2d\). At every point outside this angular neighborhood the Remez bound gives \(|Q|\le2N\). If its absolute maximum lies inside the neighborhood, the maximizing angle is at least \(\Delta\) from both endpoints. Inverting \(\kappa\) there, the closest integer image has angular displacement \(O(1/(J\Delta))=o(1/d)\). Indeed on a neighborhood of radius \(\Delta/2\) the derivative has magnitude \(\gtrsim J\Delta\), and \(J\Delta^2\to\infty\). At the integer image \(|Q|\le N\). The trigonometric Cauchy estimate in the note now gives \(\|Q\|_\infty\le(1+o(1))N\) in this case. In either case \(\|Q\|_\infty\le2N\).

Finally \(Q\) has magnitude \(M_0\) at \(v_0\) and magnitude at most \(\epsilon\) at both measured brackets. Linear interpolation on that angle interval, using \(\|Q''\|_\infty\le8ed^2\|Q\|_\infty\), gives
\[
M_0\le\epsilon+\frac{8ed^2(2N)}8\,\frac{\eta}{64d^2}
=\epsilon+\frac{e\eta N}{32}<\epsilon+\eta M_0\le M_0 .
\]
This contradiction proves the upper endpoint correction. Together both ends cost \(O(nW)=o(nU)\).

A shorter version works if \(\log L=o(U)\) by taking \(W=\min(L,\sqrt U)\) as above. Then \(J\gg d^2\) uniformly. Omit the extra endpoint reports, take \(R=1\), and use the angular displacement \(O(J^{-1/2})=o(1/d)\) at a continuous maximum to prove the norm bound. Retain the two inward brackets and target-dependent interpolation.

### Lower brackets and location of the reports

The upper bound gives \(m=O(nU)\) for optimal and nearly optimal designs. For fixed \(0<a<b<1\), work on \(I=[n e^{aU},n e^{bU}]\). Enlarge the exponents to \(a-\xi,b+\xi\) with fixed \(0<\xi<\min(a,1-b)\).

* When \(A\ge\pi/2\), one has \(n=O(L)\). The sum of the reciprocal weights of reported integers inside \(I\) is \(O(m/(n e^{aU}))=o(1)\). The product obstruction requires \((1-o(1))(b-a)LU\) information mass on omitted integers. A report outside the enlargement contributes \(O(U e^{-\xi U})\) there. Summing these exterior contributions gives \(o(LU)\). Each interior report contributes at most \(\pi^2/2\) by the discrete integral comparison.
* When \(A<\pi/2\), \(A\asymp\sqrt\eta\) and \(B_k\sim 2L/\pi\) uniformly in \(I\). Reported integers are already covered, and the peak construction covers each omitted integer by a log interval of radius \((1+o(1))\pi A/(2L)\) about some report. Adjacent log integers have separation \(O(e^{-aU}/n)=o(A/L)\). Covering the log interval therefore needs at least \((1-o(1))(b-a)LU/(\pi A)\) reports in the enlargement.

Letting the exterior margins shrink gives the global lower bracket. Apply the localized estimates to smaller interior intervals and the complementary ranges to force the claimed density whenever the two leading constants meet. This argument uses \(m/(n e^{aU})\to0\). It never requires \(m=T^{o(1)}\).

### How to position this in the paper

State the finite order theorem first. If space is tight, state the improved leading constants as a corollary in the common regime \(\log n=o(\log T)\) and give the stronger result and its proof in supplementary material. A short version can explicitly require \(\log L=o(\log(T/n))\), keeping \(n=T^{a+o(1)}\) attainable for many practically relevant precision trajectories. Cite the continuous strip and geometric-sampling results next to the constant. Explain why the finite integer response, the observed precision and arbitrary nonperiodic designs require additional arguments. Report width-32 and width-64 guarantees from checked finite certificates, independently of these asymptotics.
