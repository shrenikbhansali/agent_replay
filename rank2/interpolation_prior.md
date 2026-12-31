# What can early best-of-K measurements certify?

**Assessment.** The sharpest angle is the joint result for all missing budgets on a finite grid and its failure for a single binary list. Extrapolation failure, optimal recovery by approximation and a quadratic budget horizon each have strong precedents. I found no paper proving the full combination below. This was a targeted search. [Additional BibTeX](interpolation_prior.bib) supplements the existing keys rocbon, gui2026 and pickgap.

## Nearest precedents

* [Dorner et al., ICLR 2026, Props. 4 and 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/f4d943fad13060f97dee47e5200367a8-Paper-Conference.pdf) derive best-of-N from the full ROC curve and base accuracy under fresh draws. Arbitrarily close performance at all finitely many early budgets permits opposite limiting accuracies. The [revision](https://arxiv.org/html/2507.12399v3) numbers these 5 and 7. [Sarkar and Baichoo, Thm. 4](https://arxiv.org/html/2609.40190v1) give statistical certification costs. [Gui et al., Lemma A.2](https://arxiv.org/html/2610.34375v1) and [Wang et al., App. A](https://arxiv.org/html/2612.02240v1) give finite rank weights. [Zhengtao Gui et al.](https://arxiv.org/abs/2610.25752) bound changes across budgets with incomplete logs under plurality voting.
* **Closest minimax result.** [Dewasurendra, July 2026, lines 87–98](https://github.com/andotheror/passk-forecasting-limits/blob/7611b0014e3c5c75d537f266350e895344bca095/main.tex#L87-L98) derives worst-case pass@k diameter equal to twice the best uniform polynomial approximation error for $x^k$, with transition at $k\asymp b^2$. Cite this named public manuscript. The [Zenodo metadata](https://doi.org/10.5281/zenodo.22061076) lists Anonymous. [Singh and Singh](https://arxiv.org/html/2609.09245v1) give sharp population intervals from the same binomial-mixture count law. Those measures are arbitrary probability laws. Here the unknowns are bounded rank grades. [Gravel](https://arxiv.org/abs/1403.3414) uses linear programs for finite-population discovery extrapolation from subsampled frequency spectra.
* [Prékopa](https://www.sciencedirect.com/science/article/pii/0166218X9090068N) studies discrete moment programs. [Subasi et al., Thm. 2 and Eq. 2.3](https://files.ele-math.com/articles/mia-12-46.pdf) review the determinant argument for common optimal bases under positive minors and nonnegative variables. The adaptation below handles upper bounds, zero minors and arbitrary omitted budgets. [Ettehad and Foucart, Thm. 4](https://foucart.github.io/publi/OR_Uncertainty_v2.pdf) directly imply the scalar minimax formula, including bounded error in the observations.

## Finite simultaneous envelopes

Write $j=T-\mathrm{rank}$, $W_{kj}=\binom{j}{k-1}/\binom Tk$, $F=Wx$ for $x\in[0,1]^T$. This box is attainable by arbitrary mixtures of binary lists. For any reported budget set $S$, every nonempty fiber $W_Sx=y$ contains two profiles simultaneously maximizing and minimizing, respectively, all unknown **signed** values $(-1)^{|\{s\in S:s>k\}|}F_k$.

Indeed, every edge direction is supported on a minimal column dependency of $W_S$ since the other coordinates are pinned by box constraints. Extend the dependent columns to $|S|+1$ columns of rank $|S|$. The signed cofactor vector is proportional to that direction, with zeros at the added columns. Its dot product with any missing row is the determinant with the missing row appended, up to a common sign. [Gessel and Viennot](https://www.sciencedirect.com/science/article/pii/0001870885901215) give nonnegativity after sorting these binomial minors. Hence all signed objectives move weakly together on each edge. At a vertex maximizing their sum no individual objective can improve, since an improving linear objective improves on an incident edge. Reverse signs for minima.

The worst-case diameter across reports for one target is $D_T=\min_c\|W_k-c^\top W_S\|_1$ by duality on differences $z\in[-1,1]^T$ with $W_S z=0$. The central fiber $x=\mathbf1/2\pm z/2$ attains it. Midpoint error is half the diameter. Independent report tolerances $\epsilon_s$ add $2\sum_s\epsilon_s|c_s|$ **inside** the minimum for worst-case diameter. Exact simultaneous extrema above assume exact observations.

## Prefix reports and a finite grid bound

For $S=\{1,\ldots,b\}$ and $b<k\le T$, put $m=b+1$, $n=k-1$, $r=\lfloor m/2\rfloor$. I obtain

$$
D_\infty=1+2\sum_{\ell=1}^{b}(-1)^\ell\cos^{2k}\!\left(\frac{\pi\ell}{2m}\right)
=2m\Pr\{\mathrm{Bin}(2k,1/2)-k\equiv m\bmod 2m\},
$$
$$
D_\infty\le D_T\le \min\left\{1,\ D_\infty+\frac{k-1}T,\ \left[\frac{(n-r)!(n+r)!}{n!^2}-1\right]^{-1}\right\}.
$$

1. The observed rows span polynomials of degree below $b$ in $j$. On $[0,1]$, the best $L^1$ approximant of this degree to $kt^{k-1}$ interpolates at the shifted zeros of $U_b$ by Bernstein's result in [Dryanov and Petrov, Thm. 2.4](https://doi.org/10.1155/2012/435945). The residual sign $s(t)=\operatorname{sign}U_b(2t-1)$ annihilates all lower degrees by sine orthogonality. Integrating $s(t)kt^{k-1}$ gives the cosine sum. Reflecting to a complete period and expanding the powers gives the binomial formula.
2. Embed the continuous witness by $z_j=E[s(U_{(j+1)})]$ for ascending order statistics of $T$ iid uniforms. A uniform subset has iid uniform values, so each moment is exact. Conversely integrate the approximating polynomial on each interval $[j/T,(j+1)/T]$. This gives a polynomial of degree below $b$ in $j$. The corresponding monomial integrals are maximum-bin probabilities for sampling with replacement. With $M$ distinct sampled bins their weights are $W_M$. A uniform $M$-subset of a $k$-subset retains its maximum with probability $M/k$. Hence the extra $\ell_1$ error is bounded by $2E(k-M)/k\le(k-1)/T$ using the number of colliding pairs.
3. Nested uniform subsampling preserves all earlier budgets, so $D_T\le D_k$. On a $k$-list the target is the top grade. Exact prefix equality makes the difference polynomial, indexed from the top, divisible by $(x-1)^b$. Apply [Krasikov, Thm. 3, Eq. 14](https://arxiv.org/pdf/math/0204317) for the factorial bound. This endpoint also inverts $\kappa_\infty(n,L)$ in [Borwein, Erdélyi and Kós 2013, p. 387](https://kosgeza.web.elte.hu/publications/387-396.pdf), following [their 1999 paper](https://doi.org/10.1112/S0024611599011831). Thus for $b\gg\sqrt k$ the diameter is $\exp[-\Theta(b^2/k)]$ uniformly in $T$, using the binomial term at distance $m$ and Stirling. For $k\gg b^2$ the alternating sum gives $D_T\ge1-2\exp(-\pi^2k/(4m^2))$.

## Strict binary lists

For one list let $Z(x)=\sum_j z_j x^j$. Then $\binom Tk\Delta F_k=[u^{k-1}]Z(1+u)$. Equal prefixes require a ternary-coefficient multiple of $(x-1)^b$. The [Borwein–Mossinghoff](https://doi.org/10.1080/10586458.2000.10504419) minimal degrees through $b=10$ are $1,3,6,11,15,22,30,41,48,61$ ([table](https://oeis.org/A059753)). Thus $T\le d_b$ identifies the entire list. Above this threshold a top flip exists by shifting a minimal polynomial. Prescribed class counts additionally require half the nonzero support to fit each class. Averaging $R$ arbitrary lists replaces height one by integer height $R$ after scaling.

**Even all indexed balanced matchings can agree.** Rotate the last four grades 0110 to the front, moving identities with them. Both lists below are balanced, so every equally exposed matching preserves its total. The reverse-rank difference equals $x^{T-1-\sum g}\prod_g(x^g-1)$. Its expansion at $1+u$ vanishes through degree $b-1$ and is strictly positive at every higher degree through $T-1$.

| T | Best first | Factors g | Same through | Gap at T/2 | Gap at T |
|---|---|---|---|---|---|
| 32 | 10001110101100001101011100010110 | 1,2,3,4,5,7,9 | 7 | 0.130931 | 1 |
| 64 | 1000111010101010100010111001110100010101010101110001011001100110 | 1,2,3,4,5,7,9,11,13 | 9 | 0.139448 | 1 |

**Counterexample to simultaneous binary upper endpoints.** For $T=13$ the first three numerators $(5,28,107)$ admit exactly 0101001000101, 0110000010110, 1000100101001. Their fourth numerators are 269, 289, 287 and fifth are 471, 541, 570. Different orders maximize these two budgets. The box proof cannot certify simultaneous attainability under an integer constraint.

I checked these examples with integer arithmetic, the counterexample by exhaustive enumeration, and the bounds on 455 small prefix cases plus 238 small arbitrary-budget fibers with synthetic linear programs.
