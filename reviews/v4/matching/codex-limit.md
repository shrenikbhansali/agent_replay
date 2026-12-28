# When can a majority win under fixed row laws?

The note claims that a simultaneous conditional-margin optimization characterizes asymptotically attainable victory probabilities, and that binary scoring permits a simpler characterization under restricted dependence.

**Editorial priority: retain the unrestricted limit and the binary conditional optimality result; put the proposed restricted limit in an appendix unless the multiple-choice experiments demonstrate a consequential separation between the two limits.** The extension is mathematically sound under its stated hypothesis, but its practical interpretation needs sharpening.

## Summary and strongest contributions

The unrestricted argument converts a difficult optimization over joint files into a much smaller optimization over successful row masses. Its strongest feature is that **one set of masses must work against every rival simultaneously**. The minimax formulation makes this particularly transparent: checking individual rivals is insufficient, whereas checking all convex mixtures is sufficient for the conditional-mean relaxation.

The underlying scalar ingredients resemble familiar extremal-dependence and upper-tail aggregation arguments. I cannot establish priority for the precise multivariate formulation from memory. The contribution I would emphasize is the operational connection between a common-file ranking event, a computable relaxation, and an asymptotically matching construction.

## Technical checks and weaknesses, in priority order

### 1. The restricted limit works, but the positivity hypothesis matters (major interpretive issue)

The cleanest check is to write \(c_{ij}=b_{ij}-a_{ij}\geq0\). Then

\[
h_j(p)=h_j(0+)
-\sum_{i:q_i>0}c_{ij}(1-q_i/p)_+.
\]

This resolves the proposed zero-plateau concern. Once any positive-coefficient term becomes active, that term decreases the margin strictly with increasing \(p\). Starting strictly positive, a margin therefore cannot have a zero plateau. With finitely many rivals, the claimed threshold argument follows.

The second-moment calculation also survives scrutiny. Conditional independence of secondary draws eliminates conditional cross-covariances, and averaging conditional variances uses only the fixed bit marginals. The centered residual is not independent of winning, but Cauchy–Schwarz with the **centered** win indicator gives exactly the displayed bound. For a particularly clean upper proof, fix \(p\) above the threshold and independently thin any sufficiently probable win event to mass \(p\). A negative margin then contributes order \(-L\), overwhelming the order-\(\sqrt L\) residual.

However, dropping the hypothesis genuinely breaks the formula. Consider two rows, target grades fixed at 1 and 0 respectively, with one rival independently correct with probability \(1/2\) on each under secondary sampling. Then \(h(p)=0\) everywhere, yet the restricted victory probability is

\[
\Pr\{\operatorname{Bin}(2L,1/2)<L\}
=\tfrac12\left[1-\binom{2L}{L}4^{-L}\right]
\longrightarrow\tfrac12.
\]

The proposed positive-margin threshold would give zero. Include this example: it explains why the unrestricted theorem needs no analogous hypothesis.

### 2. The restriction is substantive, not synonymous with ignorance of rivals (major scope issue)

The mechanism permits arbitrarily coordinated target bits, potentially designed using the entire rival table. Conversely, an evaluator ignorant of rivals could coordinate within-grade choices across rows, which this mechanism forbids. Thus the theorem characterizes a **sampling architecture**, not an information-theoretic limit on target-only evaluators.

There is a useful strict separation even satisfying the positivity assumption. Take one binary row with independent target and rival correctness probabilities \(1/4\) and \(1/2\). The restricted margin is

\[
h(p)=\min(1,1/(4p))-1/2,
\]

giving threshold \(1/2\). Unrestricted gaps have probabilities \(1/8,1/2,3/8\) for \(+1,0,-1\), respectively, giving threshold \(3/4\). This example makes the extension considerably more informative than another matching-limit statement alone.

### 3. The binary conditional claim is correct, but its quantifiers are essential (moderate)

The common-uniform coupling proves simultaneous coordinatewise stochastic domination, provided within-grade draws preserve their **original conditional probabilities**, not necessarily uniform probabilities over options. Specify this explicitly.

Conditional independence across rows is indispensable. With two rows, each having \(q_i=1/4\), a permanently incorrect rival, and \(p=1/2\), the product high branch wins with probability \(3/4\). Coordinating high-branch bits so exactly one succeeds wins surely, preserving the same marginals with an all-failure low branch. This does not contradict the proposed asymptotic theorem.

### 4. Unrestricted limit (minor presentation issue)

The successful-mass averaging proof correctly yields \(H(p)\geq1/L\), and the shared-branch construction gives the matching limit for every fixed positive-margin \(p\). No interchange of supremum and limit is required. Explicitly distinguish this from finite attainability and from a guarantee at the threshold itself.

## Questions and revision priorities

- On the multiple-choice tables, how frequently does the positivity hypothesis hold, and how far apart are the two thresholds?
- Does the restricted construction explain finite victory probabilities, or merely establish eventual feasibility?
- Is the intended practical constraint independent within-grade resampling, or absence of rival information?

I would prioritize the separation example and these empirical diagnostics over additional general theory. The nonbinary reward-model results cannot themselves validate the binary theorem.

## Limitations, ethics, and reproducibility

The theoretical claims are independently checkable from the supplied text. The reported finite certificates and pending multiple-choice measurements were unavailable for verification. The distinction between attainable and likely outcomes is ethically important: coordinated presentation demonstrates benchmark vulnerability, not evidence that an evaluator actually manipulated results.

**Addition-specific assessment:** Soundness **4.5/5**; excitement **3.5/5**; confidence **5/5**; theoretical reproducibility **5/5**. The separation and boundary examples would make effective oral material. The extension merits preservation, but its claim on scarce main-text space depends on empirical relevance.