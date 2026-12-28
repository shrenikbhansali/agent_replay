# Technical review: Exact winner probabilities under fixed row marginals

The submission claims that, on a fixed GPQA preference evaluation, every one of 13 models can individually be made more likely than not to win outright, even when the distribution of legal assignments on every individual row is exactly uniform.

## Summary and assessment

This is a substantially stronger result than demonstrating that arbitrary deterministic leaderboards are attainable. It distinguishes preserving the distribution of individual evaluation units from preserving the distribution of an aggregate evaluation outcome. The proposed certificates combine a marginal-only upper bound with explicit constructions attaining that bound.

I find the mathematical argument sound, conditional on the reported certificates passing verification against the intended data. The most interesting contribution is the apparent **simultaneous attainability of a single-rival upper bound against all rivals**, separately for every target. This is not an automatic consequence of established extremal-dependence results.

**Statement I would defend to an area chair:** The supplement presents a mathematically convincing certificate framework for a striking failure of row-level distributional auditing, although the numerical sharpness claims require independent verification of the underlying finite instances.

## 1. Mathematical and implementation audit

### Upper bound and arithmetic

The proof is correct. Writing \(S=\sum_i X_i\), \(C=\sum_i c_i\), the pointwise inequality is

\[
(k-C)\mathbf 1_E\leq (S-C)_+
\leq\sum_i(X_i-c_i)_+.
\]

Nothing here requires independence. The implication from winning against every rival to beating the designated rival is valid; the converse is unnecessary.

The supplied GPQA threshold histogram gives:

- Number of rows: \(512\).
- Negative threshold contribution: \(-474\).
- Positive threshold contribution: \(149\).
- Total threshold: \(-325\).

Consequently, the denominator is \(326\), and the reported numerator yields

\[
\frac{2062481}{7560\cdot326}
=\frac{2062481}{2464560}
\approx83.6856\%.
\]

The lower-certificate arithmetic independently agrees:

\[
12653(121)+12654(42)
=1531013+531468=2062481.
\]

The required margins are also correct: rounding \(0.005,0.01,0.02\) times 2,560 decisions upward gives 13, 26 and 52.

Choosing thresholds using the proposed optimum is not circular. Any thresholds satisfying the inequality suffice, and `cut_bound` checks the resulting identity using rational arithmetic.

### Lower bound and quantifiers

The residual completion proof is exact. Each row has remaining mass \(1-p\), because every winning file consumes precisely one assignment on that row. Normalizing separately and taking a product distribution therefore gives a valid completion. Repeated files cause no problem.

The claimed quantifier order must remain explicit:

\[
\forall m\;\exists P_m:\quad
P_m(m\text{ wins strictly})>1/2.
\]

The same assignment file is evaluated by every model within a draw. The distribution changes with the target, not with the model being scored within that draw. The released leader is covered separately by the shared-uniform construction.

The reader-facing statement that a model's “loss probability” is computed on one random file is misleading. A file determines a loss **indicator**; its probability is a property of the joint law. Expected accuracy is unchanged relative to independent uniform assignment, not necessarily relative to the released file.

### A particularly revealing consequence

The most decisive additional check available from the text is to examine equality in the upper bound. At attainment, every nonwinning file of positive probability must satisfy \(X_i\leq c_i\) on every row. Otherwise the upper certificate would have positive slack. Thus the residual GPQA files must satisfy

\[
S\leq -325.
\]

The runner-up therefore either wins by exactly one decision against Athene or loses to Athene by **at least 325 decisions**, under the reported optimal construction.

Using the approximate expected deficit of 2.19 percentage points, the implied conditional mean deficit on losses is approximately 349 decisions, or 13.6 percentage points. This is internally consistent and explains how an inferior expected score can coexist with an 83.7% win probability. I would prominently report this distributional asymmetry.

### Checker inspection

`match.legal` appears exhaustive: it enumerates distinct within-orientation permutations and filters by the required pair-multiplicity profile. `assemble` correctly reconstructs displayed sides, and its strict comparison implements right-side score ties for ordinary finite scores.

`check_schedule` verifies actual expanded assignments, rather than trusting the balancing heuristic. Its measured counts, all-rival comparisons, and `check_masses` rational capacity checks are the appropriate safeguards. The shared-uniform interval calculation also correctly handles unequal interval lengths.

I could not inspect `ppe.load`, `ppe.choices`, the score matrices, compressed quotas, or the separate verification program. Consequently, I cannot independently confirm the reported excess numerator, schedule feasibility, model identities, other task maxima, independent-draw probabilities, or shared-uniform outcomes. The supplied checker makes these claims substantially more credible but does not establish them without those inputs.

## 2. Priority-ordered weaknesses

**Major — Practical interpretation of dependence.** The strongest skeptical explanation is that unrestricted, score-informed dependence permits an exceptionally coordinated lottery with little resemblance to ordinary benchmark generation. The extreme losing branch derived above reinforces this explanation. This does not invalidate the existence result; it limits what can be inferred about plausible evaluation instability.

The score-blind examples are valuable controls, but one particular prompt-shared coupling is not representative of all dependence localized to prompts.

**The single additional test I would prioritize** is a worst-case bound when the 303 prompt groups are independent but dependence within each prompt is unrestricted and score-informed. For example, bound the moment-generating function of each prompt's surplus by aligning its row-surplus quantiles, multiply across independent prompts, and optimize a Chernoff bound. This would establish whether a realistic restriction on coordination already rules out majority reversals, without requiring another benchmark.

**Major — Numerical auditability.** The central empirical contribution resides in the certificates, not the elementary inequality. The authors report a second verifier, but its independence and results cannot be assessed from this enclosure. In particular, `assemble` uses `match.support`; its additional legality checks establish that listed choices are legal, not independently that none are missing. Exhaustiveness is convincing by code inspection, but an independent enumeration remains valuable.

**Minor — Novelty and terminology.** The attribution to extremal dependence and quantile aggregation is appropriate. I would also describe the construction as finite marginal-constrained optimization with matching primal and dual certificates. I cannot establish historical priority for the particular certificate construction from memory. Avoid presenting the marginal inequality itself as a new theorem.

## 3. Presentation and revision priorities

I would **lead with the fixed-marginal result**. The deterministic \(13!\) construction is an excellent opening motivation, but attainability alone says little about probability. The contrast between approximately 1.4 overtakes per million and an attainable 83.7% strict championship probability is considerably more informative.

The incumbent-bit renewal result concerns adaptive evaluation rather than unrestricted coupling. It sounds independently interesting, particularly the reversal and conditional-redraw remedy, but its proof is not supplied here. I would not attempt three equally developed contributions in eight pages. Retain deterministic reachability as motivation and move renewal to separate work unless it directly supports a unified evaluation-design argument.

**Highest-priority revision:** Provide a compact, independently reproducible certificate audit for the headline GPQA instance, including pinned input identities, the exact marginal score tables, compressed witnesses, both verification paths, and the equality/slack diagnostics above. Distinguish verified numerical instances from the general mathematical guarantee.

### Questions for the authors

1. Does the second verifier reconstruct the legal support and original scores without importing the first verifier's implementation?
2. Are all compared scores finite, and are the reported runner-up identities unique under released totals?
3. How much coordination across distinct prompts is necessary for the reported reversals?

## Limitations, ethics and reproducibility

The fixed models, grades, slot identities and secondary metric appropriately delimit the result. The evidence does not establish actual manipulation or instability of the benchmark's primary utility measure. The manipulation potential warrants emphasizing transparent assignment generation, committed randomness and auditable sampling procedures.

### ARR-style assessment of the technical supplement only

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | 4/5 | Correct proof structure; numerical witnesses unavailable for inspection. |
| Excitement | 4.5/5 | Surprising separation between marginal fidelity and winner probability. |
| Overall technical contribution | 4/5 | A strong contribution conditional on certificate validation. |
| Confidence | 4/5 | High confidence in the argument, less in uninspected instances. |
| Reproducibility | 3/5 | Detailed checker supplied, but essential inputs absent here. |

My recommendation is to make this result the centerpiece of the revision. Its oral presentation potential is high: the fixed expectations, radically different championship probabilities and compensating catastrophic losses form a clear and memorable technical story. No overall manuscript recommendation is inferred from this supplement alone.