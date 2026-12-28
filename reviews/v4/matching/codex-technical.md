# Technical assessment: What one old decision does to a new test

The extension establishes that a performance-triggered refresh can systematically change measured model comparisons without inspecting alternative scores, and that protecting the triggering comparison can prevent this distortion under a specified random-start design.

## Assessment and main contribution

**I would make this the bridge in the original construction paper, not its lead argument or a separate paper in its present form.** It addresses a substantive weakness of the original result: the distance between extraordinary score-aware constructions and mechanisms that could plausibly arise without optimization. The proposed policy occupies a genuinely interesting intermediate position. It requires feedback, but neither a search over outcomes nor knowledge of the competing model.

The strongest contribution is the combination of a finite-sample identity, a directional theorem under identifiable structural assumptions, a counterexample at the boundary of those assumptions, and a practically implementable correction. The effect on the historical model itself is much less surprising than the aggregate signs initially suggest. The outsider analysis is consequently essential, not a peripheral robustness check.

## Technical audit and attempts at falsification

### 1. The sampling law and covariance identity are correct

For a legal vector \(u\) of uniform mass \(p(u)\), the win policy assigns it mass

\[
p(u)(1-A(u))+p(u)\bar A.
\]

The miss policy gives the complementary expression. These are normalized distributions, and their difference gives exactly the stated covariance identity. The derivation also works with fractional joint credits provided the historical bit has the specified conditional expectation and the proposal is independent. The distinction between randomized historical decisions and orientation-averaged final scores is important and correctly made.

The role-reversal identity and the factor \(n\) in the benchmark variance relationship check out for independent, equally weighted rows. The latter is not a general identity for an arbitrary macro weighting scheme. The note correctly restricts its interpretation.

The exchangeable-pair variant also checks out by symmetrizing the two directions of the transition. However, **uniformly choosing among legal neighbors need not produce an exchangeable pair** when neighbor counts vary. Any implementation of this variant must establish reversibility rather than infer it from the availability of reverse moves.

The independent refresh-rate control restores the target law. So does independently randomizing the complementary policy at each row. Randomizing once for the file generally changes the joint distribution despite preserving individual row marginals.

### 2. The rectangle theorem is sound, and the supplied counterexample is decisive

The permutation covariance normalization is correct. The rectangle argument actually needs only integrality of the historical rectangle and the absence of magnitude-two rectangles for the replacement model. Scalar nestedness supplies the latter. Identical incorrect occurrences have constant labeled multiplicity under unrestricted within-side permutations, so collapsing vectors introduces no unintended weighting.

The most decisive check available from the text is the four-position counterexample. Let \(X\) indicate that the first position receives bad slot 0 and \(Y\) that the second receives bad slot 1. The supplied scores give

\[
A=(2+X)/4,\qquad B-A=-Y/4,
\qquad D=\operatorname{Cov}(X,Y)/8.
\]

Among the twelve unrestricted vectors, both marginal probabilities are \(1/4\) and the joint probability is \(1/12\), yielding \(1/384\). Forbidding repeated pairs removes exactly the two vectors assigning both copies of bad slot 2 to the repeated correct slot. The remaining ten vectors have marginal probabilities \(1/5\) and joint probability zero, yielding \(-1/200\). **The counterexample works exactly.**

Thus a universal scalar sign claim for the actual PPE support would be false. The reported 780 positive aggregate contrasts are empirical, not a corollary of the theorem. The 45 rows with negative contributions deserve explicit treatment alongside the 424 affected rows.

The joint boundary is also real. For example, on two equally likely permutations let A's comparison matrix have diagonal credits \(1/2\) and off-diagonal credits zero, and B's have diagonal credits one and off-diagonal credits zero. The directed effect is \(-1/8\). Fractional orientation-averaged credits alone can defeat the scalar result.

### 3. The guarded correction is valid; its necessity has a precise scope

Conditional redraw given the queried opponent preserves the intended law because, conditional on the query and its pairing, both branches have the same conditional distribution. This requires that triggering depend only on that display and independent randomization, not on additional features of the assignment or proposal.

The stronger necessity proof in the 12:33 note is convincing. With unique correct slots, arbitrary scalar scores can isolate a single queried edge. Under win-triggered updating, that model can only lose accuracy when its unique hit is removed; no compensating gain is possible. Full support and positive query probabilities make any offending transition detectable. In fact, the necessity direction for the win rule does not require prior stationarity of the kernels. Stationarity is important for the stated sufficiency direction.

I would make the repeated-slot boundary concrete. Consider two positions on the same side with the same correct slot and two distinct incorrect slots. Let both query kernels deterministically swap the opponents. Under uniform starting assignments and uniform querying, every scalar model has the same average hit rate in either assignment. The trigger-averaged transition therefore preserves uniformity for every such model, although every executed swap changes the queried opponent. This defeats occurrence-level necessity even for **full distribution preservation**, not merely preservation of the historical mean. It does not contradict the weaker edge-survival statement.

State explicitly that the theorem concerns universal protection over arbitrary scalar score assignments, not necessity for the observed panel, for rankings alone, or for every conceivable adaptive procedure.

### 4. Deletion is an informative failed repair

Both decomposition identities check out. From the reported means, the implied queried-only contrasts are approximately \(+11.816\) pp for scalar models and \(+4.125\) pp for joint judges. These would be useful independent accounting checks against direct enumeration.

The negative dependence of distinct historical hits under unrestricted scalar permutations follows from sampling without replacement and nested hit sets. It does not establish universal negativity of the remaining-score contrast, especially under the histogram restriction. The predicted negative median and the subsequently observed unanimous aggregate signs should remain distinguishable.

The maximum-turnover construction is justified by the doubly stochastic coupling characterization within uniform protected classes. Its numerical advantage remains unverified here. Be explicit that the 12.6% improvement is relative to an **independent** unrestricted redraw, not the unrestricted optimum.

## Strongest skeptical interpretation

The central empirical phenomenon may largely be **selection-induced regression of the historical model's own measured accuracy**, rather than meaningful sensitivity of comparisons between competing replacements. Indeed, the reported own contribution of \(+1.259\) pp and shared contribution of \(-0.0465\) pp essentially reconstruct the entire mean effect. The outsider denominator also checks out:

\[
13\binom{12}{2}+6\binom52+
13\binom62+6\binom{13}{2}=1,581.
\]

No macro reversals among these comparisons and a scalar median shift of 0.025 pp substantially constrain the broader interpretation. They do not invalidate the mechanism when the incumbent itself is being compared.

The distinction from a literal incumbent file is sharper still. Conditional on a fixed old vector \(u\), the ordinary full-row contrast is

\[
(2A(u)-1)(\bar G-G(u)).
\]

Its sign is not guaranteed. Moreover, the win rule on that fixed row is distributionally equivalent, for the final assignment alone, to refreshing with an independent coin of probability \(A(u)\). The random-start result concerns correlation between that probability and the initially sampled assignment across possible histories. It is not evidence that a particular released file exhibits the same displacement. Neither the guarded stationarity theorem nor the exchangeable-swap theorem repairs that distinction.

**The discriminator** is a prospectively specified refresh of a genuinely fixed incumbent file, with independently established trigger and proposal rules, comparing the incumbent and an independently evaluated replacement, alongside outsider comparisons and matched non-feedback controls. Report absolute gap changes and strict-loss probabilities. A documented real collection procedure using comparable feedback would establish practical relevance more directly. The separately mentioned locked-release intervention cannot be assessed from its description here.

## What merits the main paper

1. **Include** the covariance identity, restricted scalar theorem and exact counterexample, with the GPQA and IFEval absolute probabilities. The latter is particularly informative because the change from 1.166% to 13.446% is substantial without relying on ratios of tiny probabilities.
2. **Include prominently** the own/shared decomposition, outsider null result, and distinction between expected-order reversals and realized winner probabilities. Report both complementary policies against uniform, not merely against each other.
3. **Include** the guarded correction and failed deletion repair. Put the necessity proof, repeated-slot example and optimal-turnover calculation in the appendix.
4. **Defer** the additional archive, checkpoint comparisons and extensive intervention variants unless they resolve a specific remaining objection. The existing prospective failure should remain visible.

## Evidence, limitations and reproducibility

The enclosed material permits verification of the principal algebra and small counterexample, but not the empirical enumerations, convolution tails, released-score reproduction, per-row signs or optimization certificates. The linked result files and implementation are not enclosed. Before publication, I would require auditable legal-vector counts, integer probability weights, strict-versus-tied outcome tables, and the promised independent flow and convolution checks.

The chronology appropriately identifies the scalar explanation as post hoc. These are overlapping comparisons on familiar finite arrays, not hundreds of independent replications. The principal ethical risk is attributing outcome-dependent curation to an existing benchmark without evidence of its collection process.

**Recommendation:** retain the extension as a focused mechanism-and-repair section. Its mathematical content is strong enough to improve the original paper materially. Its practical interpretation remains conditional, and the outsider evidence makes a narrower claim both more credible and more interesting than a general claim of ordinary leaderboard instability.