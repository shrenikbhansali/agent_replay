# Same Expected Scores, Different Winners: How Dependence Changes Model Rankings

**Core claim:** Holding every local comparison distribution fixed can leave all models’ expected accuracies unchanged while radically altering their probabilities of finishing first, even on an existing NLP evaluation.

## Summary

The paper studies distributions over evaluation files, conditional on fixed questions, answers, labels and model grades. Its principal example uses the supplemental pair-accuracy metric of Preference Proxy Evaluations (PPE). Within each question–generator row, the authors enumerate alternative pairings that preserve answer exposures, presentation sides and pair multiplicities.

On the GPQA panel, the authors report that InternLM2 20B finishes strictly first with probability approximately \(1.4\times10^{-6}\) under independent uniform draws. A deliberately favorable two-branch procedure using its own grades raises this probability to 65.01%, while an optimized coupling achieves a certified maximum of 83.69%. The paper also derives sufficient independence conditions for preserving the leader and proposes a diagnostic for individual evaluation files.

The appendices contain substantial additional results, including deterministic constructions realizing arbitrary rankings, a characterization under replication, adaptive evaluation renewal, and experiments with jointly scoring language-model judges.

**Assessment:** This is a compelling and technically unusually careful evaluation paper. I recommend conference acceptance. The central result is genuinely surprising, and its evidentiary basis is substantially stronger than a demonstration that an optimizer can find an unfavorable benchmark instance.

## Strongest contributions

1. **An informative distinction between expected performance and winning probability.** The three-question example (lines 28–37) is an excellent introduction. The real-data result demonstrates that the distinction can be quantitatively enormous even when the models share every realized comparison. Figure 1 communicates the mechanism particularly well.

2. **Sharpness rather than merely adversarial feasibility.** Equation 2 supplies an upper bound over *all* allowable couplings, while the winning schedules must satisfy every rival constraint simultaneously. The distinction is consequential: Athene 8B on IFEval can defeat each opponent with majority probability under separate laws but cannot do so against the entire field (lines 253–263; Appendix B.2). This is a particularly good example of why optimizing pairwise contrasts alone is inadequate.

3. **Meaningful negative results and controls.** The same coin rule fails emphatically in six of ten panels; expansion to sixteen reward models eliminates alternative majority winners; and changing the judging instruction essentially removes the GPQA coin effect. These results materially constrain the interpretation. The within-prompt coordination bound is another valuable control because it addresses a natural source of dependence rather than an arbitrary adversarial distribution.

4. **A constructive account of prevention.** The limited-independence argument and explicit sampler in Appendix C turn the observation into a concrete evaluation-design result. The paper correctly distinguishes a guarantee about a procedure from a check on an observed file.

Regarding novelty, the closest precedents I know are the extremal-dependence and aggregation literature represented by Puccetti and Wang and Blanchet et al., and NLP work on evaluation instability under instance-level randomization and benchmark recomposition (§7). The mathematical ingredients of the upper bound and moment method are established. What appears distinctive is the combination of fixed local evaluation laws, simultaneous leaderboard events, attained finite-data extrema and quantitative sufficient independence conditions. I am less certain about priority relative to the most recent leaderboard-manipulation literature.

## Technical assessment and decisive checks

The most decisive check available from the supplied material is whether the sharp GPQA result actually joins a valid universal upper bound to a feasible distribution of the same mass.

Let \(D=S_B-S_A\). On a strict first-place event,

\[
\sum_i(X_i-c_i)_+\ge D-\sum_i c_i\ge 1-\sum_i c_i.
\]

Consequently Equation 2 is valid without independence. The threshold frequencies at lines 746–749 sum to 512 and their weighted sum is indeed \(-325\). The reported numerator then gives

\[
\frac{2,062,481/7,560}{326}
=\frac{2,062,481}{2,464,560}.
\]

Independently, the two schedule masses give

\[
12,653(121)+12,654(42)=2,062,481.
\]

The supplied first-row quotas in `winners/gpqa_10_1.json` also illustrate the capacity check correctly: an option used 1,260 times in both schedules receives exactly \(1260(121+42)/2,464,560=1/12\).

The equality argument is sound. Attaining the bound forces zero slack almost surely, hence a gap of exactly one on winning files and at most \(-325\) on all remaining files. Using the mean gap of \(-424409/7560\) recorded in `file_rates.py`, the implied mean loss is approximately 349.23 decisions, in agreement with line 243. This is a necessity result, not a peculiarity of the decoder.

The coin construction also checks out algebraically. Mixing its two conditional option probabilities recovers the original marginal exactly, and the reported branch means give approximately \((2(0.83)-8.24)/3=-2.19\) pp. The simultaneous-event bounds in Appendix B correctly avoid assuming independent rival outcomes. The weighted spoiler-event argument at lines 133–142 is valid.

Finally, Equation 3 follows by expanding moments into products involving at most \(t\) distinct rows. The rational majorant checks described in Appendix C and implemented in `limited_draw.py` are appropriate. Appendix D's vertex-rounding argument and replication limit also appear correct, including the use of strict positivity in Equation 6.

**What I could not verify:** I did not execute the programs, retrieve PPE, regenerate the complete coefficient distributions, decode the omitted quota matrices, or check all individual winning-file margins. Thus the arithmetic above validates the proof structure and reported aggregate consistency, not the underlying empirical certificates in their entirety.

## Weaknesses, in priority order

### 1. Moderate — The strongest practical interpretation remains insufficiently supported

The most persuasive alternative explanation for the headline effect is deliberate alignment with a known target's scoring peculiarities, rather than dependence of the kind likely to arise in ordinary evaluation engineering.

The manuscript largely recognizes this. In particular, the independent-prompt bound is only 0.03157%, the score-blind shared quantile leaves the leader first, and none of the 17 alternative-model substitutions produces a majority (Table 1; lines 195–201 and 293–302). The frozen-rule results under a new instruction further reinforce this interpretation.

These observations do not weaken the existence theorem. They do weaken any inference that unspecified or correlated randomization *ordinarily* threatens an evaluation's winner. The practical relevance is strongest for discretionary, score-aware evaluation design and auditability. I would give that distinction greater prominence in the introduction and conclusion.

### 2. Moderate — The abstract conflates question-level and row-level marginals

Lines 2–5 say that the labs draw from the same distribution of comparisons “on each question.” However, the 512 GPQA rows represent 303 distinct prompts, and the preserved distribution is for each **question–generator row**. The shared coin can change the joint distribution of comparisons across generators answering the same question.

Preserving the complete per-prompt joint law is a stronger restriction. The within-prompt result in §3 addresses a different question: it allows arbitrary dependence inside prompts while requiring independence *between* prompts.

The formal definitions are clear, but the abstract's wording is misleading under a natural interpretation. A prompt-level version of the coin experiment would be especially informative, though correcting the wording is sufficient for the present theorem.

### 3. Moderate — Uneven independent reproducibility beyond the central scalar result

The public scalar claims have excellent verification paths. The new neural measurements are less independently recoverable.

`scope.zip` supplies option-score matrices from which many downstream claims can be checked without inference. However, validating that these correspond to the stated model decisions requires additional information and computation. Appendix T reports 25 sign changes in 1,152 unpadded checks, and Appendix V reports 2,689 changes in the numerical replay. Exact software, checkpoint revisions, batching and inference settings are therefore scientifically consequential.

Appendix U commendably explains the limits of the grouped calibration verifier. The supplied `audit_joint.py` cannot prove individual assignment feasibility from grouped totals alone. The aligned scalar and joint option matrices appear sufficient for an independent feasibility search conditional on those matrices; documenting that route explicitly would improve the artifact substantially.

### 4. Minor — The proposed diagnostic is useful but unnecessarily indirect for winner preservation

The separate model-total bands in §6 are valid conservative diagnostics. Nevertheless, their loss of a GPQA guarantee after adjustment across 95 totals is partly a consequence of the statistic chosen, not an intrinsic limitation of file-level auditing.

The paired gap distributions are already computed. A predeclared diagnostic using lower tails of leader–rival gaps would account directly for the common-file dependence between model scores. Indeed, `scope.zip`'s README reports a summed independent upper bound of 0.02535 on losing strict first across all ten panels. This suggests that a more direct winner-focused diagnostic could be substantially stronger.

This does not invalidate Table 9; it limits what should be inferred from its inconclusive entries.

### 5. Minor — The appendices obscure the hierarchy of contributions

Appendices N–O on adaptive renewal and R–S on second-pass design contain enough distinct theory and experimental material for substantial separate studies. Both change aspects of the primary estimand. The paper acknowledges these changes, but the resulting 42-page manuscript makes it difficult to distinguish essential supporting evidence from exploratory extensions.

A short appendix roadmap identifying which results establish each main claim would help considerably.

## Questions for the authors

1. If the independent product distribution of all generator rows belonging to a single prompt must itself be preserved, how much of the GPQA reversal survives cross-prompt coordination?
2. What are the GPQA winner probabilities under shared permutations ordered by original comparison position rather than slot identifier? `row_draws.py` appears to implement both conventions.
3. Can the authors provide a direct calibration-feasibility verifier consuming the bundled `original_*` and `joint_*` option tables, together with an explicit check of their common option indexing?
4. Would gap-based acceptance regions retain a stronger simultaneous guarantee than the individual-score regions in Table 9 at the same familywise error level?

## Reproducibility and revision suggestions

Static inspection supports a high reproducibility assessment for the principal findings:

- `winners.zip` separates numerical search from deterministic verification, checks exact rational capacities, reconstructs individual files and evaluates all rivals.
- `scope.zip` provides an independent GPQA parser and probability calculation, a reusable file diagnostic, majority certificates and limited-independence checks.
- `supplement.zip` provides separate search and verification paths for the deterministic switch construction.
- `feedback.zip` contains genuinely distinct calculations of the adaptive-renewal results, including explicit enumeration checks.

The packet deliberately excerpts large arrays; I do not treat that presentation choice as evidence that the full archives lack them. I could not verify archive hashes or run negative tests.

I recommend adding a claim-to-command index, exact neural inference provenance, and explicit runtime guards against disabled assertions in the principal certificate scripts. In particular, `assert __debug__` in `verify_winner.py` disappears under Python optimization and is not itself an effective guard.

## Limitations and ethical considerations

The limitations section is unusually candid about exploratory selection, overlapping panels, fixed grades, prompt sensitivity and the distinction between pair accuracy and downstream utility. Appendix Q further shows why improved estimation of pair accuracy need not improve model selection utility.

The constructions could enable deceptive benchmark presentation. The authors appropriately disclose this risk, provide defensive procedures, avoid alleging misconduct by PPE and state that no constructed test was submitted publicly. I see no overriding ethical objection.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Convincing mathematical arguments and unusually strong certificate design; some measurement-dependent extensions remain less independently verifiable. |
| Excitement | **4.5/5** | A memorable, quantitatively striking result with useful implications for evaluation methodology. |
| Overall | **4/5** | Conference-quality contribution as submitted. |
| Confidence | **4/5** | High confidence in the central reasoning; limited by static inspection and unavailable full numerical inputs. |
| Reproducibility | **4/5** | Excellent public scalar reconstruction and conditional numerical audits; incomplete end-to-end neural measurement reproduction. |

**Current recommendation: Accept at the conference level.** The central result warrants publication independently of the more exploratory appendix studies.

**Potential after revision:** Borderline award consideration if the authors sharpen the evaluation-design interpretation, resolve the question-versus-row ambiguity, and strengthen the independent measurement audit.

**Oral presentation potential:** High. The opening example, Figure 1, the sharp maximum and the necessary pattern of narrow wins and severe losses form an unusually effective technical narrative.