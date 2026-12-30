# Review: *Every Ranking from the Same Answers: How Opponents Change Reward Model Evaluation*

**Core claim in one sentence:** Keep every question, response, label, exposure count and side balance of a pairwise reward-model test fixed, and changing only which incorrect answer each correct answer faces can still produce every ranking of 13 models on PPE-GPQA. Under a uniform reassignment law, however, rankings are extremely stable, and the paper studies what this gap means for second-pass design, model selection and best-of-K reporting.

## Summary

The paper audits the supplemental pairwise-accuracy metric of Preference Proxy Evaluations (PPE). It first reproduces all 70 task accuracies from the archive (§2, Table 5). It then defines *legal assignments*: permutations of incorrect slots within a row that preserve side and the pair-repeat multiset. Using these, it proves the following:

- **GPQA (§3).** Every one of the 13! strict orders is attainable with a 5 pp lead for the winner, and 5 pp is sharp. Partial results hold on other tasks (Table 1). Fixing per-row committee difficulty as a multiset pins the winner.
- **Matched reference scores (§5).** With all 13 scalar scores matched exactly, all 720 orders of six LLM judges remain attainable on GPQA and IFEval.
- **Uniform reassignment (§6).** The probability of a leader change is about 1.4×10⁻⁶ on GPQA.
- **Second-pass design (§7).** A variance identity (Eq. 3) decides whether a second pass should mirror or re-match pairs. Re-matching helps scalar models but slightly hurts joint judges.
- **Downstream effects (§§8–9).** The paper studies downstream selection disagreement and a winner's-curse effect in best-of-K budget reporting.

## Strongest contributions

1. **Technically clean certificates.** The 13! construction is a genuine existence proof backed by independent integer verification and LP-dual upper bounds (App. B, I). The sharpness argument (lines 162–167) is short and correct: max(Eurus − Athene) = 139, and 12 distinct integer scores force second − last ≥ 11, so first − second ≤ 128 = 5.00 pp.
2. **A careful separation of possibility and frequency.** The paper does not oversell the adversarial result. Fig. 4 juxtaposes the sharp range with uniform dispersion, and §6 explicitly states the reference distribution.
3. **A useful negative control.** The difficulty controls show that the multiset ("Set") constraint pins the winner on every task, while per-row totals ("Row") do not. The Hakimi-orientation family (§4, App. C) shows that matching per-row committee totals does not identify ranks. This is a crisp, non-obvious distinction.
4. **Exemplary transparency.** The paper discloses chronology, failed searches, retrospective subgroups (§9, App. L), numerical fragility of judge scores (App. E, H, K), and frozen-before-scoring tests on new models (§4).

## Verification performed from the text

I regenerated the tractable arithmetic below. All of it is internally consistent; I found no arithmetic error.

**Section 3 construction and Table 6**
- Lead: (139 − 11)/2560 = 0.05.
- Count: 13 × 12! = 6,227,020,800 = 13!.
- Table 6 winner percentages: e.g., 1539/2560 = 60.12% and 1543/2560 = 60.27%.

**Section 4 Hakimi family**
- The listed fixed scores sum to 18,454.
- Summing Table 5's GPQA percentages × 25.6 gives about 18,453.5, matching the published total.
- Winner margin: 1436 − 1424 = 12.
- Subset checks: 2¹³ − 2 = 8,190.

**Other scale checks**
- §5: 458/10,240 = 4.47% and 88/10,240 = 0.859%.
- Table 7: the step-1 cost ⌈168.63⌉ = 169 matches the text.
- Table 8 (19 rows) matches §3 and Table 10.

**Uniform tails**
- GPQA: 2.19/0.47 ≈ 4.66 SD, roughly 1.6×10⁻⁶ under normality, consistent with the exact 1.41×10⁻⁶.
- IFEval: z ≈ 2.24, roughly 0.0125, consistent with 0.0117.

**Eq. 3**
- The Change derivation is correct. A uniform derangement makes σ(i) marginally uniform over columns ≠ π(i), which gives E[X_B(σ)|π] = (mB̄ − X_B(π))/(m − 1) and η = −1/(m − 1).
- The criterion "Change beats Mirror iff C > 0" follows. The difference in variance is mC/[2(m − 1)].

**Most decisive check available from the text.** For scalar models with B = A, the formula predicts a saving of exactly m/[2(m − 1)]: 62.5% for m = 5 (PPE) and 75% for m = 3 (RM-Bench). The reported 61.6% and 73.1% medians, with 75.0% on Safety (Table 16), match closely. Deviations are attributable to the right-hand tie rule. This confirms the implementation of Eq. 3. It also means the scalar check is close to tautological, which the authors partly acknowledge (line 464).

**Not verified (requires data or computation I did not have):**
- reproduction of Table 5;
- the integer witnesses;
- the uniform convolutions;
- all judge grids;
- the Monte Carlo results.

## Weaknesses (priority order)

**1. The headline existence result has a narrow threat model, and the abstract leads with it (Major; limited scope / misleadingly written, not false).**
- *What it requires.* Realizing arbitrary orders requires full score access and edits to roughly a third to nearly all of the rows (169 rows for a reversal; a median of 1,394 of 2,560 opponents for the §5 judge constructions).
- *How far into the tail it sits.* The attainable GPQA range (−9.69 to +14.53 pp) spans about ±25 uniform SDs.
- *What the authors say.* They have no evidence of manipulation (line 616), and random draws preserve the leader.
- *Missing calibration.* The paper never compares this freedom with other evaluator degrees of freedom of similar access, such as adversarial row subsampling or reweighting at the same edit budget. Without that comparison, readers cannot tell whether opponent assignment is unusually dangerous or simply another instance of "an adversary with scores can construct any test."
- *Abstract wording.* The abstract's "1.4×10⁻⁶" is conditional on frozen occurrence lists. Table 2 shows fresh-slot SDs about twice the reassignment SD, and prompt resampling would add more. The abstract should state this conditioning.

**2. Section 8's "what a user gets right" claim is not shown to be specific to pairing (Major; insufficiently supported).**
- *Near-tie confound.* The 25.6% winner disagreement on IFEval arises where the top two models are within 0.002 pp on the all-slot target (lines 384–385). Any perturbation will flip a near-tie. The 6.9% grade disagreement is then mostly a property of *which two reward models* differ, not of opponent assignment.
- *Missing baseline.* The natural comparison is winner and grade disagreement under resampling of selection prompts or bootstrap folds with fixed pairs.
- *Table 24 points to selection noise.* Direct selection on the target best-of-32 metric (63.06%) underperforms selection on released pairs (64.86%). This suggests prompt-level selection noise dominates opponent noise.
- *Interpretation.* Without the bootstrap baseline, the framing in the abstract and lines 488–516 overstates what pairing contributes.

**3. The Section 9 / Table 3 reversal is close to mechanical (Moderate; misleadingly written).**
- *Why the four models tie.* At K = 1 the reward model is irrelevant, so all four models share F = 56.15 by construction.
- *Why the reversal follows.* With F tied, both P − F and F − R are driven by the bumpiness of each model's best-of-K curve. Reversal between peak and fresh is then the expected winner's-curse pattern, not a surprising finding. The criterion in App. L acknowledges this.
- *Scope.* The subgroup is retrospective, no winner changes anywhere, and the section is only loosely connected to the paper's topic of opponents. I am also unsure from memory whether PPE reports the mean-of-maxima summary as a headline number; the authors' disclaimer at lines 1484–1486 is appropriate.

**4. Section 7 is classical, and its empirical effect is small and specification-sensitive (Moderate; limited scope).**
- *Novelty.* The identity follows from Hoeffding's permutation covariance (App. G).
- *Joint-judge finding.* Change raises variance by about 5%, but absolute SDs move only from 0.152 to 0.156 pp. The sign reverses on Safety, and App. H shows sensitivity to the tie rule (6/15 contrasts favor Change under softmax on RM-Bench).
- *Missing mechanism.* A likely explanation is that, on pairs where a judge is indifferent, position drives the choice, so residual credits satisfy B ≈ 1 − A and C < 0. Table 18's high flip rates support this. Stating it would make §7 predictive rather than descriptive.

**5. Fragility of the judge certificates is under-reported in the main text (Moderate).**
- *Appendix K findings.* Under numerical rescoring, only 13 of 720 complete orders survive on the first-gap designs. After an instruction change, only 4 survive on the every-gap designs. App. H also reports 25 sign changes in 1,152 single-input replays.
- *Why it matters.* This arguably reinforces the paper's thesis, but it means the §5 "720 rankings" certificates hold only for one exact numerical score array. Section 5 should say so.

**6. Presentation (Moderate).**
- *Density.* The prose is extremely compressed, and the main text relies on appendix definitions ("switch", Row/Set/Pos, Side/All, Fixed/Fresh). Several sections pose questions without stating the answer up front.
- *Focus.* Nine result sections dilute a strong core of §§2–6. The abstract is hard to parse on first read.

**7. Related work is thin (Minor).**
- *Missing literatures.* There is no discussion of classical paired-comparison and crossover design, or of optimal test assembly in psychometrics, both of which directly concern who-faces-whom.
- *Unverifiable citations.* I cannot verify the two 2026 citations (Fleisig et al.; Zheng and Yang) from memory, so I make no claim about them either way.
- *Novelty.* I am not aware of prior work certifying full ranking freedom under exposure-preserving re-matching for reward models, but I hold this with moderate uncertainty.

## Questions for the authors

1. At matched edit budgets (19, 110 or 169 rows), how much ranking freedom does adversarial row subsampling or reweighting give, compared with re-matching?
2. For §8, what are winner and grade disagreement under bootstrap resampling of selection prompts with the released pairs held fixed?
3. Why does Direct selection underperform Released selection on IFEval and GPQA (Table 24)?
4. Can you confirm that the C < 0 result for judges is driven by position-dominated indifferent pairs, for example by stratifying the residual covariance by Table 18's Flip status?
5. How prominent is the supplemental pair accuracy in PPE's own conclusions? Are any PPE headline metrics, such as pooled AUC, invariant to opponent assignment?
6. Under half credit, the 13! result is shown at unit spacing (App. B). What is the sharp margin under that rule?

## Suggestions

- Lead the abstract with the possibility/frequency contrast, and state the conditioning of the 10⁻⁶ figure.
- Move Appendix K's fragility results into §5.
- Add a prompt-bootstrap baseline to §8.
- Reframe Table 3 as a tied-F illustration, or drop it.
- Consolidate §§7–9 and use the space to explain the construction intuitively.
- Add the design-of-experiments literature to Related Work.

## Limitations and ethics

The Limitations section is candid and accurate about finite-array scope, non-independent rows, and reuse of the response pool. The dual-use risk (recipes for misleading tests) is real but modest, given the score access required. Withholding optimized comparison files is a reasonable mitigation. LLM assistance is disclosed. I see no human-subject concerns.

## Reproducibility

- *Strengths.* The data are public. Hashes, seeds (PCG64 221149, 551901, 552913), tie rules, the judge prompt and the scoring protocol are specified, and integer certificates are claimed to be solver-independent.
- *Limits.* No artifact was provided for this pass. The judge results depend on about 660k forward passes and are numerically fragile by the authors' own checks.

## Scores

- **Soundness: 4.0.** The proofs and identities check out, the verification design is strong, and the claims are generally hedged. Deductions are for the §8 attribution and the mechanical character of §9.
- **Excitement: 3.0.** Figure 1 is striking and the Row-versus-Set distinction is instructive. However, the core result is an existence claim under strong access, and the practical consequences turn out small (stable leaders, ~5% variance effects).
- **Overall: 3.5 (borderline conference).** This is rigorous, honest evaluation methodology with a narrow practical footprint and a diffuse presentation.
- **Potential after revision: 4.0**, if the paper is focused on §§2–6 and supplies the bootstrap baseline and the threat-model calibration.
- **Confidence: 4.** I checked the mathematics and arithmetic carefully, but I could not run the computations.
- **Reproducibility: 3.**

**Oral presentation potential:** moderate. The single-figure message (last place becomes first with identical answers) and the possibility-versus-frequency framing would present well. The current density would need substantial distillation for a talk.
