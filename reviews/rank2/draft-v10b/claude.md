# Review: *When Does a Best-of-K Leaderboard Determine the Winner?*

**Core claim.** For best-of-K selection from a fixed, binary-graded answer pool, a short table of rounded accuracies can be checked exactly for whether it logically determines the winner at an omitted K. On 16 archived panels, interpolation always picks the right judge, but only a subset of choices is provably determined, and fewer still exceed prompt-sampling uncertainty.

## Summary

The paper separates three questions a reader may ask of a best-of-K leaderboard:

- **Prediction:** what interpolation picks.
- **Identification:** whether every evaluation consistent with the report has the same winner.
- **Sampling:** whether the lead exceeds prompt-resampling variation.

It builds on the finite-pool identity F_K = w_K·x, where x is the profile of mean grades by rank.

- **Theorem 1.** Profiles for any number of judges are jointly realizable on common binary answers with pass-count distribution h exactly when each profile satisfies Gale–Ryser-type prefix inequalities (Eq. 3).
- **Consequences.** Per-judge extremes can be attained simultaneously, so the worst-case decision loss has the closed form ρ_j (Corollary 2). Knowing coverage C = Pr(M>0) reduces to a box cap (Corollary 1).
- **Two fixed-row constructions on the real PPE rows:**
  - On GPQA, two score completions preserve all 208 rounded early columns and every tested pair, yet give opposite winners at K=32 (§2.2).
  - On IFEval, 185 within-row swaps per judge preserve every printed column and top answer but reverse the winner at K=23–30 (§4.3).
- **Retrospective audit (515 omitted sizes on 16 panels):**
  - Interpolation is correct at all 515.
  - A short table with exact F1 certifies 251. Adding coverage certifies 316, and the full histogram 377.
  - Only 2, 8 and 15 guaranteed leads, respectively, exceed a simultaneous bootstrap band.
  - Requesting the missing column would have changed no choice.
- **Further material:**
  - Audits of two published tables (§5).
  - Minimax column placement (Theorems 3–4).
  - A prespecified WMT22 transfer test, which failed.

## Strongest contributions

1. **A clean, checkable theory.** Theorem 1 reduces to bipartite degree realization (Ryser 1957).
   - Judges are coupled only through the shared histogram. This is what makes the sharp intervals computable per judge and makes Corollary 2 exact.
   - I checked the necessity and sufficiency argument. It is correct, given replication to clear denominators.
   - The adjacent-integer argument for μ-only and coverage-only disclosures is also correct, because min(m,r) is linear between adjacent integers for integer r.
2. **Hand-checkable certificates.** I reproduced several of them:
   - **GPQA, §2.1.** 2F31−F30 = x1 + (x2−x3)/496, since the rank weights are 961/496−465/496 = 1, then 1/496, then −1/496. The estimates are 48.15 and 47.46, the allowance is 100/496 + 0.015 ≈ 0.2166 pp, and the guaranteed lead is ≈ 0.2568 pp.
   - **GPQA, Appendix B.** The three-column identity with error 1/4960 + 7·0.005 = 171/3100 pp gives 0.5797 pp. This matches `verified_three.json`.
   - **M7, §4.1.** The coefficient at rank 2 cancels (w28,2 = 7/62 = (7/16)(8/31)), and the residuals sum to −3/32. PRM is bounded below at ≈ 76.0965 and Skywork above at ≈ 74.7719, a lead of ≈ 1.3246 pp, which equals 1242801/938240. With C ≤ 84% the lead is ≈ 1.154 pp.
   - **IFEval D vector, Appendix N.** ΣD = 0 and ΣiD_i = 0. The positive mass is 185, and the K=25 shift is ≈ 0.59 pp per judge, so the gap moves from 0.877 to ≈ −0.31.
3. **Honest empirical framing.** The paper states plainly that certification changed no interpolated choice, that the M7 example was chosen post hoc, and that the WMT22 transfer failed. It also distinguishes a guaranteed lead ℓ from the band b.
4. **Reproducibility design.** Verifiers use exact rational arithmetic, with primal witnesses and dual coefficients that do not need an optimizer. Hard-coded assertions in `decisions.py`, `sharp.py`, `crosscheck.py` and `census.py` match the numbers in the paper (515/264/260/183, 316/109/8, 377/80/15, 38/58).
5. **A useful negative finding on shape assumptions.** Only 16 of 120 measured rank profiles are monotone (§6, Appendix K). Readers therefore cannot simply assume good score ordering.

## Weaknesses (priority order)

1. **Practical payoff is essentially nil on the evidence presented (moderate–major, a matter of significance).**
   - Interpolation is 515/515 correct. The smallest printed winner gap is 0.06 pp, and requesting the column changes zero choices (§4.5).
   - The identification gap is therefore an existence result whose decision consequences never materialized.
   - The paper's recommendation for practitioners — release rank means or the full curve — is sensible, but it follows from Eq. 1 and needs no audit.
   - The motivating scenario (a reader with only a report) is plausible, but the paper offers no case where identification reasoning would have prevented an error.
2. **The ambiguity counts are driven by permissive witnesses (moderate; insufficiently qualified in the abstract and §4.2).**
   - The 264, 199 and 138 "winner can change" cells allow arbitrary non-monotone profiles and unbounded row replication, with a different panel from the original.
   - The variation-cap sensitivity (461 certified, Appendix K) suggests most ambiguity vanishes under mild regularity. The cap, however, is computed from the true profiles, so this cannot be used in practice.
   - The strongest alternative explanation is that gray cells reflect slack in the constraint set rather than fragility in leaderboards. Only two fixed-row reversals are shown, and they cross generators (GPQA) or ignore conditional score calibration (IFEval).
   - The framing is not false, but Table 1 and Figure 2 invite the reading "half of winners are fragile". Please say explicitly near Table 1 that the gray cells are limiting, replicated possibilities.
3. **The audited "short tables" are synthetic disclosures (moderate; misleading if unstated).**
   - §4.2 reconstructs exact finite-pool expectations at powers of two from per-slot scores. As far as the text shows, PPE does not print such tables.
   - Only §5 audits genuinely published numbers, and there a one-unit tolerance is assumed rather than known.
   - The title and abstract imply an audit of leaderboards as published.
   - Common practice reports Monte-Carlo best-of-K accuracy. For that setting the rounding-only model is inapplicable and the paper offers only "intervals covering sampling error".
4. **Clarity (moderate).**
   - The prose is extremely compressed, and key objects are used before definition: "indexed balanced pairing totals" (l.153), "exposure", "completion", "band b" versus pointwise d_K.
   - Six disclosure levels and three thresholds are interleaved.
   - Theorems 2–4 and the rubric and wording audits dilute the main line.
   - An ACL reader will struggle to extract the procedure.
5. **Sampling analysis (minor–moderate).**
   - The simultaneous band b is very conservative, taking the maximum over all pairs and sizes in a panel. The pointwise alternative is descriptive and selected from the data, as Appendix N acknowledges.
   - "ℓ > b" mixes a worst-case logical bound with an approximate statistical event. The ℓ−b statement is heuristic, not a coverage guarantee.
6. **Novelty relative to precedent (minor, uncertain).**
   - The ingredients are known: the finite-pool weights, Gale–Ryser, optimal recovery and Manski-style partial identification.
   - To my knowledge their combination for best-of-K reports is new. I cannot verify several 2026 citations (Dorner et al.; Wang et al.; Viola; Dewasurendra; Singh & Singh; Abdaljalil et al.).
   - The related-work section should state precisely what Dorner et al.'s "opposite limits" already establish.

## Questions for the authors

1. For the 264 table-only ambiguities, how many admit a witness at the original row count, or with nonincreasing profiles? Even an LP relaxation count would help.
2. Is there a disclosable shape statistic that a publisher could report cheaply, such as a variation bound on top ranks only? Would it recover most of the 461?
3. Which real leaderboards print exact finite-pool expectations, as opposed to sampled replays? How does the framework change for sampled reports?
4. Several components were not supplied: `verify_joint.py` (which contains `replay`, `freeze` and `best`), `derive.py`, `prefix.py`, `check_partial.py`, and the gzip certificate files. Do the swap checks in `verify_joint.replay` verify preservation of the conditional score multiset per pass count?
5. In Appendix J, is "frequency of the highest score" the frequency of the rubric's maximum level or of each prompt's observed maximum? The ≥125-tie bound depends on this.
6. In the GPQA completions, how many swaps cross generators? Does any completion exist that stays within generator?

## Suggestions for revision

- Lead with the practitioner-facing result: print the target K or the rank means, and otherwise run the provided auditor. Move Theorems 2–4 and §5.2 to the appendix.
- Add a definitions box (report, completion, certify, coverage, ℓ, b, d_K). Label Table 1 rows explicitly as "limiting, with replication allowed".
- State in the abstract that the 16-panel tables are constructed disclosures.
- Report a middle tier between the sharp replicated bounds and the two fixed-row constructions. For example, ambiguity under fixed n with monotone top-m ranks.

## Limitations and ethics

The Limitations section is candid and covers most of the above. It should add the synthetic-disclosure point and the inapplicability to sampled reports. I see no ethical concerns. The data are public, model scoring is local, and there are no human subjects. The statement "We have no evidence that those authors made a mistaken choice" is appropriate.

## Reproducibility

**What I verified from the text:** the GPQA two- and three-column certificates, the M7 coverage certificate, the IFEval D-vector invariants and the K=25 shift, and the decision counts and arithmetic identities (515 = 11·26 + 4·57 + 1; Table 1 rows sum to 515).

**What I verified from the supplied code, by reading only:**
- The assertions agree with the paper's counts.
- The dual bound in `histogram_check.outside` correctly implements Eq. 6 via exposure counts.
- The coverage reduction uses the adjacent-integer histogram.

**What I could not check:**
- I executed nothing.
- The LP coefficient files, census JSONs and certificate archives were not supplied.
- Fixed-row verification requires the pinned PPE files and the unsupplied `verify_joint.py`.
- Bootstrap replays need private caches.

## Most decisive check

The two GPQA calculations (Eq. in §2.1 and Appendix B) together with the Figure 1 completions decide the paper's central contrast: two late columns certify the winner, while sixteen early columns cannot.
- The arithmetic half I verified completely.
- The impossibility half rests on `verify_sixteen.py` replaying the saved swaps. Its logic is sound as written, but I did not run it.

## Scores

- **Soundness: 4.0.** The theory is correct as checked, the certificates reproduce, and the empirical claims are carefully scoped. Some verification depends on unsupplied code, and the relevance of the ambiguity counts is overstated by their presentation.
- **Excitement: 3.0.** The framework is clean and the fixed-row reversals are mildly surprising. The paper's own evidence, however, shows no decision impact, and the audience is niche.
- **Overall: 3.5 (borderline conference).** The work is technically careful, with unusually strong verifiability. It is held back by limited practical consequence, synthetic disclosures and dense exposition.
- **Potential after revision: 4.0**, if the paper is reframed around the auditor and the release recommendation, with clearer scoping of the gray cells.
- **Confidence: 4.**
- **Reproducibility: 4.** Exact verifiers and pinned inputs are provided. Raw scores and some scripts require external data.

**Oral potential.** The GPQA subtraction example would make a crisp talk hook, but the density and modest practical payoff make this better suited to a poster.
