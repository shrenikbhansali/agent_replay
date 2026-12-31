# Review: "Which Reward Model Wins at 32? What Leaderboards Can Certify"

**Core claim.** Pairwise and short best-of-K summaries of fixed reward-model scores do not determine the best-of-K winner at omitted budgets. Exhaustive balanced pairing identifies only F₁ and F₂. A linear-programming / optimal-recovery audit can certify, or refuse to certify, a choice from a short table, and better-placed columns certify more choices.

## Summary

The paper studies finite-pool best-of-K accuracy F_K, written as a weighted sum of mean grades at each rank (Eq. 1).

- **GPQA constructions (PPE).** On the PPE GPQA subtask the authors build adversarial "completions," meaning alternative scores on slots outside the displayed pairs.
  - Rematching opponents can induce any order of the 13 judges on pair accuracy (§2.1).
  - Score exchanges can induce any order at K=32 while preserving pooled per-grade calibration and every balanced pair total (§2.2).
  - Two completions match all 208 rounded cells F₁–F₁₆ yet pick opposite winners at 32, each by 2.25 pp (Fig. 1).
- **Theorem 1.** Characterizes exactly which averages are identified from all balanced pooled pair totals: aC(y) + b([y]). Among the F_K, only F₁ and F₂ are identified.
- **Section 4.**
  - Two near-endpoint columns certify the GPQA winner.
  - An interval/LP reader with a minimax-regret rule is proposed (§4.2).
  - Theorem 2 gives the deterministic 2B decision bound and the randomized 2(1−1/J)B bound.
  - Theorem 3 gives minimax-optimal column placements.
- **Empirical work (§§5–6).**
  - A census of 589 judge pairs across 16 panels.
  - Held-out and prospective tests on MATH and WMT22.
  - Audits of two published tables.

## Strongest contributions

1. **Clean identification result.** Theorem 1 and its proof (App. C) are tidy. The circular-word argument recovers per-row circles modulo N from differences of tests that differ on one row. The rotation argument then forces any identified f to be affine in C on each circle. I checked:
   - the rotation increments: −N for moving a leading pass, +P for a leading failure, with P·d₁ + N·d₀ = 0;
   - the affine-weights corollary via C = Σ(T−i)yᵢ − C(P,2).

   Both are correct. The F₂ row contribution (C(P,2)+C)/C(T,2) is also correct.

2. **Verifiable constructive counterexamples.** The constructions are explicit and paired with standard-library checkers against hash-pinned public files. That is unusually strong evidence for existence claims.

3. **Practical, cheap remedy.** Publish mean grade by rank, or columns near the target budget. The §4.1 example makes the point vividly.

4. **Correct decision-theoretic framing.** Theorem 2 is correctly argued. I re-derived the randomized bound: the loss is at most c_i − Σp_j c_j + 2B(1−p_i), which is at most 2B(1−Σp_j²), which is at most 2B(1−1/J).

5. **Unusual candor.** The paper states plainly that winners rarely change in practice, reports failed prespecified tests (WMT22 replication, GaoKao, App. M null trial), and separates finite-set certification from population transfer (ρ_j + 2b, §4.2).

## Verified from the supplied text

- **Eq. 1** is the standard rank-weight formula. F_T = x₁, F₁ is the pass rate, and the weights sum to one.
- **§4.1 identities.** w₃₀ = (465, 30, 1)/496 and w₃₁ = (31, 1)/32 give 2F₃₁ − F₃₀ = F₃₂ + (x₂−x₃)/496 exactly. With w₂₉ = (4495, 435, 29, 1)/4960, F₂₉ − 3F₃₀ + 3F₃₁ = F₃₂ + (x₄−x₃)/4960.
- **§4.1 numbers.**
  - Extrapolated centres: 48.15 / 47.46 and 48.14 / 47.45.
  - Certified leads: 0.69 − 2(0.2016 + 0.015) ≈ 0.2568 and 0.69 − 2(0.02016 + 0.035) = 1797/3100 ≈ 0.5797 pp.
  - The runner-up bound of 45.91 / 45.92 matches the `verified_three.json` columns.
  - This is the most decisive check available from the text, and it holds.
- **§2.1 arithmetic.** 139 − 11 = 128 and 128/2560 = 5%. The sharpness argument is valid: requiring 11 unit separations between runner-up and last leaves at most 128.
- **§2.2 arithmetic.**
  - 157/6 units = 3925/768 ≈ 5.11 pp.
  - The adjacent gap is 1/6, from fractional parts {0, 1/2, 5/6}.
  - 43 swaps suffice (246→203 and 198→241).
  - The two-row exchange table is correct.
  - Completions A and B give 11.5/512 = 23/1024 ≈ 2.246 pp.
- **Counts.**
  - 589 = 390 + 24 + 30 + 136 + 6 + 3 judge pairs.
  - The Table 3 crossings sum to 64.
  - 247 = 255 − 8 omitted Abdaljalil budgets; 900 = 15 × 60 for Wang et al.
  - C(63,10) ≈ 1.278×10¹¹.
  - D_P + D_O − D = 27.64 (App. D).
- **Appendix B.** The focal-row loss w₁ + w₂ₚ₋₂ − wₚ₋₁ − wₚ > 0 follows from convexity of w_K for K ≥ 3.
- **Supplied code (inspection only; I did not execute anything).**
  - `verify_gpqa.py` implements the right-tie rule correctly.
  - Rematchings preserve side and repeat histograms.
  - The common-shift tolerance in `owner` is harmless because all non-beneficiaries shift equally.
  - The frozen slot set equals the slots used by any rematching, which is what makes "(13!)² combinations" valid.
  - `reader.dual` produces valid outward bounds for any rational coefficients.
  - Evidence JSONs agree with the manuscript numbers (4,330/4,445 slots, 48/50 swaps, 1.408×10⁻⁶ and 1.513×10⁻⁶ overtake probabilities).

**Not verified (needs data or computation I did not have):**
- Running the GPQA checkers on the pinned archive.
- The Theorem 3 finite certificates (497 and 1,582 leaves; modules `ten_exact`, `rotation_risk`, `receipt`, `rubric5` were not supplied).
- The Table 1 radii.
- The Appendix F hex example.
- The masked-panel tables (Table 2, Table 4).
- All MATH, AceMath and WMT22 empirical numbers.

## Weaknesses (priority order)

**1. The link from theory to practitioner value is weak (major).** The headline constructions are adversarial existence results. The paper's own evidence says the problem rarely bites:
- the pair leader wins at 32 on all five PPE tasks;
- a random rematching overtakes with probability about 1.5×10⁻⁶;
- 525 of 589 pairs never cross, and no crossing clears a bootstrap band;
- linear and log interpolation and "keep the leader at two" lost nothing on every math panel (§6.2, Fig. 3).

The one case where the certifying machinery acted under a vacuous bound (WMT22, alphabetical fallback) lost 7.79 pp. The paper then recommends abstaining or interpolating. As a result, no data in the paper show the certified rule improving a decision over naive interpolation. The value demonstrated is calibrated *confidence*, which is real but narrower than the abstract implies.

**2. The uncertainty comparison is not decision-relevant (moderate).** §6.2 compares single-judge reporting half-widths (median 3.94 pp) with single-judge prompt bands (median 6.08 pp). Winner choice depends on *paired* gaps, and paired prompt uncertainty is typically much smaller because judges share prompts. The conclusion acknowledges this is open. However, the abstract's "eight of 120 profiles" sentence reads as if it answers the practical question. This claim is misleadingly placed rather than false.

**3. Scope of the certificate (moderate, partly acknowledged).**
- Certificates hold for the evaluated answers only. Transfer needs ρ_j + 2b, and b appears to dominate.
- The Abdaljalil audit certifies their analytic "Predicted" column, which already disagrees with their observed replay at K=4 (§6.1). "Resolve 246 of 247 omitted winners" should say *of that quantity*.
- Theorem 3's minimax criterion takes the worst case over arbitrary [0,1] rank profiles (any rational profile is realizable). This may be quite conservative relative to panels with a known pass-count histogram. It also targets curve error rather than paired decision loss.

**4. Model mismatch in Theorem 1 (minor–moderate).** Theorem 1 concerns exhaustive balanced pooled totals with strict scores. Real leaderboards reveal individual sampled comparisons, and reward-model scores tie; sufficiency fails with ties (App. F). The paper handles this correctly: the negative result for PPE rests on the §2 constructions, not on the theorem. The intro sentence "We prove that even exhaustive balanced pairing totals…" should state these assumptions.

**5. Presentation density (moderate for an ACL audience).**
- Results are stated in compressed prose; for example, "Result 1" has no formal statement of the disclosure model.
- Some key objects are defined in passing: report, completion, legal choice, switch row.
- §5 interleaves prespecified, post hoc and exploratory analyses.
- The paper carries too many threads (call caps in App. M, held-out opponent sensitivity, monotone envelopes).
- "Both winners can lead by at least 5 pp" mixes pair accuracy (5.00) with F₃₂ (5.11).

**6. Reproducibility gaps (minor).** Several checkers named in `release_check.py` and the masked-panel certificates were not supplied. Some cited datasets and 2026 preprints I cannot assess.

**False claims found:** none.

## Questions for the authors

1. What is the reporting-bound half-width on **paired winner gaps**, compared with a paired prompt-bootstrap band on the same gaps, for the 120 profiles?
2. Is there any masked panel or budget where the minimax recommendation beats both interpolation and "keep the leader at two"? If not, what decision does certification change?
3. How much do the intervals shrink if the reader also knows the pass-count histogram, which is cheap to publish, without monotonicity?
4. Why minimize worst-case curve error in Theorem 3 rather than worst-case decision regret for differences of two profiles? Do the optimal grids change?
5. For Abdaljalil et al., do the 245/246 certifications survive if the "Observed" replay columns are used with explicit simulation intervals?
6. Why do T ≈ 13–15 on WMT22 defeat all designed grids? Is this inherent at small T with three columns?

## Suggestions

- Lead with Theorem 1, the §4.1 example and the reporting recommendation. Move App. M and the held-out opponent analyses out of the main narrative.
- Give Result 1 a formal statement with the disclosure model spelled out.
- Rephrase the abstract to separate existence results from empirical frequency, and to qualify "246 of 247" and "eight of 120."
- Add the paired-gap uncertainty comparison.
- State the strict-score and balance assumptions in the intro claim about exhaustive pairing.
- Include all checker modules referenced by `release_check.py`.

## Limitations and ethics

The Limitations section is accurate and appropriately modest. Score-aware rematching illustrates how a reporter could choose opponents to reorder a leaderboard. The paper states that it has no evidence of this happening, and its recommendation (fix and publish opponents, rank means and tie policy) mitigates the risk. Only public data and models are used. I see no substantive ethical concerns.

## Reproducibility

Strong for the GPQA claims: pinned hashes, standard-library verifiers and compact certificates whose logic I inspected and found consistent. Weaker for masked-panel and design-optimality claims, whose checkers were not supplied. Raw scored panels for MATH and AceMath require rescoring runs.

## Scores

- **Soundness: 4 / 5.** Every derivation and arithmetic step I could check is correct, the existence claims are machine-checkable, and the empirical claims are hedged. Deductions are for the non-decision-relevant uncertainty comparison and Theorem 3 resting on certificates I could not inspect.
- **Excitement: 3 / 5.** Theorem 1 and the "two columns certify" observation are crisp and useful to evaluation designers. The paper's own data suggest low practical stakes, and the presentation will limit its reach.
- **Overall: 3.5 / 5 (borderline conference).** This is a technically clean, honest paper with a real identification result and a usable tool. It is held back by an unproven practitioner payoff and very dense writing.
- **Potential after revision: 4.** Achievable with a paired-gap analysis, a restructured narrative and qualified abstract claims.
- **Confidence: 4 / 5.** I checked the core mathematics and arithmetic carefully. I could not run code, and my novelty judgment relative to some 2026 preprints is uncertain.
- **Reproducibility: 4 / 5.**

**Oral potential:** modest as submitted. A streamlined version built around the Fig. 1 ambiguity, Theorem 1 and the §4.1 two-column certificate would make a clear, memorable talk.
