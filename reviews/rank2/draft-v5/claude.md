# Review: "Which Reward Model Wins at 32? What Leaderboards Can Certify"

**Core claim:** Pairwise accuracies and short best-of-K tables often cannot determine which judge wins at an unreported pool size. Exact linear-programming certificates can tell a reader when a choice is nonetheless guaranteed on the evaluated answers, and better-placed columns certify more decisions.

## Summary

The paper treats best-of-K accuracy F_K as a known linear functional of mean grades by rank (Eq. 1). It then asks what published summaries identify.

- **Section 2 (existence results on PPE-GPQA, 13 judges).**
  - Score-aware rematching of opponents can realize any of 13! pair-accuracy orders with a 5% lead.
  - Score exchanges on undisplayed slots can realize any order at K=32 while preserving displayed scores, pooled calibration multisets and every balanced pair total.
  - Two explicit completions agree with all 208 rounded cells F_1..F_16 yet have opposite winners at 32, each ahead by 11.5/512 ≈ 2.25 pp.
- **Theorem 1.** Even exhaustive balanced pairing with pooled totals identifies only averages of the form aC(y)+b([y]). Among the F_K, that leaves only F_1 and F_2.
- **Section 4.** An LP interval reader for incomplete tables, a minimax decision bound (Theorem 2), and optimal column placements (Theorem 3, Table 1).
- **Sections 5–6.** Census and masked tests on 16 panels, audits of two published tables, a prospective WMT22 replication that failed, and exploratory call-cap selection experiments.

The empirical bottom line is candid. Real winners rarely flip. Prompt-sampling uncertainty usually dominates missing-column uncertainty (8/120 exceptions). Simple interpolation chose correctly on every masked test.

## What I verified from the text and supplied files

- **Section 4.1 identity.** I recomputed the weights for ranks 1–4 at K=29..32 by hand.
  - The rank-1 and rank-2 coefficients cancel exactly. Ranks 3 and 4 leave ∓1/4960.
  - The error budget 100/4960 + 7·0.005 = 171/3100 ≈ 0.05516 pp is correct.
  - The estimates 48.14 and 47.45 follow from the printed columns.
  - The certified margin 0.69 − 2·0.05516 = 0.5797 pp matches `verified_three.json` (1797/3100). The archived totals 246.5 and 243 are consistent.
  - This is the most decisive check I could perform from the text, and it passes.
- **Section 2.1.** The sharp lead is 139 − 11 = 128 decisions, and 128/2560 = 5%. The logic of `check_base`/`instantiate` (disjoint single-beneficiary switches, 11 per rival) does realize every order.
- **Section 2.2.** The following match `verify_joint.json` and Appendix A:
  - The floor ladder 203..214, 241.
  - The 43-swap requirement, which matches the 2q ≥ 85 lower bound.
  - The lead 157/6 units (5.11 pp) and the same-generator variant at 1.79 pp.
- **Completions.** The gaps are 250.5−239 = 241.5−253 = ±11.5. The swap counts (18 = 10+8; 57 = 21+36) agree with `verified_sixteen.json`. The randomized bound of 1.12 pp follows.
- **Appendix G randomized bound.** The derivation 2B(1−Σp_j²) ≤ 2B(1−1/J) is correct, and the lower-bound construction matches it.
- **Theorem 1 sketch (Appendix C).** The differencing identity gives N(A_ij−A_hj)−(q_i−q_h). The rotation argument yields f − (d0/P)C invariant on circles. I found no error. The rank-affine characterization correctly leaves only F_1 and F_2.
- **Section 5 counts.**
  - 589 judge pairs = 5·78 + 24 + 15 + 15 + 136 + 6 + 3.
  - Table 3 crossings sum to 64.
  - The interaction 65.61 + 30.05 − 68.02 = 27.64.
  - The 120 profiles and the 900 = 15·60 missing signs are also consistent.
- **Table 1 / Theorem 3 consistency.** 2×0.030805 → 0.062 pp, and 2×0.022237 < 0.05 pp.

**Not verified (requires data, computation or files not supplied):**
- Execution of any verifier against the pinned archives.
- The Appendix H branch-and-bound certificates. I followed the total-nonnegativity sign argument and the "common signed extremizer" step only at the level of plausibility.
- The Appendix F hexadecimal example.
- The modules `receipt`, `tiny`, `ten_exact`, `rotation_risk`, `rubric5` and `short_table`, and the file `practice2.json`.
- All masked-panel and WMT results.

## Strongest contributions

1. **Theorem 1 is clean and appears genuinely informative.** It shows that pairwise evaluation, even made exhaustive and balanced, cannot identify best-of-K for K ≥ 3. The circular/rotation obstruction is elegant and the "iff" includes nonlinear functionals.
2. **Exact, solver-free certification.** The rational dual certificates in `shape.py`/`reader.py`, with primal witnesses, turn "can I trust this extrapolation?" into a checkable statement. Appendix F's construction (identical first 16 columns to within 0.005 pp, opposite full-budget outcomes) is a striking warning against extrapolating beyond a table.
3. **Unusual honesty.** The paper reports:
   - the failed WMT replication;
   - the case where its prespecified alphabetical fallback lost 7.79 pp while naive heuristics did not;
   - the GaoKao forecast violation;
   - post-hoc selection of contrasts (Fig. 2 caption);
   - an earlier negative prespecified trial.
4. **Concrete design advice.** Examples are (2,5,10,20,30) instead of powers of two, and the observation that late columns nearly isolate rank one. The advice is backed by exact minimax optima.

## Weaknesses (priority order)

1. **Major: the practical problem is shown mainly by existence, and the paper's own data undercut it.**
   - All headline ambiguities (any of 13! orders; ±2.25 pp completions) concern hypothetical judges with up to 86 extreme score transpositions per judge, or adversarial score-aware pairing.
   - On real data, the paper finds:
     - pair leaders win at 32 on all five PPE tasks;
     - random rematching flips the winner at ~1.4×10⁻⁶;
     - no crossing clears the bootstrap band (Section 5.2);
     - missing-column uncertainty exceeds prompt uncertainty in only 8/120 profiles;
     - interpolation chose correctly everywhere.
   - The audit of a real published table (Wang et al. Table 7) certifies 22/900 signs, but the paper rightly makes no claim that unresolved signs can actually reverse.
   - The claims are therefore not false. But the abstract's framing ("leaves two possible winners") reads as more consequential than the evidence supports for practitioners.
   - The real decision-relevant findings concern *which pairwise summary* is used, not missing columns: F_2 vs AUC vs released pairing (IFEval 4.49/4.71 pp; M1 5.46 pp).
2. **Major: presentation.** The paper is extremely compressed and hard to follow for an ACL audience.
   - Key objects ("report", "completion", "legal choices", "row changes", "swaps", "test") are defined in passing.
   - Result 1 interleaves two independent constructions.
   - Several table and figure terms are undefined anywhere I could find, including the appendices:
     - Table 2's "First" and "Even" grids;
     - "adding three competitors eliminates the loss" (Section 5.2);
     - "116 compatible inputs" versus 120 profiles (Appendix J).
   - IFEval appears as 4.49 pp (Section 5.1, original error policy, 512 rows) and 4.71 pp (510 complete rows). This is reconcilable via Appendix K but not stated in the text.
3. **Moderate: overstated scope of the "every advantage" disclosures.**
   - Lines 86–94 claim the pooled score multisets fix "every calibration plot based on scores and grades".
   - They fix only plots pooled within pass-count groups. Per-question normalized or rank-based calibration, or per-row maxima (which the authors note at lines 164–166), would expose the exchanges.
   - This wording is misleading rather than wrong.
4. **Moderate: diffuse empirical program.**
   - Section 5's call-cap selection study (Table 5, Stop/SH policies, Fig. 2C) is exploratory, uses post-hoc chosen panels, and is only loosely connected to the certification question.
   - It also coexists with a negative prespecified trial (App. M).
   - It dilutes the paper and invites causal readings the authors disclaim.
5. **Minor: novelty relative to recent work is hard for me to assess.** Several closest precedents are 2026 preprints I do not know and cannot verify: Wang et al. App. A on F_2–AUC, Dorner et al., Viola, Singh & Singh, and Dewasurendra. The F_2–pairwise relation and the order-statistic formula are known. The identification characterization and the optimal-recovery designs appear new to me, with moderate uncertainty.
6. **Minor: toy rhetoric in Section 4.1.**
   - That columns 29–31 pin down F_32 is close to immediate: F_31 = (31x₁+x₂)/32 already. The contrast with 16 early columns is intuitive rather than surprising.
   - Theorem 3's T=32 design is also worse at K=3 than powers of two (Fig. 3), so the improvement is not uniform.

## Questions for the authors

1. Can you exhibit any *real* published comparison where a missing-column ambiguity plausibly changes a deployed decision? This is the evidence that would most raise my excitement score.
2. How does Theorem 1 differ formally from Wang et al. (2026, App. A)? Is the "only if" direction, including nonlinear f, new?
3. What are the "First" and "Even" grids in Table 2, and what does "adding three competitors" mean in Section 5.2?
4. Why are there 116 compatible inputs rather than 120 in Appendix J?
5. Would per-question rank-based calibration or row-level C disclosures defeat the GPQA completions? Appendix B covers row subtotals only synthetically.
6. `shape.intervals` defaults to `cap=0` (monotone), whereas the paper's default reader is unrestricted. Do all reported analyses pass `cap=None` explicitly?

## Suggestions

- Reorganize around one question and a running example. Move Section 5's call-cap study to an appendix.
- Lead with Theorem 1 and the certifier. Present the GPQA constructions as identifiability illustrations, explicitly labeled as hypothetical judges.
- Soften the abstract: state that real winners were stable and prompt uncertainty dominated.
- Add a notation table. Define all grid names. Reconcile the 4.49 and 4.71 pp figures in the main text.
- Restrict the calibration claim to "pooled within pass-count groups."
- Fix the command-line flags in Appendix N. The text shows `-download`/`-quick`, the code expects `--download`/`--quick`, and the literal single-dash forms would fail under argparse. This is possibly an extraction artifact.

## Limitations and ethics

The Limitations section is adequate and candid:
- fixed scores;
- uniform subsets;
- exclusion of joint judges and fresh generations;
- convenience sample;
- possible contamination.

The constructions could be read as recipes for gaming leaderboards through score-aware pairing or edits to hidden slots. A sentence on this dual use would be appropriate. No human-subject concerns arise, and all data are public.

## Reproducibility

The reproducibility setup is strong:
- pinned SHA-256 inputs;
- standard-library verifiers that use exact rational arithmetic;
- separation of certificate checking from search;
- negative tests;
- outward-rounded duals.

`reader.py` uses SciPy only to *propose* duals. These are then checked exactly, so its intervals are valid but possibly conservative. The authors acknowledge this.

Gaps are the unsupplied modules and data noted above, and the AceMath results, which require model scoring runs.

## Scores

- **Soundness: 4.0.** The mathematics I checked is correct. Certificates are exact and limitations are stated. I deduct for the overstated disclosure claim and the unverified Appendix H lemma, on which Theorem 3 rests.
- **Excitement: 2.5.** The ideas are clean, but the problem rarely bites on real data by the paper's own account, and the density limits reach.
- **Overall: 3.0 (Findings).** This is a technically careful identifiability and certification paper whose practical message is modest and whose presentation needs substantial work. With a focused rewrite, a clearer novelty statement relative to Wang et al., and tempered framing, it could reach 3.5.
- **Confidence: 3.** I checked the main arithmetic and proofs carefully, but I cannot verify the 2026 related work or Appendix H.
- **Reproducibility: 4.**

**Current recommendation:** Findings (3.0). **Potential after revision:** borderline main conference (3.5).

**Oral potential:** Limited in the current form. The material is too dense for a talk. Theorem 1 together with the Appendix F "identical 16 columns, opposite winners" example could make a compelling short presentation after restructuring.
