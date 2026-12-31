# Review: *What Every Pairwise Leaderboard Leaves Out*

**Core claim.** Equal-exposure pairwise reports determine a reward model's best-of-K accuracy only for K ≤ 2, even when every pairing is observed. A frozen, prospectively specified study then finds that pairwise selection of a judge is not beaten by early-stopped direct evaluation on three panels.

## Summary

The paper has three parts.

1. **PPE GPQA reconstruction (§2).** Under a legality rule that permutes failing slots, a score-aware curator can realize all 13! judge orders with a 5-point lead. A uniformly random file almost never changes the leader.
2. **Identification theory (§3).** For rows of a common composition (P, N) and reports indexed by every equal-exposure file:
   - Lemma 1: the feasible grade words are exactly the row rotations that preserve total grid wins.
   - Theorem 1: an average of f(y) is universally identified iff f = aC(y) + b([y]). Among rank-weighted statistics, only affine weights qualify, so only F₁ and F₂ of Eq. 2 are identified.
   - Theorem 2: gives sharp bounds on full-list success.
   - §4 builds checkable certificates showing that sparse score edits realize every judge order at fixed reports. For example, on College Math best-of-64, 102 of 66,752 scores per judge suffice with a minimum gap of 1.90 points.
3. **Empirical comparison (§5).** With actual scores and a common call budget, Early SH minus Pair SH is −0.255, −0.436 and −0.106 points (Table 3). Pair credit picks the deployment leader on all panels. §6 recommends releasing the mean tie-averaged descending grade vector ȳ, which recovers the whole F_K curve.

## Strongest contributions

- **Clean, apparently correct identification result.** I checked:
  - the sufficiency step of Lemma 1;
  - the necessity argument of Theorem 1 (the d₁/d₀ cancellation and Pd₁ + Nd₀ = 0);
  - the polynomial-degree argument that no nonzero combination of F_K for K ≥ 3 has affine weights;
  - the second-difference/Pascal step and the binomial inversion in Appendix A. "R = 2k−2" in the extracted text should read 2^{k−2}.
- **Figure 1 is exact and pedagogically excellent.** Both orders have C = 56 and 7 wins on every perfect matching. They share a circular word and differ by a two-step rotation, consistent with Lemma 1. Pass-first succeeds with probability 1 − 9/12870 = 99.93%. Fail-first succeeds with probability C(15,8)/C(16,8) = 1/2. Both give F₂ = 84/120 = 70%, as Theorem 1 requires.
- **Solver-independent certificates.** The certificates and a separate checker turn existence claims into verifiable objects. The GPQA arithmetic is consistent: 128/2560 = 5 points; 139 − 11 = 128; 12 × 11 = 132 switch rows.
- **Unusually disciplined empirical protocol.** It includes frozen forecasts, common random numbers, Bonferroni intervals that retain selection variation (Appendix E explains why the narrower deployment-only intervals are not used), and explicit separation of "switching", "grade disagreement" and "mean gain" via (q − p)ᵀu.
- **Cheap, sound reporting rule.** Releasing ȳ per pool size follows directly from linearity and triangularity of Eq. 2. It is correct under uniform tie-breaking.

## Weaknesses, in priority order

**1. The prespecified one-point threshold cannot be reached on these panels (major; misleadingly written, not false).**
This is the most decisive check available from the text. Appendix E gives the best fixed-judge deployment utilities: 49.03%, 85.42% and 89.87%. Any selection policy's utility is pᵀu ≤ max u. Pair SH achieves 48.67, 84.52 and 89.73 (Table 6). So no method can beat Pair SH by more than 0.36, 0.90 or 0.14 points.

"Fails to show a one-point benefit" (l. 82–84, 445–447) is therefore guaranteed by the ceiling and carries no evidential weight. The informative finding is different: in regret terms, Early SH roughly doubles or nearly doubles the shortfall from the best judge. Its regret is 0.62 vs 0.36 on College, 1.34 vs 0.90 on GSM and 0.24 vs 0.14 on RB2. Only the College difference is statistically distinguishable. The paper should report oracle regret and gains as a fraction of recoverable regret, and acknowledge that the threshold was vacuous for these fields.

**2. The theory and the empirical recommendations barely connect (major; insufficiently supported as a unified argument).**
§§3–4 show that pair reports *cannot certify* the order at K ≥ 3. The certificates use arbitrary, unrealized score edits (l. 289–292). §5 shows that on real scores pair credit picks the right leader (151/157 two-judge restrictions agree). The paper never asks the question a practitioner needs answered: under what score-distribution conditions do F₂ and F_K orderings diverge, and how often do actual judges' F_K curves cross?

The authors have all the scores. Plotting the per-judge F_K curves on deployment, and counting crossings, would show whether the identification gap matters empirically. I could not perform this check without the data. As written, the practical advice in §6 (release ȳ) does not need Theorems 1–2 to justify it. The advice for commissioning evaluations rests only on favorable fields, which the authors concede (l. 474–475, 532–535).

**3. The title and abstract overstate scope (moderate; limited scope written as general).**
The theory assumes:
- equal exposure within grade;
- reports indexed by every file;
- binary grades;
- homogeneous composition, or per-stratum reports in §4.

The limitations section (l. 576–577) and Appendix F (l. 1085–1086) concede that other exposure rules reveal different information, and that the PPE analysis uses a different tie and exposure model. A coarser leaderboard is weaker than the idealized report only if it is a function of that report. Unequal-exposure designs are not. "Every pairwise leaderboard" should be narrowed.

**4. Novelty is incremental relative to known links (moderate).**
That best-of-two equals within-prompt pairwise/AUC accuracy, and the rank weights of Eq. 2, are acknowledged as known (l. 227–228, 548–551). Related known results include Whitehill (2019) on labelings consistent with a given AUC, and the full-ROC determination of best-of-N (Dorner et al.). The genuinely new part is the "all indexed files simultaneously" characterization, including that b([y]) is identified, plus the finite witnesses. I am not aware of an identical result. However, several cited 2026 preprints (Gui et al., Wang et al., Viola, Sui & Tang) are ones I cannot verify, so my novelty judgment is uncertain.

**5. Presentation is dense to the point of impeding verification (moderate).**
Several key steps are compressed into a few sentences:
- the converse of Lemma 1 (residues mod N locating passes on a circle);
- the §4 search ("charge the shorter side in slots");
- the Early cost rule.

The terms "file", "indexed report", "legal choice" and "stratum" need formal definitions in one place. I could follow Theorem 1 but could not fully verify the converse of Lemma 1 at this level of detail.

**6. The two parts of the paper use different observation models (minor).**
§2's GPQA manipulability result (a curator choosing among legal files) and §3's identification result (every file observed) answer different questions. §1 notes this (l. 59–60), but the reader must track two observation models.

## Questions for the authors

1. Did you know or estimate from the pilot that the best-judge gap over Pair SH was below one point? Why was a one-point threshold chosen for gains over a pairwise baseline rather than a fraction of regret?
2. On the actual deployment scores, do any two judges' F_K curves cross for K ∈ [2, T]? At what K?
3. Does Theorem 1 extend to heterogeneous compositions when reports are aggregated across strata rather than per stratum, as plain leaderboards do? l. 241–242 suggest not. Can you state precisely what is then identified?
4. Can the timestamped preregistration records be shared with reviewers in anonymized form?
5. In §4, why is GSM at K = 8 so much harder to certify (minimum gap 0.034) than College? Is this driven by T = 32, by ties or by composition?

## Revision suggestions

- Report oracle regret per policy (Table 6) and restate the primary findings relative to it.
- Add a figure of actual F_K curves per judge, linking §3 to §5.
- Narrow the title and abstract to equal-exposure indexed reports.
- Expand the converse of Lemma 1 and the §4 search into an appendix with a worked small example.
- Move the definitions of report families into a single boxed setup.

## Limitations and ethics

The limitations section is candid about:
- unrealized edits;
- fixed rosters and overlapping model families;
- RB2 measuring retrieval of a designated answer;
- partial grade checks;
- limited power for sub-point gains.

It should add the ceiling issue from weakness 1. The ethics statement appropriately notes that score-aware constructions could aid selective reporting, and recommends predisclosure of pairing and tie rules. I see no further ethical concerns.

## Reproducibility

The paper reports detailed procedures:
- revision-pinned datasets and model cards;
- split hashing (Appendix C);
- the bootstrap design (Appendix E);
- a 33 kB certificate with a solver-free checker;
- Monte Carlo standard errors.

No code or certificates accompanied this review, so I did not verify any certificate, the probabilities (1.4084 × 10⁻⁶), or any table entry requiring data. I confirmed internal consistency of Tables 3, 4, 6, 7 and 8 with the text, including:
- the Joint-column errors of 5.7–16.6 points;
- the Table 3 gains against Table 6 differences;
- 102/66,752 = 0.153%;
- 102/1,043 ≈ 9.8%;
- the 157 two-judge restrictions.

## Scores

- **Soundness: 3.5.** The theorems appear correct and the certificates are verifiable in principle. The empirical design is careful, but the headline "no one-point benefit" is structurally guaranteed, and the theory–practice link is asserted rather than tested.
- **Excitement: 3.0.** The identification result is elegant and the ȳ reporting rule is useful. The practical consequences are modest and confined to favorable fields.
- **Overall: 3.0 (Findings).** This is solid, honest work with a real conceptual point. Its framing overstates generality, and its main empirical threshold is uninformative.
- **Potential after revision: 3.5.** With regret-based reporting, F_K-crossing evidence and a narrowed scope, this would be a borderline main-conference paper.
- **Confidence: 4.** I checked the central proofs and arithmetic. Novelty relative to unverifiable 2026 preprints remains uncertain.
- **Reproducibility: 4.** Public data and detailed protocols are provided, but code, certificates and preregistration were not inspected.

**Oral potential.** Figure 1 and the rotation characterization would present well. Unless the empirical half is reframed around regret and real curve crossings, a poster is the better fit.
