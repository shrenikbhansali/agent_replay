# When Does a Leaderboard Prove Who Wins at Best‑of‑K?

**Core claim:** A short best‑of‑K table, or even every pooled balanced pairwise total, often fails to determine which judge wins at an unreported budget. The paper gives exact, checkable bounds on what such a report does establish and on which columns a lab should print.

---

## Summary

The paper studies what a reader can *prove* about judge (reward‑model) rankings at best‑of‑K from partial reports. It uses the standard rank‑weight identity F_K = w_K·x (Eq. 1), where x is the mean grade at each rank. It then considers three reports.

1. **Pooled balanced pair totals (§2).** Theorem 1 says an average of f(y) is identified iff f = a·C(y) + b([y]), where C counts passing wins and [y] is the circular grade word. Among F_K, only F₁ and F₂ are identified. A per‑row proposition (§2.3) shows that matching totals can leave open which subset of questions is solved.
2. **Fixed PPE‑GPQA answers plus tested scores and 16 rounded columns (§3).** Two explicit score completions reproduce all 208 rounded cells but give opposite winners at K=32 by 2.25 pp. Two late columns, 30 and 31, certify the archived winner (§4.1).
3. **Only T, F₁ and a rounded table (§4–6).** An interval LP gives exact worst‑case loss. A dependent‑rounding construction makes it sharp over arbitrarily large panels. Theorems 2–3 give minimax decision loss (2B_K) and optimal column placements.

Empirically, across 16 archived panels (515 omitted sizes), linear and log interpolation always picked the in‑sample winner. Only 251 of those choices are certified by the table alone. Two published tables are audited, and small pre‑specified tests on MATH and WMT22 are reported, one of which failed.

## Strongest contributions

- **A clean separation of "guessed correctly" from "follows from the numbers."** The paper is careful throughout to label existence results as such (§3 end, Limitations, App. A "counts possibilities").
- **Theorem 1.** The "only F₁ and F₂" direction, via the circular‑word argument, is a crisp and somewhat surprising negative identification result. It goes beyond the known F₂–AUC relation.
- **An elegant sharpness proof in §4.2.** A common uniform offset u with y_i = ⌊S_i+u⌋−⌊S_{i−1}+u⌋ realizes all judges' extreme profiles on *common* binary answers with identical pass counts. I checked the argument and it is correct.
- **Verifiable certificates.** The certificates use exact rational arithmetic, standard‑library verifiers and pinned PPE hashes. Negative and failed pre‑registered outcomes are reported (WMT22, GaoKao, App. M null results). This is a reproducibility standard above the norm.
- **Concrete reporting advice.** "Publish mean grade by rank," or equivalently the full curve, is sufficient, cheap and well justified (§4).

## What I verified from the text

- **Eq. 1 endpoints.** F₁ is the pass rate and F_T = x₁.
- **§4.1 remainder.** Using w₃₁ = (31/32, 1/32, 0,…) and w₃₀ = (465, 30, 1)/496, I get 2F₃₁−F₃₀ = x₁ + (x₂−x₃)/496. The extrapolations are 48.15 and 47.46. The guaranteed lead is 0.69 − 2(100/496 + 0.015) = 0.2568 ≥ 0.256.
- **Three‑column version.** Estimates are 48.14 and 47.45, the error is 100/4960 + 0.035 = 0.0552, and the guaranteed lead is 0.5797. This matches verified_three.json (1797/3100).
- **Finite‑difference error budget.** The costs 0.217, 0.056 and 0.078 pp imply (2^m−1)e, not the "(2m−1)e" in the extracted text. The same issue appears with "2n−1" in App. B.1, which should be 2^n−1. These are likely extraction artifacts, but the authors should check the rendering.
- **§3 completions.** 11.5/512 = 2.246 pp in both completions, and the randomized bound is half of that. The swap counts (18 and 57) match the certificate.
- **Census bookkeeping.** 589 = 5·78 + 4·6 + 2·15 + 136 + 6 + 3. The crossings in Table 3 sum to 64. The omitted sizes are 515 = 11·26 + 4·57 + 1. The counts 242 = 11·22 and 80 = 4·20 check out. The contingency table sums to 515, with 251 = 213 + 38 certified. The Powers/Even/Design strict totals (54/70/75) match the per‑panel table.
- **Example checks.** The §2.1 matching example holds. App. B table entries are consistent: 1/31 = 3.23 pp at K=2 and 15/16 at K=32. The binomial counts for the search space in App. H hold, e.g., C(63,10) and C(63,11).

**Not verified.** I did not run any code. The ordering lemma in App. H, on which Theorem 3's finite certificates explicitly rely, I checked only at the level of the proof sketch. Nearly all non‑PPE evidence files are not in the supplied material, including census JSONs, reader proofs, receipt, rubric5, practice2.json and short_table.

## Weaknesses (priority order)

**1. The headline "only 251 follow from the numbers" uses a reader who knows less than typical papers disclose. (Major; the claim is correctly stated but misleading in emphasis.)**
The 264 ambiguous cases allow arbitrary numbers of synthetic questions and pass histograms unlike the archive (§6.2, App. K). Most reports state the question count, and many state or imply the pass‑count distribution. App. J shows that the histogram imposes majorization (Z_i ≤ C_i), yet this constraint is combined *only* with monotonicity. The unrestricted‑order, histogram‑constrained count is never reported. Section 4.2 concedes that "known question counts or pass histograms can narrow the possibilities" but does not quantify how much.
This is the single analysis most likely to change my assessment of the practical message.

**2. Certification is in‑sample, yet the abstract juxtaposes it with "picked the right judge."
(Major; a framing issue.)**
Only 58 of 515 measured leads exceed the simultaneous prompt band (§6.2). So "right" in the interpolation count is itself mostly unresolved at the population level. Likewise, the GPQA certificate of 0.579 pp certifies an archived 0.68 pp lead whose population significance is never reported.
The paper acknowledges this in §6.2 and the Conclusion. But the abstract and introduction read as if provability were the binding uncertainty. On the paper's own numbers, sampling uncertainty usually dominates. Section 4.3's 0.005 pp rounding model and the 0.05 pp design target (Theorem 3) sit two orders of magnitude below typical bands.

**3. Weak empirical motivation for certification over heuristics. (Moderate; limited scope.)**
Interpolation never failed across 515 omissions. The only realized loss from a short table (WMT22, 7.79 pp, §5.2) comes from the paper's own minimax rule under a vacuous report, not from interpolation. The GPQA reversal is a constructed worst case. The contribution is therefore mainly conceptual and theoretical, which is legitimate but should be stated as such.

**4. The recommended design is not the best decision‑oriented design. (Moderate; accurately reported.)**
"Even" beats "Design" on l > b (34 vs 15, §6.2). Minimizing single‑judge worst accuracy error (Theorem 3) is not the same objective as settling comparisons under sampling noise. The practitioner guidance in §4.3 should be tempered accordingly, or a decision‑ or noise‑aware design criterion added.

**5. Monotonicity is rejected, but no intermediate shape assumption is reported. (Moderate; insufficiently supported alternative.)**
Only 16 of 120 profiles are nonincreasing (§6.2). These violations are likely small finite‑sample wiggles. shape.py already implements an upward‑variation cap, but no results with a cap calibrated to observed or bootstrap variation are reported. Without this, the "a shape assumption won't help" conclusion rests on an all‑or‑nothing assumption.

**6. Presentation. (Major for an ACL audience.)**
The prose is telegraphic, and notation is overloaded: "a" is a constant and a win count, and "C" is both a count and a block. Key objects (Design, Ten, M1/M7/L‑G/L‑M, census, rematching versus completion) are defined late or only in appendices. Figure and table roles are often implicit, for example "leads at both budgets" in §6.1. A non‑specialist cannot reconstruct §3 or Theorem 2 from the main text.

**7. Relation to precedent. (Minor.)**
Eq. 1 is a rank‑weighted generalization of the unbiased pass@k estimator from Chen et al. (2021, Codex). That connection should be cited. I cannot verify several 2026 preprints (Viola; Dewasurendra; Singh & Singh; Gui et al.; Sui & Tang; Wang et al.) and therefore cannot judge incremental novelty against them. From memory, Dorner et al. (ROC‑n‑reroll) treats i.i.d. draws via ROC curves. The finite‑pool, without‑replacement, identification framing here appears distinct.

## Questions for the authors

1. With T, the exact row count and the pass‑count histogram disclosed, but rank order unrestricted, how many of the 264 ambiguous omissions remain, and how many exceed 1 pp?
2. With an upward‑variation cap set at the observed or bootstrap‑level variation of each profile, how many additional decisions certify?
3. What is the GPQA simultaneous prompt band b, and does the archived Athene–Nemotron lead at 32 clear it?
4. Does the (2^m−1)e expression render correctly in the PDF, and similarly 2^n−1 in App. B.1?
5. Can Theorem 3's optimality be stated under an interval width equal to a realistic sampling half‑width rather than rounding?

## Revision suggestions

- Reframe the abstract so it clearly separates (i) in‑sample identification, (ii) heuristic accuracy and (iii) population uncertainty. Report the histogram‑constrained count alongside 251/515.
- Move short definitions of all grids and panels into the main text, and add a notation table. Split §3 into "report," "construction" and "what it shows."
- Lead the practitioner recommendations with "publish the full curve or rank means, the tie rule and paired prompt uncertainty." Present optimal grids as a fallback, together with the Even‑versus‑Design caveat.
- Cite Chen et al. (2021) for the estimator lineage.

## Limitations and ethics

The Limitations section is candid: it states that constructions are logical possibilities, that the guarantees assume arbitrary row counts, and that bootstrap intervals are approximate. It should add that the table‑only guarantees assume exact finite‑pool expectations, which excludes most published sampled‑replay tables (§5.1). The score‑aware rematching results could inform leaderboard gaming, and the paper appropriately notes that fixing pairings in advance prevents it. I see no human‑subject or data‑licensing concerns beyond standard public benchmarks.

## Reproducibility

The supplied GPQA verifiers (verify_gpqa, verify_joint, verify_sixteen, verify_three) are exact, use only the standard library and check hashes against pinned public files. Their logic matches the text, including the right‑side tie rule, ties‑to‑even rounding and preservation of F₁ and F₂. The grid certificates and the checker logic for Theorem 3 are consistent with Table 1. Most non‑PPE evidence files and scoring runs were not supplied, and raw per‑item scores are excluded, so the census and masked‑panel counts cannot be independently reproduced from the supplied material.

## Scores

- **Soundness: 4.0.** The theorems and arithmetic I could check are correct, and the claims are carefully hedged. Deductions are for the unchecked reliance on the ordering lemma and for the in‑sample versus population gap in the practical claims.
- **Excitement: 3.0.** Theorem 1 and the sharp common‑answer construction are genuinely nice. The practical payoff is limited because interpolation never failed and sampling noise dominates the rounding‑scale guarantees.
- **Overall: 3.5 (borderline conference).** This is a technically clean, unusually verifiable contribution held back by density and by framing that overstates practical stakes. With the histogram‑constrained analysis and a clearer separation of the three kinds of uncertainty, I could see it at **4.0**.
- **Confidence: 4.** I checked the main arithmetic and proofs. I cannot verify several 2026 precedents or run the code.
- **Reproducibility: 4.**

**Oral potential.** The Figure 1 example is memorable and would present well. The current exposition is too compressed for an oral without substantial rewriting, so a poster is more appropriate as submitted.

**Current recommendation:** borderline accept (3.5). **Potential after revision:** conference (4.0).
