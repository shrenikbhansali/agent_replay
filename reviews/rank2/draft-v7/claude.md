# Which Reward Model Wins at 32? What Pairwise Scores and Short Tables Can Certify

**Core claim.** Pairwise reward-model accuracy, even pooled over every balanced matching, identifies best-of-K accuracy only at K = 1 and K = 2. Short best-of-K tables can be audited exactly to certify, or refuse to certify, a choice of judge at budgets the table omits.

## Summary

Best-of-K accuracy is written as F_K = w_K·x, where x is the vector of mean grades by rank (Eq. 1).

- **GPQA construction.** On the PPE GPQA panel, the authors build two hypothetical score "completions." Both preserve every displayed pair score and all 208 rounded entries of F_1–F_16. Yet they make Athene or Nemotron win at K = 32, each by 11.5/512 ≈ 2.25 pp (§2, Fig. 1).
- **Two columns suffice.** Rounded F_29–F_31 alone certify the archived winner (§4.1).
- **Theorem 1.** With strict scores, common grade counts and pooled totals for all balanced matchings, the identifiable averages are exactly aC(y) + b([y]). Among the F_K, this leaves only F_1 and F_2.
- **Theorems 2–3.** These give optimal-recovery bounds for missing columns: loss at most 2B, sharp for even T, plus certified minimax column grids.
- **Empirical sections (§5–6).** These include a census of 589 judge pairs, audits of two published tables, and prespecified masked-table tests on MATH and WMT22.
- **Main empirical message.** Reversals are rare, prompt-sampling uncertainty usually dominates reporting uncertainty, and simple interpolation chose correctly in every masked test.

## Strongest contributions

1. **Exact identification result (Theorem 1, App. C).** It covers nonlinear functionals, not only F_K. The circle and rotation structure is a clean explanation of why pooled pairwise information cannot locate the top of a ranking. I checked the key identity in App. C, Σ_ℓ(A_ij − A_iℓ − A_hj + A_hℓ) = N(A_ij − A_hj) − (q_i − q_h), and the converse via C = Σ(T−i)y_i − C(P,2). Both hold.
2. **Exact, checkable reader arithmetic.** I regenerated:
   - 2F_31 − F_30 = F_32 + (x_2 − x_3)/496. The coefficients on x_1, x_2, x_3 are 1, 1/496 and −1/496.
   - F_29 − 3F_30 + 3F_31 = F_32 + (x_4 − x_3)/4960. The x_2 coefficient vanishes (435 − 900 + 465 = 0).
   - The resulting lower bounds on the lead, 0.69 − 2(100/496 + 0.015) ≈ 0.257 pp and 0.69 − 2(100/4960 + 0.035) ≈ 0.580 pp.
   - The extrapolations 48.15/47.46 and 48.14/47.45.

   All match the text and `verified_three.json`. Other arithmetic I confirmed:
   - The completion totals (250.5 − 239 = 253 − 241.5 = 11.5).
   - 157/6 units ≈ 5.11 pp; 128/2560 = 5%.
   - The 900 = 15 × 60 missing signs in the Wang et al. audit.
   - The 247 omitted rubric sizes.
   - The 589 judge pairs and 64 crossings, which match Table 3.
   - Table 1 against the "0.062 pp" (2 × 0.0308) and "<0.05 pp" (2 × 0.0222) claims.
3. **Verifiable certificates.** Verification uses rational arithmetic and needs no solver. Prespecification is documented, and negative results are reported candidly: the WMT replication failure, the GaoKao miss, the negative call-cap trial in App. M, and "interpolation already chose correctly."
4. **A genuine counterexample to pair-weighted summaries.** On IFEval, F_2 picks Nemotron, which trails by 4.49 pp at K = 32. Pair weighting can matter.

## Weaknesses (priority order)

1. **The certified object does not match the practitioner's decision (major).** Every certificate is conditional on the finite prompt set. The population extension ρ_j + 2b (l. 296–303) is correct but nearly vacuous with the paper's own numbers:
   - The simultaneous prompt bands are 7.96 pp on IFEval and 7.34 pp on WMT.
   - The median band is 6.08 pp, against a median reporting half-width of 3.94 pp (l. 542–547).

   Only 8 of 120 profiles have reporting uncertainty exceeding sampling uncertainty. The recommendations in the Conclusion ("bound the loss … before calling a choice certain") therefore address the smaller error source. This is a scope limitation, not an error, but it should frame the paper rather than appear in §6.2.
2. **The headline ambiguity is an existence result presented with empirical emphasis (moderate; misleadingly written rather than false).** The Fig. 1 completions move a judge's unique row maximum to another question's row minimum. Each moved score crosses the entire receiving row (App. A), and swaps may cross questions and generators. `verify_sixteen.py` passes no `generators` argument, so I infer the Fig. 1 completions are not restricted to a common generator.

   The authors do disclose all of this. On all five PPE tasks the pair leader also wins at 32. Under uniform rematching, an overtake occurs about 1.4 × 10⁻⁶ of the time. Even so, the abstract and introduction open with the construction, and readers may read it as a practical risk. The paper should say explicitly that this is a worst-case identifiability statement.
3. **The "two columns beat sixteen" punchline is close to elementary (moderate, novelty).** At T = 32, w_31 and w_30 put weights 31/32 and 465/496 on x_1. Columns near the target are informative about it. Non-identifiability of x_1 from F_1..F_16 follows from dimension counting. The nontrivial content is:
   - realizing the ambiguity with real scores while preserving pair data and calibration;
   - Theorem 1's "only if" direction;
   - Theorem 3's certified grids.

   Precedents also limit novelty. Dorner et al. (2026), which the paper cites, relate best-of-n to the ROC curve, and it is well understood that AUC does not fix ROC shape. The optimal-recovery machinery is a specialization of Ettehad & Foucart (2021). My novelty assessment relies on memory and is uncertain.
4. **Worst-case design versus practical value (moderate).** Theorem 2's lower bound and the Table 1 grids are minimax over arbitrary mixtures that "can require many questions" (App. G). In practice:
   - Table 4 shows midpoint and interpolation errors of about 0.03–0.25 pp against bounds of 0.9–3.3 pp.
   - On WMT, the designed grids certified no omitted choice.
   - The prespecified ρ_j rule with alphabetical tie-breaking lost 7.79 pp, whereas keeping the leader at two lost nothing.

   There is no evidence that the certification rule improves decisions over interpolation. The conclusion concedes this (l. 590–591). The final recommendation to abstain or interpolate is sensible but post hoc.
5. **Stylized disclosure model in Theorem 1 (minor–moderate).** The theorem requires strict scores, equal (P, N) across rows, and totals for every balanced matching. PPE discloses five sampled pairs per row, and RewardBench-style tests are not balanced. As a negative result this strengthens the message: more information still fails. The paper should still state plainly that no deployed benchmark matches this model. App. F shows that ties break the circle lemma.
6. **Presentation (moderate for ACL).** The prose is extremely compressed, and terms such as "completion," "report," "file," "indexed file" and "legal rematching" shift meaning across sections. Many central definitions and proofs live in App. A–L. §5–6 interleave prespecified and exploratory analyses, so it is hard to tell which results carry the argument. An ACL reader will struggle to extract the main theorem statements and their assumptions.
7. **Small clarity issue in the rubric audit (minor).** §6.1 says the audit "receive[s] no F1," but App. I uses the fact that F_1 is common across rubrics (the singleton terms cancel), and the synthetic panels fix F_1 = 6861/256. This is consistent but should be stated. The certified K = 3 ambiguity (28.525 vs 28.592 on a 0–100 scale, 20 prompts) has negligible stakes, as the authors note.

## Questions for the authors

1. Can Theorem 2/3 bounds be restricted to profiles realizable with n prompts, for realistic n such as 500–1000? How much do the Table 1 errors shrink?
2. Were the Fig. 1 completions restricted to the same generator within each exchange? If not, what is the largest equal-and-opposite margin under that restriction? (App. A reports 1.79 pp only for the 13! claim.)
3. Does any version of Theorem 1 apply to the actual PPE disclosure, a fixed small number of sampled pairs per row, or to unequal pass counts pooled across rows?
4. Across the masked panels, how often does the ρ_j rule abstain at the 0.1 pp tolerance? Is there any setting where it beats log interpolation in realized loss?
5. Given that b typically exceeds ρ_j, what concrete reporting standard do you recommend to benchmark maintainers? For example: rank means plus prompt-level bootstrap bands?

## Suggestions

- Lead with Theorem 1 and the reader arithmetic. Present the GPQA construction explicitly as a worst-case witness, and state its realism limits in the abstract.
- Give a one-paragraph statement of the disclosure model and all assumptions before Theorem 1.
- Move the population-versus-finite-pool comparison (b vs ρ) into §4.2 and the Introduction.
- Separate prespecified from exploratory results, for example with a table of preregistered predictions and outcomes.
- Add a short glossary.

## Limitations and ethics

The Limitations section is candid and accurate: arbitrary scalar orders, fixed scores, uniform subsets, possible training overlap, and approximate bootstrap. One dual-use point deserves a sentence. App. A shows that score-aware selection of the five displayed pairs can impose any judge order with a 5 pp margin. That is a recipe for gaming PPE-style pair leaderboards, and maintainers might mitigate it with publicly seeded pair sampling. The paper involves no human subjects beyond existing WMT22 MQM annotations.

## Reproducibility

**What I verified by hand:**
- Eq. 1 and both remainder identities, with their bounds.
- The App. C proof steps.
- The F_2 = (C(P,2) + C)/C(T,2) relation.
- The completion and margin arithmetic.
- The internal consistency of the receipts (`verified_three.json`, `verified_sixteen.json`, `verify_joint.json`, `gpqa_replay.json`) with the text.

**What I read in the code:** I read the supplied checkers. The tie-to-right convention, ±1/20000 rounding intervals, dual-bound logic in `reader.dual`, F_1/F_2 invariance checks and calibration-multiset checks match the paper.

**What I could not check:**
- I did not execute any code or obtain the pinned PPE files.
- I therefore could not confirm the printed columns, the 208-cell agreement, the 13! certificates, Table 1 optimality (which depends on certificate files not supplied), the hexadecimal example in App. F, any AceMath, MATH or WMT result, or the published-table audits.

**Most decisive check:** From the text alone, it is the §4.1 identities, which I confirmed. With data, it is running `verify_sixteen.py` and `verify_three.py` on the pinned GPQA files.

## Scores

- **Soundness: 4.0.** The theorems are correct as far as I could check, and the certificates are rigorous and mostly self-verifying. The deductions are hedged, and what is a mathematical guarantee versus an empirical finding is generally kept distinct. The deduction is for framing that lets an existence result read as practical risk, and for decision rules with no demonstrated advantage over interpolation.
- **Excitement: 2.5.** Theorem 1 is elegant. However, the practical lesson (report the budget you care about, or rank means) is modest, and the paper's own evidence shows the ambiguity rarely matters relative to sampling noise.
- **Overall: 3.0 (Findings).** This is a careful, honest, technically clean paper whose central practical stakes are small and whose presentation will limit its audience. **Potential after revision: 3.5,** if it is reframed around Theorem 1 and the finite-versus-population distinction, and the exposition is substantially clarified.
- **Confidence: 4.** I checked the core mathematics and arithmetic but none of the data-dependent results.
- **Reproducibility: 4.** Pinned public inputs and standard-library verifiers are provided. Some panels require model scoring runs, and raw scores are excluded.

**Oral presentation potential:** Limited. The identification result could make a crisp talk, but the empirical portion is diffuse. A poster suits the material better.
