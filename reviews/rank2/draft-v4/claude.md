# Review: *Every Reward Model Ranking from the Same Answers, Twice*

**Core claim in one sentence.** On PPE-GPQA, pairwise reward-model accuracy and best-of-32 accuracy are informationally decoupled under unusually rich disclosures: every pair of 13! orderings is jointly realizable. More generally, pooled balanced pairing identifies only F₁ and F₂. A linear-programming certificate can then say when a short best-of-K table settles a judge choice.

## Summary

The paper studies what a reader can infer about best-of-K selection accuracy (F_K) for a fixed answer pool from pairwise summaries and partial F_K tables. It makes five contributions.

1. **Result 1, two existence constructions on PPE-GPQA (§2, App. A).**
   - Re-choosing opponents with the actual scores puts any judge first in pair accuracy by 5 pp.
   - Same-grade score exchanges between rows realize any best-of-32 order by ≥5.11 pp. These exchanges preserve the displayed scores, each judge's per-grade score multiset, and every balanced full-pool pairing total.
   - With F₁–F₁₆ also disclosed to two decimals, two explicit completions flip the Athene/Nemotron winner by ±2.25 pp (Fig. 1).
2. **Theorem 1.** Under pooled balanced pairing reports, the average of f(y) is identified iff f = aC + b([y]), where [y] is a circular class. Among the F_K, only F₁ and F₂ are identified.
3. **An LP/dual reader for partial tables (§4.1), with Theorems 2–3.**
   - The decision loss of choosing the highest estimate is 2B, and this is tight. The randomized version gives 2(1−1/J)B.
   - At T=32, 10 rounded columns suffice for 0.05 pp; at T=64, 11 columns, with computer-certified optimal grids.
4. **Empirical findings (§5).** Reversals are rare in practice: 1.4 per million under random rematching, and 525/589 judge pairs never cross. A few exploratory cases where the summary choice matters (M1) are reported.
5. **Audits and masked tests (§6).** Two published tables are audited (246/247 omitted winners settled in Abdaljalil et al.). Masked tests on MATH and WMT22 show designed grids certify more decisions, although interpolation already chose correctly.

## Strongest contributions

- **The core arithmetic checks out wherever I could test it.** Details:
  - §2.1: 12 rivals × 11 switch rows = 132 rows. The lead is 139 − 11 = 128, and 128/2560 = 5%. The sharpness argument (min over 156 ordered pairs is 139, minus 11 forced unit gaps) is correct.
  - §2.2 ladder: the integer parts span 198–246, and moving to 203…214 / 241 needs ≤43 swaps, i.e., 86 of 16,384 entries. App. A's lower bound 2q ≥ 85 shows 43 is tight.
  - Completions: 246.5+4 = 250.5 and 243−4 = 239 give a lead of 11.5/512 = 2.246 pp. The other completion, 241.5 vs 253, gives the mirror image. The randomized bound is 23/2048.
  - The 2×2 swap table, the four-answer example (1001 vs its rotation 0110), the F₂ formula, and C = Σ(T−i)y_i − C(P,2) all check.
  - The App. C Sobol-style interaction identity is correct: D_P + D_O − D = 65.61 + 30.05 − 68.02 = 27.64.
  - The randomized-reader proof in App. F (expected loss ≤ 2B(1−Σp²)) is correct.
  - The counting identities hold:
    - 589 pairs = 390 + 24 + 30 + 136 + 6 + 3.
    - Table 3 crossings sum to 64.
    - There are 120 judge–panel profiles.
    - Missing decisions are 247 and 900.
    - Translation decisions are 39 = 12 + 14 + 13.
- **Theorem 1 is a clean and somewhat surprising characterization.** The mod-N/circular-word argument explains exactly what exhaustive pairing hides.
- **The certification tooling is sound by design.** `reader.dual` is a weak-duality bound valid for any rational coefficients, so soundness does not depend on SciPy's accuracy.
- **The empirical reporting is unusually honest.** The paper reports prespecified tests, a failed replication (WMT22), a negative prespecified trial (App. L), and the observation that interpolation never erred.

## Weaknesses (priority order)

1. **The framing is out of proportion to the evidence. Severity: major, misleading emphasis rather than error.** The title, abstract opening and introduction lead with "any ranking can coexist with any ranking." The paper's own evidence points the other way in practice:
   - Random rematching overtakes the leader about 1.4×10⁻⁶ of the time (§5.1).
   - 525/589 pairs never cross, and no reversal clears a simultaneous bootstrap band (§5.2).
   - Interpolation chose correctly on every masked panel (§6.2, Fig. 3).
   - Only 8 of 120 profiles have a missing-budget half-width exceeding ordinary prompt-sampling variation (§6.2, "How much uncertainty is left?").

   The last point implies that, for practitioners, the information gap studied here is usually dominated by prompt-sampling noise. That is the central practical takeaway, yet it appears in a single paragraph. The paper's existence results are correct as stated (§2 ll. 211–216; Limitations ll. 628–632), but the presentation invites readers to over-infer.

2. **The disclosure model is idiosyncratic. Severity: moderate, limited scope and insufficient motivation.**
   - Check 2 (all balanced pairing totals, grouped by pass count) is not something any benchmark publishes. The 2.2 swaps create row-wise extremes that cross an entire row.
   - Per-row score multisets by grade, or even per-row maxima, would detect them. Leaving such disclosures out is a modeling choice that should be stated and justified explicitly.
   - PPE itself releases best-of-K curves and the scalar archive (ll. 211–213), so the motivating "lab reports pairs only" scenario is weaker for this benchmark than the introduction suggests.
   - This is a scope issue, not a flaw. The paper should state the minimal extra disclosure that defeats each construction.

3. **Clarity and density. Severity: major for an ACL audience.**
   - The prose is extremely compressed. Key objects ("report," "completion," "indexed file," "circle," "exposure") are defined in passing.
   - Result 1 combines two quantifier structures that take several readings to parse.
   - The proof of Theorem 1 is sketch-level. The necessity step ("the same d₁ on every word") and the role of strictness deserve a full appendix proof.
   - Appendices refer to themselves (App. F → "Appendix F"; App. G → "Appendix G").

4. **The practical decision rule is weak. Severity: moderate.**
   - The prespecified ρ-minimizing rule with alphabetical tie-break picks COMET-QE on an uninformative [0,1] interval and loses 7.79 pp (ll. 576–583). The paper presents this as the certificate "telling us" there was no guarantee, but it is equally a failure of the default.
   - A practitioner needs an explicit fallback, such as interpolation or the last observed leader, when ρ is vacuous.
   - The certificates also concern fixed prompts only (ll. 355–357). Combining them with prompt uncertainty is mentioned but never developed, even though that is what a user would act on.

5. **Exploratory effects are presented prominently. Severity: moderate.**
   - The M1 result (3.22 pp, of which 1.21 pp comes from reweighting alone) uses unadjusted intervals on selected examples. M7 shows 0.27 pp [−0.50, 1.48].
   - The prespecified App. L trial found negative gains.
   - The paper says all this, but Fig. 2 and §5.2 should label M1 as illustrative and not support any recommendation from it.

6. **Smaller inconsistencies and implementation issues. Severity: minor.**
   - §5.1 reports two averaging gains, 64.45 → 64.77 (0.32 pp) and "only 0.018 pp," without reconciling them.
   - §6.1 allows ±1 unit of the last printed place, but `reader.cells` hard-codes ±½ unit. It is unclear which path produced the audits; `table_audit.py` was not supplied.
   - `reader.verify` relies on `assert`, which disappears under `python -O`.
   - In `verify_joint.main`, setting `RANK_PRIVATE` without `SLURM_JOB_ID` raises an uncaught `KeyError`.

7. **Novelty positioning. Severity: minor to moderate, and I am uncertain here.**
   - The broad fact that AUC/pairwise metrics do not determine top-heavy metrics is long known in ranking and IR. Krichene & Rendle is cited; the AUC-vs-top-k literature more broadly is not discussed.
   - The new contributions appear to be the circular characterization, the certification machinery and the optimal designs.
   - Several closest comparators (Wang et al. 2026 on F₂ vs pair accuracy; Viola 2026; Dorner et al. 2026) postdate or are beyond what I can reliably assess. The precise delta, especially over Wang et al., should be stated.

## Questions for the authors

1. What does Wang et al. (2026) already establish about F₂ and pair accuracy? Is the "only F₁, F₂" conclusion new there or here?
2. Would per-row, per-grade score multisets (or per-row max/min) block the §2.2 construction? What is the weakest such disclosure that does?
3. Please reconcile the 0.32 pp and 0.018 pp averaging gains in §5.1.
4. Which tolerance (½ or 1 unit) and which code path produced the §6.1 audits?
5. Were the M1 panel, the 1,536 cap, and the AUC/F₂/F₃₂ contrast fixed before the outcomes were seen?
6. On how many of the 120 profiles does the missing-budget ρ exceed the simultaneous prompt band *at the decision level* (winner change), not just per-judge half-width?
7. Can you give a recommended fallback rule for vacuous certificates and re-run the WMT22 and MATH masked tests with it?

## Revision suggestions

- Retitle and reframe around "what summaries guarantee vs. how often decisions change." Move the prompt-noise comparison (§6.2) into the abstract and introduction.
- Add a one-table glossary of disclosures and a full proof of Theorem 1 in an appendix.
- State the minimal disclosure set that defeats each construction.
- Specify a fallback rule, and replace `assert`-based verification with explicit checks.
- Label the M1 and IFEval examples as illustrative.

## Limitations and ethics

The Limitations section is candid about logical-possibility constructions, fixed-prompt scope, convenience panels and possible contamination. It should add that missing-budget uncertainty is usually smaller than prompt-sampling uncertainty.

Ethical risk is low. One could read the §2.1 opponent-selection result as a recipe for benchmark gaming, but the authors explicitly disclaim evidence of such behavior. All data are public.

## Reproducibility

**What I verified from the pages and the supplied code:**
- the arithmetic listed above;
- consistency of `verify_gpqa.py` with §2.1 (tie rule, 11 switches per rival, the sharpness loop, and the 128 lead as 139 − 13 + 2);
- the `verify_joint.prove` logic, where adjacent gaps over all distinct model pairs certify all permutations;
- the `pack`/`replay` gain accounting (top-block grade change = second − first);
- `verify_sixteen` targets matching Table §2.2: GOALS {+4, −4} and {−5, +10}, and lead 23/1024.

**What I could not check:**
- the certificate files (`gpqa_certificate.json`, `sixteen_ordinals.json`), the Table 1 leaf certificates, and `release_check`/`table_audit.py`;
- actual execution on the pinned PPE files;
- all empirical numbers in §§5–6, including the 1.4-per-million figure, Tables 2–5, and the WMT22 results. These require data and computation I did not have.

**Most decisive check:**
- *From the text:* the §2.1 counting/sharpness argument together with the §2.2 ladder and its App. A lower bound. Both hold.
- *Overall:* running the three GPQA verifiers on the pinned files.

## Scores

- **Soundness: 4.0.** The theory is correct where I could check it, and the arithmetic is consistent throughout. Empirical claims are appropriately hedged. Deductions are for a sketch-level proof of Theorem 1 and unreconciled minor numbers.
- **Excitement: 3.0.** The characterization and certified designs are elegant, and "publish rank means" is a useful, actionable norm. However, the paper's own data show limited practical stakes, and the high-level phenomenon is partly folklore.
- **Overall: 3.5 (borderline conference).** This is a technically clean, honest paper whose presentation oversells the existence results and is hard to read. **Potential after revision: 4.0**, if it is reframed and clarified and Weaknesses 2 and 4 are addressed.
- **Confidence: 3.** I checked the mathematics carefully, but novelty against several 2026 works is uncertain to me.
- **Reproducibility: 4.** Public pinned inputs, arithmetic-only verifiers and stated protocols are provided. Certificates, model-scoring runs and some tools were not in the supplied material.

**Oral potential.** Figure 1, with identical tables and opposite winners, makes a strong talk hook. The theory and the "rare in practice" counterpoint would suit a well-framed oral, but as written the paper is better suited to a poster.
