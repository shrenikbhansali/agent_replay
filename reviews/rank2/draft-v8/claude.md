# Review: *What Pairwise Leaderboards Reveal About Best-of-K and How to Certify a Winner at an Unreported Budget*

**Core claim in one sentence:** Under strict scores and fixed grades, pooled balanced pairwise totals identify only F₁ and F₂ (and, more generally, the grade order up to rotation), so a short best-of-K table can leave the winner at an unreported budget open; the paper gives exact interval bounds, a finite-difference extrapolation with remainder, and minimax column placements that let a reader certify, or refuse to certify, a winner on the evaluated answers.

## Summary

The paper has a theoretical part and an empirical part.

**Theory**
- **Theorem 1 (§2.2, App. C).** If a reader sees one pooled total for every balanced matching, plus the pooled score multisets by grade, the mean of f(y) is identified iff f = a·C(y) + b([y]). Here C counts pass-over-fail wins and [y] is the cyclic grade word. Among the F_K, only F₁ and F₂ qualify.
- **Per-row totals (§2.3, App. B.1).** Even per-row totals can be compatible with any nonempty set of solved questions.
- **GPQA construction (§3, App. A).** Score exchanges on PPE-GPQA reproduce all 13 judges' F₁–F₁₆ to two decimals while flipping the winner at 32 by 2.25 pp.
- **Late columns (§4.1).** An exact finite-difference remainder shows that columns 30–31 (or 29–31) certify the archived winner.
- **Interval reader and optimal grids (§4.2–4.3, App. G–H).** An LP/dual "reader" bounds missing budgets. Minimax optimal recovery gives column placements, e.g. (2, 5, 10, 20, 30) at T = 32.

**Empirics**
- Audits of two published tables (§5.1).
- Prespecified masked tests on MATH and WMT22 panels (§5.2).
- A 16-panel retrospective census (§6, App. K).

## Strongest contributions

1. **A clean identification characterization.** The "circle" result (Thm 1) explains in one picture why pairwise accuracy and AUC-like summaries cannot determine top-1 selection, including the uniqueness of F₂ among the F_K. I checked the converse direction via C = Σᵢ(T−i)yᵢ − C(P,2) and the mod-N double-difference argument (App. C). They are correct as stated. Within my knowledge this characterization is new; the F₂–AUC relation itself is known, as the paper credits to Wang et al. 2026.

2. **A practically checkable extrapolation identity.** H_m with remainder (−1)^m(x_{m+1}−x_m)/C(T,m) is elementary but genuinely useful. I re-derived F_{T−s} = x₁ + Σᵢ(x_{i+1}−xᵢ)C(s,i)/C(T,i), and from it:
   - 2F₃₁ − F₃₀ = F₃₂ + (x₂−x₃)/496.
   - F₂₉ − 3F₃₀ + 3F₃₁ = F₃₂ + (x₄−x₃)/4960.
   - Combined error bounds of 0.217, 0.056 and 0.078 pp for m = 2, 3, 4.
   - From the printed columns (p. 4): centers 48.15/47.46 and 48.14/47.45, giving guaranteed leads of 0.256 and 0.579 pp (1797/3100, matching `verified_three.json`).

3. **Unusually careful certification engineering.** Exact rational duals and primal witnesses, a stdlib-only verifier, pinned hashes for public inputs, and explicit separation of the guarantee on fixed answers from population claims (§4.2, Limitations).

4. **Candid empirical reporting.** The paper reports that:
   - the pairwise leader wins at 32 on all five PPE tasks;
   - no census reversal clears a simultaneous bootstrap band;
   - interpolation chose correctly on all masked panels;
   - the WMT22 replication failed;
   - the call-cap trial was negative.

## Weaknesses (priority order)

1. **Practical significance is weak, and the paper's own data mostly shows this (major; excitement, not soundness).**
   - The headline ambiguity is an existence result built from extreme cross-row swaps of row maxima/minima (App. A.2). The paper admits it has "no evidence that training would produce such changes" (l. 273).
   - The joint GPQA criterion fails on MATH, MBPP+ and MMLU-Pro (l. 1005–1008), so Figure 1 is the most favorable task.
   - In §6.2, 213 of the 251 certified omissions have leads inside the prompt-bootstrap band, and only 58/515 omissions clear it. Sampling uncertainty, not reporting, is the binding constraint in this collection.
   - With interpolation correct everywhere (l. 484–489), the grid redesign raises certification counts (138→193) without any shown change in decisions.
   - The recommendations for practitioners ("report expected grade at the intended size; publish mean grade by rank") are sensible, but they follow from Eq. (1) alone and do not need the identification theory.

2. **The disclosure model in Theorem 1 is far richer than any actual leaderboard (moderate; scope).**
   - Theorem 1 assumes totals for *every* balanced matching on all slots. PPE discloses five unbalanced pairs touching ≤10 of 32 slots (App. K, l. 1766–1770).
   - The negative part (non-identification) therefore transfers to weaker reports a fortiori. The positive part (F₂ identified) does not apply to reports anyone publishes.
   - The circle argument also fails with ties (App. F). Ties are ubiquitous for discrete rubric judges, which is exactly the Abdaljalil audit setting.
   - The paper states all this, but the abstract's "characterize exactly what survives pooling" could be read more broadly than the model supports.

3. **Exposition is extremely compressed and hard to follow for an ACL audience (major; presentation).** Sections 2.3–3 interleave at least five disclosure models with different adversaries:
   - per-row totals;
   - pooled totals;
   - score multisets;
   - score-aware rematching;
   - completions with frozen displayed pairs.

   Key objects ("report", "completion", "balanced test", "certified within 0.1 pp" vs "strict") are defined in passing. Theorems 2 and 3 appear only informally in the main text; for example, "For 32 the best five are…" sits inside a theorem about ten columns. Table 2's criterion (within 0.1 pp) differs from §6.2's (strict certificate), which makes the counts hard to reconcile.

4. **Several central quantitative results rest on certificates not supplied for review (moderate; verifiability).**
   - Theorem 3's optimality and uniqueness (497/1,582-leaf proofs; `grid_check.json`, `optimum_*.json.gz`), Table 2, the census and Table 4 all depend on files outside the supplied material.
   - The App. H ordering lemma, via total nonnegativity of the Pascal matrix and Cramer's-rule sign arguments, reads plausibly. I could not check that the branch-and-bound leaves cover the search space.

5. **The masked evaluation is thin (moderate).**
   - It covers four math panels with two to four judges, two of them small (38–74 rows), and one failed translation replication.
   - The authors "knew prior source results" (l. 463).
   - The design grid is worst-case optimal over arbitrary row mixtures. Real profiles are smooth enough that log-linear interpolation beats interval midpoints on M7 (Table 4).
   - Whether minimax-over-mixtures is the right design criterion for real tables is not examined.

6. **Peripheral material dilutes the argument (minor).** App. M (call caps, post-hoc selected contrasts, "selection of examples is unadjusted") and the WMT AUC-vs-F_T prospective test connect only loosely to the paper's question. The conclusion nevertheless cites App. M.

## Classification of key claims

| Claim | Type | Assessment |
|---|---|---|
| Only F₁, F₂ identified among F_K (Thm 1) | Mathematical, under a stated model | Correct as far as I checked; limited scope (W2) |
| Per-row totals compatible with any solved set (§2.3) | Mathematical existence | Verified the block construction and the B.1 numbers (+3.23, ±93.75 pp) by hand |
| GPQA flip by 2.25 pp with 208 cells fixed | Empirical existence | Internally consistent: 11.5/512 = 23/1024 = 2.246 pp; totals and swap counts match `verified_sixteen.json`. Requires running `verify_sixteen.py` on public data, which I did not do |
| Any 13-judge order with ≥5.11 pp lead | Empirical existence | 157/6/512 = 5.11 pp and the 86-entry count match the evidence JSON; not executed |
| Late columns certify the winner | Mathematical + printed data | Verified |
| 138→193 certified winners | Retrospective, post hoc | Supported, but implies no better decisions (stated) |
| "Interpolation already chose correctly" | Empirical | Undercuts necessity; correctly reported |

## Most decisive check from the text

The decisive check is to recompute the §4.1 certificate from the printed columns and the remainder identity. It needs no data, and I confirmed it. The decisive check for the ambiguity claim is to run `verify_sixteen.py` and `verify_joint.py` against the pinned PPE files. The code reads correctly:
- `replay` checks strict crossing, every incident pass/fail edge on both tie sides, exposure balance by pass count, and calibration multisets;
- `verify_sixteen` checks exact F₁, F₂ and half-even rounding of K = 1–16.

I could not execute it (marked: requires data/computation). I also verified the count arithmetic: 515 = 11·26 + 4·57 + 1; 242 = 11·22; 900 = 15·60; 247 = 255 − 8; and Table 1 decision losses of 2B (0.044 and 0.062 pp).

## Questions for the authors

1. Is there any real panel (not a constructed completion) where powers-of-two interpolation picks a judge losing more than the prompt band? If not, what decision does the certification change in practice?
2. Does PPE itself already publish best-of-K curves? If so, what concrete published disclosure motivates the "reader with a truncated table" scenario?
3. How large does the GPQA ambiguity remain under plausible perturbations, e.g. bounded per-score changes or exchanges within a generator only? The 1.79 pp within-generator figure is a start.
4. Is there a partial characterization of Theorem 1 with half-credit ties, given that App. F shows the circle fails?
5. Why is worst case over arbitrary row mixtures the right grid criterion? Would a bounded-variation cap (already in `shape.py`) change the optimal placements?
6. How was the "Even" grid (2, 10, 17, 24, 32) chosen, and was it fixed before the masked tests?

## Revision suggestions

- Add a single table mapping each disclosure model to the result it supports (identified quantities, adversary, section).
- State Theorems 2 and 3 formally in the main text. Separate decision loss from recovery error throughout.
- Unify or explicitly reconcile the "within 0.1 pp" and "strict" certification criteria.
- Lead the practitioner message with the cheap, robust item: print F_T, or a late pair near the intended budget, plus mean grade by rank and the tie rule. Present the identification theory as the explanation.
- Move App. M and the WMT objective test to a separate note, or clearly label them as tangential.
- Include the Theorem 3 certificates and the census summaries in the reviewed supplement.

## Limitations and ethics

The Limitations section is adequate and honest: arbitrary scalar orders, fixed-pool scope, convenience sample, no population prevalence, possible training overlap. Ethical risk is low. One point deserves a remark: the score-aware rematching results show how a benchmark maintainer could steer pairwise leaderboards, and a short note on that would help. Data use relies on public archives and model cards; licensing is not discussed.

## Reproducibility

The GPQA checks are well engineered: pinned SHA-256 inputs, stdlib-only verification, and witnesses encoded as ordinals. The table auditor and the shape LP produce exact primal and dual certificates. The design optimality, masked tests and census rely on files not supplied here, and the College panel needs fresh model scoring runs.

## Scores

- **Soundness: 4/5.** Mathematics checked where tractable. Empirical claims are carefully hedged. The main gap is unexamined certificates for Theorem 3 and the census.
- **Excitement: 3/5.** An elegant identification result and a useful extrapolation tool, but worst-case, with weak demonstrated practical consequence, and hard to read.
- **Overall: 3.5/5 (borderline conference).** The work is technically clean, but its own evidence shows limited practical stakes, and the presentation would need substantial restructuring for an ACL readership.
- **Confidence: 4/5.**
- **Reproducibility: 4/5.**

**Current recommendation:** borderline accept (3.5). **Potential after revision:** 4 if the exposition is reorganized around the disclosure-model table and the authors show at least one realistic setting where certification changes a decision.

**Oral potential:** modest. Figure 1 and the "circle" make a memorable short talk, but the core message needs heavy technical scaffolding, and the practical payoff is mostly reassurance. It is better suited to a poster.
