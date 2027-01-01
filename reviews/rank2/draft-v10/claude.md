# When Does a Best-of-K Leaderboard Determine the Winner?

**Core claim.** The paper asks which reward-model ("judge") winners are logically determined at an unreported candidate count K by a short, rounded best-of-K table, with or without pool statistics such as coverage or the pass-count histogram. It gives exact, checkable certificates and shows that rival judges' extreme profiles can always coexist on common answers, so per-judge bounds are sharp for the comparison.

## Summary

The paper models best-of-K selection from a fixed pool of T binary-graded answers. Accuracy is F_K = w_K·x, where x holds the judge's mean grade by rank (Eq. 1). A rounded report defines interval constraints (Eq. 2).

**Theory.**
- Theorem 1, via Gale–Ryser/max-flow: any collection of rank profiles that each satisfy a majorization condition against a common pass-count histogram is jointly realizable on common answers.
- With only the pass rate known, this reduces to a box plus a sum constraint.
- Corollary 1: knowing coverage C = Pr(some answer passes) simply lowers the box ceiling to C.
- Corollary 2: worst-case decision loss decouples into per-judge LP endpoints.
- Eq. 6 gives a dual certificate a reader can check with arithmetic alone.

**Empirics.**
- A GPQA example (§2) shows that 16 early rounded columns, even with PPE's tested pairwise scores fixed, leave the K=32 winner open. Two late columns settle it.
- An M7 example (§4.1) shows that coverage alone converts an ambiguous comparison into a certified 1.32 pp lead.
- A retrospective audit of 515 omitted sizes on 16 panels (§4.2–4.3, Table 1, Fig. 2) finds:
  - interpolation picks every archived winner;
  - the table alone certifies 251 winners, coverage 316, and the full histogram 377;
  - few guaranteed leads exceed a paired prompt-bootstrap band.
- Two published tables are re-read (§5), and release recommendations are given (§6).
- The appendices add an identifiability theorem for pooled pairwise totals (App. D) and minimax column-design theorems (App. G–I).

## Strongest contributions

1. **Clean separation of prediction, identification and sampling (p. 1 table).** The paper is careful not to conflate "the report proves a winner on these answers" with "the judge is better on new prompts". The paper's own results make this point: requesting the missing column changes zero choices, and 319 of 377 certified winners sit inside the prompt band.
2. **Technically correct and reusable decoupling result.** Theorem 1 is a fairly direct application of Gale–Ryser. Its consequence matters, though: the multi-judge worst case reduces to independent per-judge LPs, so the reported ambiguity counts are genuine rather than artifacts of bounding judges separately.
3. **Coverage as a single shared statistic.** Corollary 1 is elegant and practically cheap. The M7 example shows a real conversion from "Skywork can win by 1.22 pp" to "PRM leads by ≥1.324 pp" using three printed cells and one statistic.
4. **Verifiability.**
   - Certificates use rational arithmetic.
   - Positive and negative claims are distinguished.
   - The paper is explicit that failed searches are not ambiguity proofs (App. A table).
   - The supplied code matches the paper's logic.
5. **Candour.** The limitations section is unusually frank: no deployed-decision improvement, a failed prespecified WMT22 transfer, post-hoc example selection, and a convenience sample.

## What I verified from the text

- **Eq. 1.** The weights are correct: rank i is the top of a uniform K-subset with probability C(T−i, K−1)/C(T, K).
- **§2.1.** I recomputed the weights and get 2F₃₁ − F₃₀ = x₁ + (x₂ − x₃)/496 exactly.
  - Estimates: 48.15 and 47.46. Per-judge error: 100/496 + 0.015 ≈ 0.2166 pp.
  - Guaranteed lead ≈ 0.2568 pp, consistent with "at least 0.256".
  - App. B: error 100/4960 + 0.035 = 171/3100 pp and lead 1797/3100 ≈ 0.5797 pp. This matches `verified_three.json`.
  - The (2^m − 1)e amplification and the listed costs (0.217, 0.056, 0.078) check out.
- **§4.1.** The coefficient identities hold: w₂₈,₁ = 7/8, the rank-2 coefficients cancel, and the residual sum is −3/32.
  - Bounds: 76.0964 and 74.7718, giving a lead of ≈1.3246 = 1242801/938240.
  - With C ≤ 84%, the lead is ≈1.154.
  - The consistency condition C ≤ μ ≤ TC holds.
- **Theorem 1 and Corollary 1.** The necessity argument and the adjacent-integer concavity argument are correct. So is the reduction of the right-hand side to min(rC, μ).
- **Count consistency across the paper.**
  - Table 1 columns each sum to 515.
  - 251 + 65 + 61 + 138 = 515.
  - App. L's 244/20/213/38 partition is consistent with 251 and 58.
  - 126 − 20 = 106; 377 − 58 = 319; 515 − 109 = 406.
  - `map.json` reproduces 58 above-band cases on three panels (21/18/19), guaranteed-above-band counts of 2/8/15, and 2 of the 20 M1/M7 cases.
- **App. D.3 example.** The U_a(K) formula checks, as do +3.23 pp at K=2 and 93.75 pp at K=32. The 900 and 247 missing-decision counts in §5 are also correct.

**What I could not check.** The underlying rank profiles, the LP endpoints, the bootstrap widths, the GPQA completion witnesses, and the minimax design certificates (App. I, 127 billion configurations) all require data or computation I did not run.

## Weaknesses (priority order)

1. **Decision relevance of the identification ambiguity is weak. The headline framing is somewhat misleading. (Major)**
   - The "only 251 winners" result concerns worlds with arbitrary non-monotone rank profiles and potentially many replicated rows.
   - The authors' own evidence suggests real profiles are far more regular: a measured variation cap certifies 461 of 515 (§6, App. K).
   - The strongest alternative explanation for the gap between "interpolation is always right" and "certification often fails" is that the information model is loose. It does not show that real leaderboards are fragile.
   - Negative counts are upper bounds once the original row count is imposed (l. 396–399). Only the GPQA construction shows ambiguity on original rows.
   - None of this is false, and it is disclosed. But the abstract and conclusion should lead with the identification/sampling decomposition, not with the 251 figure as if it measured practical risk.
   - What would change my view:
     - a realistic, publicly checkable constraint class under which many ambiguities persist; or
     - a case where certification changes a decision.
2. **The prompt-uncertainty yardstick is very conservative, and it drives the "above band" narrative. (Major/moderate)**
   - b is the 95th percentile of the maximum deviation over *all* pairs and *all* budgets in a panel. On GPQA this is 8.89 pp.
   - For a single decision at a single K, a per-pair, per-K interval is the relevant comparator.
   - The counts "58", "15" and "only two of 20" depend heavily on this choice.
   - The event "all gaps within b" is a bootstrap approximation. So ℓ − b has no formal coverage guarantee.
   - Report per-decision intervals alongside b.
3. **Clarity and organization. (Moderate)**
   - The prose is extremely compressed, with many unmotivated transitions (e.g., §2.2's completion model and the PPE tie rule).
   - Notation is overloaded:
     - L means pairs in §2.2 but lower endpoints in §3;
     - C means coverage, the pairwise count C(y) in App. D, and a grade block in D.3;
     - ℓ and l are used interchangeably.
   - Substantive results are buried in appendices. The minimax design Theorems 3–4 underlie §6's grid discussion, and literal-rounding sharpness also sits in an appendix.
   - Much of App. N (call-cap selection, an earlier null trial) is tangential.
   - A single table contrasting the disclosure models (table-only / +C / +h / +PPE pairs / +indexed pairs) would help considerably.
4. **"Two late columns settle it" is mathematically expected. (Moderate, presentation)**
   - F_T = x₁, and finite differences near T isolate the top ranks, so the late-column certificate is close to immediate.
   - The genuinely non-obvious part is the early-column ambiguity under fixed PPE pairs. That claim is an existence result for one specific disclosure set: preserving per-pass-count score distributions while allowing cross-generator score moves (l. 141–145).
   - The abstract should present it as such.
5. **Related-work gaps. (Minor/moderate)**
   - The combinatorics of Eq. 1 coincide with the unbiased pass@k estimator of Chen et al. (2021, Codex), which I believe is uncited.
   - The framework is a partial-identification analysis in Manski's sense; connecting to that literature would help position it.
   - I cannot assess novelty against the cited 2026 preprints (Dorner et al., Dewasurendra, Singh & Singh). The Dewasurendra citation is incomplete.
6. **Exact pass-rate assumption. (Minor)** Exact F₁ is rarely published. Rounded F₁ and rounded histograms are only partially handled (coverage rounding is; the others are deferred).
7. **Scope of the retrospective evidence. (Minor, acknowledged)**
   - The 16 panels are a convenience sample with shared families.
   - The M7 example was chosen post hoc.
   - The WMT22 transfer failed, which suggests the certificates help mainly on panels with well-separated curves.

## Questions for the authors

1. For the 264 table-only ambiguities, how many remain ambiguous when the original row count is fixed (or bounded)? Even a lower bound would help.
2. Is there a weaker, publicly reportable shape statistic than the measured variation V(x)? For example, a rank-wise bound from a small audit subsample. Could it recover most of the 461?
3. How do Table 1's last two rows change with per-pair, per-K bootstrap intervals instead of the simultaneous band b?
4. In §2.2, does the ambiguity survive if score exchanges are restricted to answers from the same generator?
5. In the 16 panels and in the two published audits, is exact F₁ derivable from public information? If not, how do the counts change with F₁ rounded?
6. What drives the WMT22 failure: homogeneous segments, small widths (13–15), or near-identical metric curves?
7. How does Theorem 2 (App. D) bear on the main-text claims beyond motivating §2.2?

## Revision suggestions

- Reframe the abstract around the three-way distinction. State prominently that the ambiguity counts describe worst-case logical possibilities under unrestricted orderings and replication.
- Move Theorems 3–4 (or a compact statement) into the main text, or drop the §6 grid comparison.
- Add per-decision sampling intervals. Consider a single "combined" statement that is honest about its approximate coverage.
- Unify notation and add a disclosure-model table.
- Cite the pass@k estimator literature and partial identification.
- Trim App. N.

## Limitations and ethics

The limitations section is adequate and candid. I see no ethical concerns: the work uses public benchmarks and scores, with no human subjects. One procedural note: the reference list includes a GitHub repository with analysis plans and a submission tag. Organizers may wish to confirm that any linked repositories meet anonymity requirements. I draw no inference about authorship.

## Reproducibility

The supplement is strong for arithmetic verification. It includes:
- standard-library verifiers with exact fractions;
- separate primal and dual certificates;
- an independent cross-check (`crosscheck.py`);
- a general table auditor.

The verification logic in the supplied files matches the paper. Examples:
- `coverage.py` reproduces the §4.1 arithmetic I re-derived.
- `verify_three.py` encodes the App. B identity.
- `decisions.py` checks interpolation signs with integer arithmetic.

I did not execute anything. Raw prompts, completions and per-item scores are excluded. The GPQA checks need pinned public downloads, and the AceMath panels need new scoring runs.

**Most decisive check from the text.** Re-deriving the §2.1 and §4.1 certificates and the Theorem 1 necessity/sufficiency argument. All three held.

## Scores

- **Soundness: 4/5.** The mathematics is correct where I checked it. Empirical counts are internally consistent and backed by verifiers, and claims are generally hedged. Points off for the conservative band choice and for framing that can overstate practical fragility.
- **Excitement: 3/5.** The decoupling theorem and the coverage result are neat and useful. But the authors' own evidence shows no decision impact, the information model is loose, and the audience is narrow.
- **Overall: 3.5/5 (borderline conference).** This is a technically clean, honest paper whose main value is conceptual and methodological. Its density and limited demonstrated practical consequence hold it back.
- **Potential after revision: 4.** This assumes clearer exposition, per-decision uncertainty, and reframing, or evidence under a realistic constraint class.
- **Confidence: 4/5.** I checked the central derivations and arithmetic. I could not verify the LP-based counts or the novelty relative to recent preprints.
- **Reproducibility: 4/5.** Exact certificates and offline verifiers are provided. Raw data and some scoring runs are external.

**Oral potential.** The GPQA "sixteen columns vs two" contrast and the one-statistic coverage certificate make a memorable talk hook. In its current compressed form, though, the paper is better suited to a poster unless the narrative is substantially clarified.
