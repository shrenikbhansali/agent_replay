# Review: *What Can a Reward Model Leaderboard Certify About Best-of-K?*

**Core claim.** Summaries of reward-model selection accuracy reported at a few budgets K, and even all pairwise win totals, generally do not determine best-of-K accuracy at unreported budgets. The paper characterizes exactly what is identified, gives provably optimal budget placements for short tables, and provides a checkable certificate for reading published tables.

## Summary

The setting is a fixed finite pool. For each question, a judge picks the highest-scoring member of a uniform K-subset of T slots. With mean grade x_i at rank i, F_K = w_K x, where w_Ki = C(T−i, K−1)/C(T,K) (Eq. 1). The paper then makes six contributions:

1. **Theorem 1.** Under an idealized disclosure of win totals for every equal-exposure pairing, a per-question functional has a determined average if and only if it is affine in the pooled win count C plus a rotation invariant. Among the F_K, only F_1 and F_2 qualify.
2. **College Math construction (§2.1, App. G).** Sparse score edits make all 24 orderings of four judges at K = 64 compatible with stratified pair totals and the rounded F_1, …, F_16.
3. **Theorem 2.** An optimal-recovery LP gives the minimax curve error B_k from rounded reports, with decision regret 2B_k for a deterministic reader and 2(1−1/J)B_k for a randomized one.
4. **Theorem 3.** At 0.05 pp, eleven columns are necessary and sufficient at T = 64, and ten at T = 32. Exact optimal grids are certified by a branch-and-bound proof that relies on total nonnegativity of the Pascal matrix.
5. **Audits of two published tables (§4.1).** The rubric comparison resolves 246 of 247 omitted budgets. The prompt-change comparison resolves 22 of 900 omitted signs.
6. **Empirical sections.** A masked test (§4.2), a crossing census of 16 panels (§5), and an exploratory comparison of choosing by within-question AUC versus by F_32.

## Strengths

- **Clean identification result.** I verified C = Σ(T−i)y_i − C(P,2) and that F_2 = [PN·AUC + C(P,2)]/C(T,2) on a mixed question. So F_2 is determined by pooled pair counts, while equal-weight mean AUC is not (l. 173–180). This is a precise and useful explanation of why pairwise and best-of-K leaderboards can disagree. As far as I know, the circular-word characterization in Theorem 1 is new, though I am not certain no prior result in the toric-order literature covers it.
- **Sound decision analysis.** I re-derived the randomized-reader bound in App. B line by line. Its key step, c_i − 2Bp_i ≤ τ, holds whether or not p_i > 0. The lower-bound construction (§3.1, l. 251–264) is valid for balanced pools.
- **Exceptionally honest empirics.** The paper states plainly that:
  - interpolation already picks the true winner on every masked panel (l. 440–444);
  - reversals are rare (525 of 589 pairs never cross);
  - prompt-sampling uncertainty usually exceeds the arithmetic ambiguity (§5.1);
  - the prespecified direct-selection trial was null or negative (App. H);
  - the 3.22 pp contrast is exploratory.

  Existence results are consistently separated from likely effects (l. 211–213, App. A, l. 895–900).
- **Strong artifact design.** The verifier uses exact rational arithmetic and needs no optimizer, with independent re-implementations of key checks.

## Arithmetic and consistency checks I performed

- **Figure 1 / App. A.**
  - Both hex words have popcount 32.
  - Judge A's top bits are 1 and judge B's are 0.
  - Each moved 8-slot block contains 4 passes, so the shift j/N − i/P is zero.
  - d_1 = 0. I derived d_2 = 56·8 − 8·56 = 0, so F_2 = ½ exactly, as Theorem 1 requires.
  - I did **not** compute d_3, …, d_16 (this needs computation).
- **C(63,10) ≈ 1.278 × 10¹¹**, matching "over 127 billion."
- **Table 1 and Theorem 3.**
  - The tolerance e = 1/20000 matches two-decimal rounding.
  - The thresholds are consistent: 0.050428 > 0.05 > 0.030805 at T = 64, and 0.053711 > 0.05 > 0.022237 at T = 32.
  - The 0.062 pp decision bound equals 2 × 0.030805, rounded up.
- **Census (Table 3).**
  - Pair counts sum to 589 and crossings to 64.
  - The judge counts give 120 judge–panel profiles.
  - 66,752 = 1043 × 64, and 120/1043 = 11.5%.
  - 900 = 15 × 60 omitted budgets; 247 = 255 − 8.
- **Rubric witnesses (practice2.md).** By hand, the Moderate, Lenient and Strict top-block sizes reproduce the stated pooled frequencies (0.497, 0.768, 0.111), medians (0.490, 0.799, 0.057), and Strict counts [10, 5, 1]. I did not verify the 24 expected values (this needs computation).
- **App. A ambiguity example.** Both profiles have AUC 3/4 and a full-budget gap of 1/3. Confirmed.
- **Code reading (ten.py).**
  - `simple` implements (1−2e)b + e(1 − 2C(T/2,k)/C(T,k)), matching the step-perturbation bound on p. 4.
  - `perturb` enforces |w_s h| ≤ e over the entire box cover.
  - Bareiss back-substitution uses floor division, but the residual check in `kernel` catches any inexactness.
- **Small discrepancy.** Table 5 gives 76.99 − 76.71 = 0.28 on M7, while l. 511 and the abstract say 0.27. This is presumably unrounded arithmetic, but it should be reconciled.

## Weaknesses (priority order)

1. **Presentation severely limits accessibility (major).** Key objects are introduced in one or two sentences each: "file", "indexed file", "circle [y]", count strata, "transcript".
   - The proof of Theorem 1 (l. 135–172) and App. C compress multi-step arguments into single sentences, for example "The residues place every pass into the gaps … up to the origin."
   - The abstract packs in seven numerical claims.
   - An ACL reader cannot reconstruct the main results without the supplement.

   This is a writing problem, not a soundness one, but it is the main barrier to impact.

2. **The practitioner payoff is thin relative to the machinery (moderate–major).**
   - The headline recommendation, release x or the full curve (§7), follows immediately from Eq. 1 and the triangularity of W.
   - The optimal designs improve *certification* but not *choices*: true loss is zero under every rule, and midpoint or log interpolation suffices (Table 4).
   - Prompt uncertainty dominates in 112 of 120 profiles (§5.1).
   - The supplement states that a targeted screen found no further peer-reviewed table meeting the auditor's preconditions beyond the two used. That scarcity of applicable tables belongs in the main text, because it bounds the reach of §3.3.

   None of these claims is false. The practical contribution, however, is of limited scope, and l. 80–84 and the title somewhat oversell it.

3. **The motivating AUC-versus-F_32 contrast is misleadingly placed (moderate).** The 3.22 pp figure appears in the abstract and introduction (l. 51–55) without qualification, yet it was chosen post hoc ("After seeing this contrast", l. 500), while the prespecified trial was negative.
   - The "AUC" here is an equal-weight within-question mean, not the pooled pairwise accuracy that common benchmarks report. The Table 3 caption concedes this.
   - Table 5 shows F_2, which equals pooled pairs, already recovering 1.21 of the 3.22 pp on M1. That decomposition should be stated, since it directly connects to Theorem 1.

4. **Theorem 3's certificate rests on a lemma the verifier does not check (moderate).**
   - Each leaf checks a witness only at the *nearest* grid. Extending it to the whole box relies on the ordering lemma in App. C: moving a report toward k cannot increase the noiseless radius.
   - That lemma's proof relies on parity and sign claims for Cramer coefficients and on a "common signed extremizer," and allows zero minors. It is stated in about 15 lines.
   - The authors themselves show (App. C, T = 15) that the analogue fails under rounding, so precision matters here.
   - The theorem is plausibly correct, but it is "machine-checked" only conditional on this lemma.

5. **Worst-case model pessimism (minor–moderate).** The bounds range over arbitrary x ∈ [0,1]^T. App. E addresses monotonicity, but smoothness or near-monotone profiles might yield the same certification gains without redesigning tables.

6. **Thin masked evidence (minor; acknowledged).** M1 and M7 share both judges and the PRM lineage, and L-G and L-M have 74 and 38 questions.

7. **Minor wording issues.**
   - "Moving five columns" (abstract): powers of two and the design share K = 2, so only four columns move.
   - "All 24 rankings … remain possible" (abstract) should say "are compatible with hypothetical score arrays."
   - "Prospective analysis of existing data" (l. 409) is better phrased as "pre-registered analysis of unexamined joins."

I checked that the tie policy, rounding convention, bootstrap design and data screening are documented in Apps. A, F and G. They are not missing.

## Questions for the authors

1. Can you give a complete proof of the App. C ordering lemma, including the zero-minor and equality cases? Is any part of it machine-checked?
2. How do the optima in Theorem 3 and Table 1 change when F_1 is rounded rather than exact?
3. On M1, M7, L-G and L-M, how many budgets are certified if the reader additionally assumes nonincreasing x?
4. Why 0.1 pp as the certification threshold, and how sensitive is Table 2 to it?
5. Could you report the F_2-versus-AUC versus F_32-versus-F_2 decomposition of the 3.22 pp contrast with intervals?
6. Is 0.27 versus 0.28 on M7 a rounding artifact?
7. Does Theorem 1 hold with unequal question weights inside a count stratum?

## Revision suggestions

- Add a notation table and a worked T = 4 example of files, circles and rotations before Theorem 1.
- Expand the proofs of Theorem 1 and App. C, moving material from the empirical sections if space requires.
- Rewrite the abstract and introduction to lead with Theorem 1 and the audit tool, and label the 3.22 pp result as exploratory.
- State explicitly in §3.3 how few published tables currently admit the audit.
- Present the masked-test outcome as "assurance without decision change" in the abstract (partly done already).

## Limitations and ethics

The limitations section is thorough: fixed-benchmark conditionality, scores independent of subset composition, exclusion of voting and listwise rerankers, grade validity, and small masked fields. I would add the scarcity of auditable tables. The ethics statement appropriately notes that the constructions show how evaluators could alter rankings within stated constraints. Risk is low, and the released materials exclude prompts and per-item scores.

## Reproducibility

The offline verifier (`release_check`, `ten.py`, `ten_exact.py`) is unusually strong: exact arithmetic, hashed certificates, and two independent implementations. I read the excerpted code but could not execute it.

- The certificate files, the dk checks for k ≥ 3, the 94 reader audits and the rubric expected values all require computation I did not perform.
- The College Math source-level check requires two new model scoring runs.
- Raw scores and prompts are excluded.

## Most decisive check

From the text alone, the most decisive check was the Figure 1 / Theorem 1 consistency (F_2 = ½ exactly from the hex construction), together with the threshold logic of Table 1. The most decisive *computational* check would be replaying the (64,10) and (64,11) certificates, combined with an independent proof of the App. C lemma. These would settle the abstract's "ten cannot" claim.

## Scores

- **Soundness: 4.0.** Every derivation and count I could check holds, and empirical claims are carefully scoped. Theorem 3's certificate depends on a tersely proved lemma, and several results require unrun code.
- **Excitement: 3.0.** Theorem 1 cleanly explains pairwise/best-of-K divergence, and the audit tool is elegant. Practical stakes are modest by the authors' own evidence, and the audience is niche.
- **Overall: 3.5 (borderline conference).** This is a technically clean, honest paper whose contribution is real but narrower than its framing, and whose density will hinder ACL readers. **Potential after revision: 4.0**, if presentation is substantially improved, the App. C lemma is fully proved, and the motivation is reframed.
- **Confidence: 3.** I checked the arithmetic and core proofs, but did not fully verify the Theorem 1 circle-recovery step or App. C, and could not run the supplement.
- **Reproducibility: 4.** The exact verifiers are excellent. Source-level replication of some panels requires excluded data and model runs.

**Oral presentation potential.** Modest. Figure 1 is a memorable hook, and Theorem 1 has a crisp message, but most of the content is proof machinery better suited to a poster with an accompanying technical appendix.
