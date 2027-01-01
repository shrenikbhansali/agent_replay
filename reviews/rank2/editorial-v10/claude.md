# Editorial decision: reward-model best-of-K certification archive

**Coverage check.** The packet is complete: all thirteen papers with appendices, the two-page note, and the evidence sheet. Extraction garbled several binomials and the note's equations. I reconstructed them, and the note's certificate checks out. It is valid for every compatible ordering, because each row's passes contribute at most the sum of its m largest residual coefficients. I could not run `histogram_check.py` or `crosscheck.py`, so every histogram count below is unverified by me.

## 1. Two choices

### Strongest completed paper as written: V9

V9 narrowly beats V8, and the margin is substantive, not cosmetic.

- **Sharpness.** V9 proves that the table-only endpoints are jointly attainable on common binary answers (the shared-u threshold construction, §4.2). This turns "264 not certified" (V8's status) into "264 admit a different winner." Without that result, V8's headline count is only a conservative bound.
- **Honest headline.** V9 leads with the sobering 515/515 interpolation result.
- **Cleaner theorems.** Theorem 2 is a clean minimax decision loss of 2B_K. Theorem 3 is restated correctly.
- **Self-undercutting finding.** V9 reports that Even beats the minimax Design on guaranteed-above-band leads, 34 versus 15.

V9's weaknesses:
- The abstract stacks roughly ten claims.
- The opening puzzle relies on extreme score swaps.
- Its ambiguity counts allow arbitrary pass-count compositions, which is exactly what the note exposes.

**Compact comparison of V6–V9**

| | Opening / structure | What it adds | Claim discipline | Main weakness |
|---|---|---|---|---|
| V6 | GPQA puzzle, then opponent reassignment ("13 judges in any order", (13!)² in §2) | Corrects V5's "three columns" to two (0.256 pp guarantee) | Abstract uses "8 of 120 profiles", which compares single-judge accuracy uncertainty with a band, not decisions | Two papers fused. Randomization material dilutes the question. |
| V7 | GPQA report first, then identification. Opponent material demoted to one paragraph. | IFEval close call: certified lead 0.099 pp versus band 7.96 pp. Honest WMT failure in the abstract. | Best prose. "Where a report measures matters more than how many." | No decision-level count against the prompt band. Bounds are only conservative. |
| V8 | Identification first | Per-row proposition. The 2×2 table (244/20/213/38). Powers→Design 138→193 of 242. | Good, but "unresolved" is not yet "ambiguous" | Still carries the WMT AUC null and the call-cap material |
| V9 | Three-report table. Identification first. | Sharpness construction. Theorem 2 as decision loss. Even vs Design. Shape assumption (16/120 monotone). | Strongest | Dense abstract. Heavy §2.3 and §3. |

The arithmetic checks out:
- 251 + 264 = 515, and 244 + 20 + 213 + 38 = 515.
- The 515 omissions decompose as 11 panels at T = 32 with 26 each (286), 4 panels at T = 64 with 57 each (228), and RB2 with 1.
- The common omissions are 242 = 11 × 22.
- The GPQA remainders work: 0.69 − 2(100/496 + 0.015) ≥ 0.256, and 0.69 − 2(100/4960 + 0.035) ≥ 0.579.
- The observed GPQA lead is 3.5/512 = 0.684 pp, matching the evidence sheet.

### What I would submit: a reframed V9 that absorbs the note

I would submit V9 reframed as a **disclosure ladder**, described in §3. The strongest rival is "V9 with the note pasted in as §6.3." That option is cheaper, but it keeps V9's most attackable headline, "264 permit a different winner if the number of questions is unrestricted." The note shows that 126 of those 264 vanish once the reader knows a quantity any benchmark already has. A paper whose headline ambiguity shrinks by half under realistic side information should lead with the realistic rung.

The other rival is B, the coupling paper. It has the cleanest single theorem in the archive (an exact 83.69% maximum, with attaining files). But its stakes require a designer who deliberately coordinates draws through one shared coin. That is adversarial curiosity, not a reader's problem.

### Lost insights in earlier branches

- **V2** had the best framing ("what can a benchmark establish at a budget it omits?"). It also had the most vivid synthetic example: four questions, every mean 50.00% through K = 16, and a 100 pp gap at 64. Keep that example as a one-line aside.
- **V1**'s certifying-versus-choosing distinction survives. Its prespecified null (direct evaluation no better than pairs) belongs in the limitations section.
- **A, B, C and X** (opponents and shared randomness) form a coherent second paper. Do not merge them.
- **V3** (menu expansion) is a separate paper with its own failed primary prediction.

## 2. What the new evidence changes

### The argument is correct, with stated scope

The note's argument has three parts:
- **Constraint.** The prefix inequalities Σ_{i≤r} x↓_i ≤ Σ_{i≤r} c_i say that x is majorized by c. The histogram also fixes F1.
- **Realization.** Realization under replication is the Gale–Ryser flow argument.
- **Joint attainability.** This holds because each judge orders the same row-level slots independently.

The note handles replication honestly. The 377 guarantees hold at the original row counts. The 138 remaining ambiguities are only an upper bound at those counts.

### Originality

Originality is modest. The majorization hull already appears in V9's Appendix J, there used only together with monotonicity. What is new is using it without a shape assumption and counting its effect.

### Practical significance, with realism as the strongest asset

The histogram has three properties that make it realistic side information:
- It is judge-independent: T+1 numbers, printed once.
- It needs no judge calls.
- It is computable from public pools and grades (PPE, AceMath, RB2) even when a paper reports only rounded columns for a new judge.

It is also equivalent to the pool's exact coverage curve, which many best-of-N plots show as an "oracle" line.

Two caveats limit this. Printed coverage curves are rounded, and the note uses the histogram exactly. Robustness to interval-valued histograms is untested, and the paper must say so.

### Prompt uncertainty

This is sobering.
- 319 of the 377 certified winners have measured leads inside the paired band.
- At M1/M7 sizes 20–29, the histogram certifies every winner by at least 1.15 pp, but only two of those minimum leads clear b.
- The certified GPQA winner leads by 0.684 pp on 512 rows. The census band on its 508 complete rows is 8.89 pp. These two row sets must not be combined numerically.

Certification is a statement about archived answers. It says almost nothing about deployment.

### Dependence

- All 20 above-band cases the short table missed lie on two panels at ten adjacent sizes. Treat them as one phenomenon, not twenty.
- The "2 → 15" column in the note coincides numerically with V9's unrelated Powers→Design "2 → 15" on 242 omissions. Verify that this is not a transcription error, and label the two separately.

### What could change behavior or belief

1. **Belief.** Even exhaustive, balanced pair totals fix only F1 and F2 (Theorem 1). Empirically, the F2 leader, the choice a pairwise leaderboard licenses, misses 79 of 515 omissions. Interpolation from a table misses none.
   - Caveat: the 79 almost certainly concentrate on IFEval and GaoKao. V9's Table 3 shows F2 loss of 0.00 elsewhere. Report the distribution of losses across the 79, or this claim overstates.
2. **Practice.** Print late columns and the pass histogram, or the rank-mean vector. These are cheap and judge-independent.

What the data support: exact provability gains on a 16-panel convenience archive. What is editorial aspiration: better model choices. The evidence sheet kills that aspiration outright.
- Only 7 of 515 omissions have disjoint leader sets at the printed neighbors.
- The nearest printed size misses only 3.
- Certification changed zero choices.

### The most damaging objection

"Nothing is decided differently. Interpolation is always right. The worst cases use adversarial score arrays and synthetic panels. The certified gaps sit mostly inside prompt noise."

This objection cannot be fully resolved with the existing evidence. It can be contained:
- Concede it in the abstract.
- Reframe the paper as measurement theory: what a citation of a leaderboard can *prove*, the question behind LASeR-style uses.
- Use the histogram to retire the unrealistic-panel half of the objection.

The paper must not claim improved selection.

### The strongest version without my favorite result

Remove the histogram and you get V9: coherent, but with an attackable headline. Remove Theorem 1 instead and you get a tighter, practical reporting paper. It loses the answer to the inevitable reviewer question, "why not just use pairwise accuracy or AUC?" I keep both results and compress Theorem 1.

## 3. The paper to submit

**Title.** *What a Leaderboard Proves About Best-of-K: Pair Totals, Late Columns and Pass Counts*

**Discovery.** What a leaderboard can prove about best-of-K depends on what and where it measures. Even exhaustive pair totals fix only K ≤ 2. Sixteen early columns can leave the winner at 32 open while two late ones settle it. One judge-independent pass-count histogram raises provable omitted winners from 251 to 377 of 515, without changing any choice interpolation would make.

**Abstract (about 150 words).**
> A reader choosing a reward model for best-of-K selection often has only a leaderboard: pairwise accuracy or selection accuracy at a few K. What do these numbers prove at an omitted K? With strict scores, pooled totals over every balanced pairing identify best-of-K accuracy only for K ≤ 2; they recover each question's grades around a circle but not where the top lies. On GPQA, two score assignments agree on every tested score and all 208 rounded accuracies through K = 16 yet reverse the winner at 32, while two late columns certify the archived winner. We give exact, solver-free certificates for short tables. Across 16 archived panels, interpolation from powers-of-two tables picked all 515 omitted winners, but the table alone proved only 251. Adding the judge-independent histogram of passing answers per question proves 377, including all 58 leads exceeding a paired prompt-bootstrap band. Most certified leads remain within prompt noise.

**Opening demonstration.** V9's Figure 1, immediately paired with the "cover column 29" box from V7 §4.1. It shows 208 identical cells with opposite winners, then two late numbers settling the choice. Follow at once with: "These completions move scores between extremes; the pairwise leader actually wins at 32 on all five PPE tasks."

**Main results.**
- **Theorem 1 (identification).** The circle characterization, including the score-multiset disclosure, as in V9 §2.2.
  - Proof idea: rectangle swaps reveal pass gaps modulo N. Cross-row rotations preserve every total.
  - Give the statement, the 4-answer example, and intuition in the main text. The proof goes to the appendix. The per-row proposition becomes a one-sentence remark.
- **Theorem 2 (exact reading).** Given T, exact F1 or the histogram h, and rational column intervals, the per-judge LP endpoints are jointly attainable on common binary answers. Hence ρ_j is the exact worst loss: a supremum under literal rounding, and attainable under replication when h is given.
  - Proof: the shared-u threshold construction (V9) and the Gale–Ryser flow (note).
  - Certificates are dual coefficients, checkable by hand.
- **Proposition 3 (where to measure).** The exact finite-difference remainder F_T − H_m = (−1)^m(x_{m+1} − x_m)/C(T,m), plus minimax decision loss 2B_K and the optimal grids, compressed into one table. Report honestly that Even beats minimax on above-band guarantees.

**Most memorable exhibit: the disclosure ladder**

| Report | Strict winner proved | Alternative winner possible | Some choice can lose > 1 pp | Above-band leads proved (of 58) | Guaranteed lead > band |
|---|---|---|---|---|---|
| Pair totals (any number) | K ≤ 2 only | — | — | — | — |
| Powers-of-two table + F1 | 251 | 264 | 183 | 38 | 2 |
| + pass histogram | 377 | ≤ 138 | 80 | 58 | 15 |
| Rank means / target column | 515 | 0 | 0 | 58 | — |

Pair this with V8/V9's 2×2 table against the prompt band.

**Crucial control.** The heuristic baselines on the same 515 omissions:
- Interpolation: 0 misses.
- Nearest printed size: 3 misses.
- Leader at K = 2, the pairwise-licensed choice: 79 misses, with the loss distribution reported.
- Target-column requests on failure: 264 requests, 0 changed choices.

This control carries the "assurance, not accuracy" claim, and it ties Theorem 1 to data.

**Page allocation.**

| Section | Pages |
|---|---|
| §1 Introduction + Figure 1 + ladder preview | 1.0 |
| §2 Theorem 1 | 0.9 |
| §3 Exact reading, including the histogram (Theorem 2) | 1.3 |
| §4 Where to measure (Proposition 3, Table 1, Even vs Design) | 0.9 |
| §5 Census, ladder, 2×2, heuristic control | 1.6 |
| §6 Rubric audit (246/247 plus the two explicit panels at K = 3); masked MATH and failed WMT in one paragraph | 0.8 |
| §7 Related work: Dorner ROC, Wang F2/AUC, optimal recovery, pass@k identifiability | 0.5 |
| §8 Recommendations | 0.4 |
| Figure slack | 0.6 |

**Keep.** V9 §§2.1–2.2, 3 (compressed), 4, 5.1, 6.2, Appendices C, G, H, I and J. V8's 2×2 framing. V7's opening order.

**Demote to appendix.** V9's per-row proposition; the sparse College Math certificates; the Wang audit (one sentence in the main text); the shape analysis. Cite the 0.10 common variation cap, which fits only 43 of 120 profiles, as evidence that smoothness assumptions are unrealistic.

**Drop.** Opponent reassignment and the (13!)² result; random-rematching probabilities; V9 Appendix D's held-out opponent study (if any of it survives, use the corrected common-priority description of the 6.91% figure); the call-cap selection study; the WMT AUC null; the 461 oracle-variation count; Figure 3.

**Material caveats (exact wording).**
- "All guarantees concern expected grades on the evaluated questions and answers, not new prompts, generators or retrained models."
- "Interpolation selected the archived winner at every omitted size; certification changed no choice. The gain is in assurance, not accuracy."
- "Ambiguity counts permit arbitrarily many synthetic questions; with the histogram, 138 is an upper bound at the original row count."
- "We use the pass histogram exactly; we have not analyzed rounded or interval-valued histograms."
- "The 20 above-band cases left open by short tables come from two panels and ten adjacent sizes; they are one phenomenon."
- "The band b is a separate archive estimate, approximate for discontinuous selection; comparing a worst-case lead with b is not a coverage guarantee."
- "The GPQA completions move scores between extremes; they show what disclosures permit, not what training produces."

**Dependencies.** Each piece sets up the next:
1. Theorem 1 explains why the report must be selection columns rather than pair totals.
2. The puzzle shows that location beats count.
3. Theorem 2 makes every ladder count exact.
4. The histogram is the rung a publisher can add for free.
5. The census and control measure what each rung buys and where it stops mattering.

The randomization line (A/B/C/X) shares only the archive, so split it off.

## 4. Three changes for a skeptical reviewer, and a candid judgment

1. **Concede the null up front.** The abstract and §5 should state that certification changed no choices. Show the heuristic control, including the 79 F2-leader misses with their losses.
2. **Replace the unrestricted-panel headline with the ladder.** Lead with the realistic histogram rung. Show that it is computable from public pools without judge scores.
3. **Cut the randomization material and make the verifier the artifact.** Compress Theorem 1 so the paper has one question and one artifact: the solver-free verifier.

**Judgment.**
- **Assessed manuscripts.** V9 is credible main-conference or Findings work. It is theoretically distinctive and empirically careful, but its practical stakes are thin. It is not an outstanding-paper candidate.
- **The proposal.** It is unwritten, and its new counts rest on checkers I could not run. Its ceiling is higher because the ladder gives reviewers a memorable, actionable message.
- **Oral potential.** Plausible if the framing lands.
- **Outstanding paper.** Not supported by existing evidence: no decision changes, a convenience archive, and dependent counts concentrated on two panels.
