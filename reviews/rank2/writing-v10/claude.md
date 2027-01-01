# Editorial plan: certifying best-of-K winners from a table

## Organizing decision

The paper's claim should be one sentence: **what a short best-of-K table logically proves, as distinct from what it suggests.** Everything else in the draft is secondary. Interpolation was right 515/515 times. That is the honest hook, and it is also the negative result that must stay visible: no selection gain follows from any of this work.

## Title and first paragraph

**Title:** *When Does a Best-of-K Table Prove the Winner? Certificates from Shared Pass Counts*

**First paragraph:**

> Reward-model papers print best-of-K accuracy at a few budgets, and readers then cite the leader at budgets nobody printed. Across 16 archived panels, interpolating such tables picked the actual winner at all 515 omitted budgets. Yet the rounded numbers, with the exact pass rate, forced only 251 of those winners. At the rest, some panel consistent with every printed digit has a different winner. We show that one disclosure shared by all judges, the fraction of questions with each number of passing answers, closes most of that gap, with certificates a reader can check by hand. None of this improves selection on new prompts. It separates proof from suggestion.

## Abstract

> Best-of-K leaderboards print accuracy at a few budgets. We ask which winners at unprinted budgets follow from the printed numbers alone. Across 515 omitted budgets on 16 archived panels, linear and log-linear interpolation picked every actual winner, but the rounded table and exact pass rate certified only 251. One shared constraint characterizes all feasible judge profiles: any s ranks hold at most the average of min(M, s) passes, where M is a question's pass count. Because judges reorder the same answers, their extremes coexist, so the bounds are sharp and come with solver-free certificates. Disclosing the pass-count distribution raises certified winners to 377, including all 58 whose measured lead exceeds a paired prompt-bootstrap band. Only 15 guaranteed leads exceed that band. On fixed GPQA answers, sixteen early columns leave the winner open while two late columns settle it. Certification changes no interpolated choice.

## The organizing insight: one capacity constraint shared by all judges

Explain the proofs through a single picture:

- Each question is a bin of M passes.
- A judge's rank profile describes how it spreads those passes across ranks.
- Any s ranks can hold at most min(M, s) passes per question.

State honestly that this is the Gale–Ryser/majorization condition in normalized form (you already cite Marshall et al.). The box in the preview currently reads as a new theorem, and a skeptical reader will notice.

The novelty lies in three places:

1. **Common realization.** Every judge orders the same slots, so independent extremes are jointly attainable. This is what makes the pairwise bound sharp.
2. **Partial information is concavity.** min(M, s) is concave in M, so an unknown tail collapses to two adjacent integers. The table-only case, partial bins, and the full histogram become one theorem. The old floor-based "common u" proof is then subsumed.
3. **The dual certificate.** The bound is dF_K ≤ Σ(a_s y_s + e|a_s|) + Σ_m h_m Σ_{i≤m} v↓_i.

Present the two-late-column identity as the smallest certificate: coefficients (2, −1) give a residual bounded by 1/496. This links the two preview pages mathematically rather than only visually.

## Stress test of the preview

- **The certificate inequality is missing from page 2.** It is the object readers actually check. Add it.
- **A caveat was dropped.** The sketch omits that distinguishing the two constructions at three decimals "does not prove identification at higher precision." Restore it.
- **The GPQA example invites "Athene is better."** Add prompt uncertainty using the census's own numbers: on 508 complete rows, the lead is 0.886 pp against an 8.891 pp band. Do not mix these with the 512-row lead of 0.684.
- **Baselines are missing.** Reusing the leader at two misses 79 winners, nearest printed size misses 3, and only 7 omissions have disjoint leader sets. Without these, readers cannot tell how easy these panels were.
- **Concentration is hidden.** All 58 above-band leads come from three panels. The 20 newly certified ones are adjacent sizes on M1 and M7, which share judges. Say this beside the number, not later.
- **Assumptions must appear in the body:**
  - binary grades;
  - exact expectations over uniform subsets drawn without replacement, not replay averages (intervals must otherwise cover sampling error);
  - tie averaging;
  - exact F1 and histogram computed on the same rows;
  - witnesses may need replicated rows, so 138 is an upper bound on ambiguity at the original size.

## Three notions to separate explicitly

Put these in a three-row table in Section 1:

| Question | What it asks | Result |
|---|---|---|
| **Selection** | Did the rule pick the archived winner? | Interpolation 515/515. Requesting the target column whenever certification failed changed 0 choices. |
| **Identification** | Does the report force the winner on these answers? | 251 from the table; 377 with the histogram. |
| **Prompt uncertainty** | Would the winner persist on new prompts from the same distribution? | Measured lead > b: 58 (requires full data). Guaranteed lead > b: 2 from the table, 15 with the histogram (requires an external band). |

Also state what none of these covers: generator or task shift, and simultaneity across panels.

## Concrete use in a published comparison

Keep the Abdaljalil et al. audit in the body, about half a page:

- Strict is certified at every size from 6 to 256. At size 6, Strict is at least 29.8149 and Moderate at most 29.7977.
- The tie-frequency constraint settles size 5.
- At size 3, explicit twin panels leave the winner genuinely open: Strict scores 28.525 or 28.592 against Moderate's 28.578.

Note that the grades there are not binary, so this audit uses the table-only LP, not the histogram theorem.

For binary tables, give readers a recipe:

1. Take the printed columns and the exact pass rate.
2. Add the fraction of questions with no passing answer. Its complement is oracle coverage on the same T-slot pool.
3. Compute L_j and the maximum of U_i at the target K.
4. Cite a winner only if the certificate is positive. Cite persistence on new prompts only if the guaranteed lead exceeds a published paired band.

Retrospectively, the zero-pass bin alone gave 297 certificates and 53 of the 58 above-band cases. Label this as post hoc, as a lower bound, and not as a minimal disclosure. Warn that pass@T estimated from larger samples is a different quantity.

## What a skeptic will still resist

- **Attainability rests on arbitrary replication.** The GPQA completions move scores between extremes, not in ways typical models change.
- **There is no practical decision gain on these archives.** You must argue that certification has value for citation and for auditing. Cite the real losses from uninformative reports:
  - IFEval at size 25: no choice guarantees a loss below 7.13 pp.
  - WMT22 forced choice: 7.79 pp lost.
- **The bin sequence and panel counts are post hoc and dependent across budgets.** The 16 panels are a convenience sample.
- **The band is approximate** and does not come from the table.

## Cuts and placement

- **Circular-order theorem: move to an appendix**, with a one-sentence pointer. It concerns pooled balanced-pair totals, which PPE does not release (its five pairs touch at most 10 of 32 slots), and it feeds no certificate.
- **Minimax design: move Theorems 2–3, Tables 1–2, and Figure 2 to an appendix.** Keep one sentence in the body: on 80 shared omissions, error-optimal grids guaranteed fewer above-band leads than even spacing (15 vs 34), and the prespecified WMT22 replication failed. That negative result must stay in the body.
- **Cut from the body entirely:**
  - Appendix A's (13!)² rematching;
  - opponent randomization (if Appendix D stays, correct the 6.91% description to one common random priority per row);
  - sparse certificates;
  - the call-cap study;
  - the AUC-versus-F2 weighting and Figure 3, which is a separate paper.
- **Keep one sentence each:**
  - monotonicity fails (16 of 120 profiles; 9.25 pp median half-range even when it holds);
  - the 461 count, explicitly labeled an oracle ceiling.

## Suggested page budget (8 pages)

| Pages | Content |
|---|---|
| 1 | Introduction and GPQA figure |
| 0.5 | Setup and the three notions |
| 0.5 | Late columns |
| 1.5 | Capacity theorem and certificate |
| 1.5 | The 515-omission audit, with bins, baselines, and band |
| 1 | Published tables |
| 0.5 | Related work |
| 1 | Limitations and conclusion |
