# Which Paper 2 should we submit?

1 January 2027 · [Proposed opening and central result](preview.pdf) · [Strongest complete paper, V9](../../../paper/ranking-proof/paper.pdf) · [Author's preserved V6](../../../paper/ranking-submission/paper.pdf) · [Consultation record](provenance.md)

**Both independent comparisons picked V9. I would write a focused successor to V9 with the new pass-count argument at its center.** The two-page preview is a proposed excerpt. It has no review score. The frozen V9 received [4 overall from Codex](../draft-v9/codex.md) and [3.5 from Claude](../draft-v9/claude.md), tied with V6 and V8. In the direct comparison both readers preferred V9 to V8 because it proved the missing implication. A competing winner can actually occur under the short table's constraints.

**Proposed title** · *When Does a Leaderboard Determine the Best-of-K Winner?*

**The discovery in one sentence.** Interpolation recovered every archived winner at 515 omitted sizes, yet the reported numbers established only 251 of them, and a single distribution of pass counts shared across judges established 126 more without a single new judge score.

## The choice among drafts

| Draft | What earns space | What keeps it from being the final paper |
|---|---|---|
| [V6](../../../paper/ranking-submission/paper.pdf) | The memorable contrast between sixteen early and two late columns, the short arithmetic proof and actual five-panel agreement. | Rematching competes with the main question. Its uncertainty comparison is about one accuracy at a time. |
| [V7](../../../paper/ranking-edited/paper.pdf) | Clear exposition, the GPQA setting first and separation of tested scores from possible completions. | One close call cannot replace a decision-level accounting. |
| [V8](../../../paper/ranking-v6-theory/paper.pdf) | The circular-order theorem and direct comparison of reporting with prompt uncertainty. Both readers put it second among recent drafts. | Its count of unresolved choices leaves open whether the separate extreme profiles can coexist. |
| [V9](../../../paper/ranking-proof/paper.pdf) | The common-answer construction answers that objection. The perfect interpolation result and evenly spaced control expose the limits of the evidence. | The abstract and first pages compete for attention across different questions. Neither includes the post-review histogram evidence. |

V2 supplied the broad question about what a report establishes at an omitted budget. Keep it. A, B, C and X study other interventions on opponents or randomness. V3 studies which candidates enter the menu. Their scientific questions deserve separate treatment. The [earlier comparison](../history/README.md) traces those paths.

## What changes the scientific case

Imagine a paper reports a new judge's rounded accuracies on a public answer pool. The reader has the table and the grades, while the judge's individual scores are unavailable. The reader can count how many rows have zero passing answers, one passing answer, and so on. This changes the possibilities for every judge at once. A proof can be checked without inference or an optimizer. Finding one can require optimization.

| Report on the 16 panels | Strict winners established out of 515 | Of 58 measured leads above the band | Minimum lead above the band |
|---|---:|---:|---:|
| Exact pass fraction and rounded powers of two | 251 | 38 | 2 |
| Also the fraction of rows with no passes | ≥297 | ≥53 | ≥7 |
| Also the fractions with 0, 1, 2, 3 passes | ≥324 | 58 | ≥8 |
| Also the full pass-count distribution | **377** | **58** | **15** |

Each augmented report starts from the first row. The middle rows are new retrospective sufficient results. We checked existing certificates under less information. Four exact proportions suffice to establish all 58 signs. We have no proof that four are necessary. The full histogram resolves 126 of 264 ambiguities, or 47.7%, across 12 panels. Of those 126, **106 concern observed leads within the prompt band**.

The 58 measured leads above the archived simultaneous 95% paired prompt bootstrap half-width come from three panels. All 20 that the table left open are adjacent sizes 20–29 on M1 and M7. Only two of those 20 have guaranteed leads above the band even after adding the full histogram. The band is a separate estimate. We do not require alternative panels to reproduce it. The 377 strict guarantees apply at the original row counts. The 138 remaining alternatives and 80 possible losses over one point allow arbitrary replication of the proportions. They give upper bounds at the original row counts.

[Full histogram proof](../practical-v9/note.pdf) · [Four-number calculation with panel counts](partial.md) · [First check](prefix.py) · [Independent arithmetic](check_partial.py)

**Why one theorem suffices.** For any s ranks, a row with M passes contributes at most min(M,s). The largest s entries of the mean profile must satisfy that bound on average. Integral flow realizes any rational profiles satisfying these inequalities on common rows after clearing denominators. If only the mean pass count is known, the two adjacent integers bracketing the mean maximize every bound at once. The same argument works on an unknown tail after revealing the first few bins. This gives a single characterization for all four rows of the table. The advance is the joint application to evaluation reports, with sharp decision consequences. Majorization and flow are established mathematics.

**Which claims remain open?** Reading the missing column on the same prompts whenever the original report lacked a strict certificate made 264 requests and changed zero interpolated choices. The nearest printed size missed only three choices. Seven omissions had disjoint leader sets at the neighboring columns. A policy benefit on fresh prompts is unproved. If the underlying scores can be shared, print the target directly or release the full curve or mean grade by rank for each judge, the tie rule and paired uncertainty. The histogram is useful when such releases are incomplete. We have not tested the stability of the result under rounded pass proportions.

## What I would submit

[Claude](claude.md) favors keeping the circular-order theorem and using successive disclosures to organize the results. [Codex](codex.md) favors moving that theorem to the appendix and devoting the core of the paper to joint feasibility. [Claude's separate follow-up](second/claude.md) also favors the appendix. That resolves the hardest space decision for me. The circular result may be the most original piece of mathematics, but the proof answers a different question. Keep one or two sentences about its consequence for pooled pair totals and explain how a uniform pair differs from a benchmark pair. Put the four-answer illustration and full characterization together in the appendix. Prove joint feasibility in the main text.

The follow-up recommends leading with the perfect interpolation result. I would use that contrast as the first two sentences of the abstract, then start the introduction with GPQA. The full histogram belongs in the central comparison because it answers the strongest objection about what else a reader could know. The first-bin and four-bin results belong in an appendix. They were selected retrospectively and give sufficient counts. Three bins already exhibit 57 of 58 certificates, and only one case separates that result from four bins.

**Where I qualify the advice.** The archived histogram excludes some synthetic alternatives. There is no evidence that such distributions never arise in other pools. The four-bin calculation gives *at least* eight leads above the band. We have no exact total for that threshold. Checking a supplied certificate needs no solver, while finding one can require optimization. V7's IFEval gap of 0.099 pp is measured. Its reported interval crosses zero.

**I would open with the sixteen-versus-two demonstration.** Two hypothetical completions of the GPQA scores match all 208 printed entries through 16 and give opposite winners at 32 by 2.246 pp. Place columns 30 and 31 alongside the figure. The reader can verify the 0.256 pp lower bound on Athene's lead then and there. State the actual outcome and the extreme nature of the completions on the same page. The [preview](preview.pdf) shows the proposed opening, the central theorem and the results table.

| Page | What the reader learns |
|---|---|
| 1 | GPQA puzzle and immediate answer. State the actual leader and scope. |
| 2 | Define the uniform subset task and mean grade by rank. State the limit on what pooled pair wins identify and explain the difference between uniform pairs and the PPE test. |
| 3 | Show how score exchanges preserve the GPQA disclosures. Distinguish fixed answers from a reader who sees a short table. Derive the interval constraints. |
| 4 | Prove joint feasibility with known or partial pass-count information. Give the decision bound, why it is sharp under replication, and a certificate check. |
| 5 | Report all 515 choices in one table. Separate predictive success, what follows logically and what clears the paired prompt uncertainty allowance. |
| 6 | Audit the published rubric example through K = 5 and the two witnesses at K = 3. Contrast the 22/900 sign audit. |
| 7 | Compare like-for-like omitted sizes with evenly spaced columns, the WMT22 failure and evidence limits. Give practical reporting advice. |
| 8 | Position the work, summarize limitations and conclude with what a reader can establish or request. |

Move the circular characterization and proof, per-row subset construction, optimal-grid search and shape sensitivity to appendices. Drop factorial rematching, shared randomness and roster expansion from this argument. The evenly spaced control earns more main-text space than the minimax optimum because it shows where optimizing reconstruction and establishing the sign of a lead diverge.

**Ceiling.** Both first readers see a credible oral presentation in the proposed paper. Neither recommends an award today. The strongest case is a reusable inference result with verifiable consequences for real published comparisons. It remains unproved that readers make consequentially different choices or achieve greater accuracy on future prompts. A more extensive archive search would not settle that question. The [prospective comparison](../practical-v9/README.md#the-one-prospective-comparison-worth-considering) is worth considering only where obtaining fresh evidence really costs something.

## Three distinctions I would enforce in editing

1. **Give the two kinds of proof separate labels.** Pooled totals from every balanced pairing and rounded accuracies at powers of two are different disclosures. Neither generally contains the other. Only the additions of pass-count information to the same short table form a nested comparison. In particular, the GPQA puzzle withholds 32 while the retrospective powers-of-two report prints it.
2. **Keep expected best-of-two separate from pairwise leaderboards.** Best-of-two uses a uniform pair, which can contain two passes or two failures. The PPE pair test and mean within-question AUC use different weights. The circular characterization concerns universal identification of summary functions under strict scores, common nontrivial class counts and at least two rows. It does not say every larger-budget winner is unknowable. The [fixed F2 control](losses.py) misses 53 times on GaoKao and 26 on IFEval, nowhere else. Median losses among those misses are 1.39 and 3.17 percentage points respectively. The average loss over all 515 omissions is 0.27 points. This descriptive control provides no estimate of real pair leaderboard failures.
3. **Label both occurrences of 2 to 15.** Claude flagged a possible transcription error. Adding the histogram on 515 omissions and moving the printed columns on 242 shared omissions both raise the count of guaranteed leads above the band from 2 to 15. The two final sets overlap in just five cases. On a separate comparison of 80 shared omissions, the evenly spaced grid establishes 34 leads above the band against the minimax grid's 15. The latter optimizes worst accuracy reconstruction error. It should receive no general practical endorsement.

## Corrections to carry forward

- The GPQA example keeps the 512 rows and gives two *hypothetical* completions retaining all tested scores. The actual lead is 0.684 pp. The census excludes four rows with scoring errors. Its 508 complete rows and 301 clusters give a lead of 0.886 pp and a half-width of 8.891 pp. The bootstrap band belongs only to this second calculation.
- In the published rubric example the two witnesses at K = 3 are synthetic panels satisfying the published constraints. The additional tie information resolves K = 5. The instruction audit proves 22 of 900 signs. It supplies no reversals for the other 878. These are conditional findings under the stated tolerances.
- Use the shared random tie priority for the 6.91% result if cited. Define the WMT22 pass criterion explicitly as a segment MQM score of zero. Preserve the null selection trial, failed transfer and evenly spaced control where their questions are discussed.
- State when a worst loss is a supremum because of rounding. For a particular report and budget, the rival can depend on the proposed deterministic choice. “Any choice could lose more than one point” is the quantifier behind 183 and 80. A claim that some choice could lose that much would be weaker and would not describe the calculation.

## How much confidence to place in the decision

These are independent editorial comparisons followed by a separate Claude consultation. They saw different amounts of back matter from the four earliest branches. [Requests, receipts and verification instructions](provenance.md) document the differences and the recovery of the completed Codex response from its log. No reviewer rated the proposed successor. All submitted review versions remain unchanged. No experiments or continuing research jobs were started.
