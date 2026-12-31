# Editorial response to the final independent reads

[Manuscript reviewed](../../../paper/ranking-certification-final/paper.pdf) · [Codex](codex.md) · [Claude Opus 5.5 High](claude.md) · [Recommended revision](../../../paper/ranking-submission/paper.pdf) · [Verification archive](../artifacts/submission.zip)

Both reviewers received the same anonymous v5 pages, extracted manuscript and selected supporting files. They could read the supplied code but could not execute it. Scores refer exclusively to that version. The review prompts did not contain previous opinions, target scores or the other review.

| Frozen v5 | Soundness | Excitement | Overall | Reproducibility |
|---|---:|---:|---:|---:|
| Codex | 4 | 4.5 | 4 | 4 |
| Claude | 4 | 2.5 | 3 | 4 |

## What the split means

The two readers agreed about the arithmetic they could check and the importance of the circular characterization. Codex valued the theoretical result independently of observed mistakes. Claude placed more weight on whether changing the table improves a deployed choice. I kept the theorem and made the limits of the practical case explicit. Calling this a method that improves decisions would be hard to defend. A reader can use it to find out whether the published numbers compel a choice.

## Revisions supported by existing records

* **Pages 1–4.** The abstract identifies the alternative scores as hypothetical. The disclosure fixes pooled calibration within each group. It allows per-question changes and does not hide a change from someone who sees every maximum. Both arbitrary-order results precede the stronger sixteen-column disclosure. That disclosure supports two specific winners, with no claim about all orders.
* **Page 4.** Codex suggested using only 30 and 31. I checked the residual identity at all 32 ranks with rational arithmetic and recomputed the centers for all 13 judges. The lead guaranteed by these two columns is 199/775 pp. With 29 as well it is 1797/3100 pp. Neither calculation takes the column at 32 as input. The archive's actual gap is 3.5 rows out of 512. These are guarantees on this finite archive, independent of the global optimal-grid proof.
* **Pages 5–6.** The actual PPE leader wins on all five panels. A one-pass row has 31 mixed pairs and a sixteen-pass row has 256. This illustrates how three pair metrics weight the same rows differently. IFEval's 4.49 and 4.71 point deficits refer to all 512 rows with the original fill and the 510 without missing scores. The added models and winning variant are identified. The call-cap study and interaction details are now in the appendix, including the negative prespecified comparison and the cap-specific bootstrap.
* **Pages 7–8.** At four draws the published rubric table illustrates how sampled and integrated expectations can recommend different rubrics. At three, the constructed panels reverse a small difference. We do not infer actual use of either rubric in deployment. The table caption defines the grids. The comparison on 22 jointly omitted budgets uses only the existing bounds, with 12 versus 20 and 12 versus 21 close decisions certified. The observed winners are stable across these budgets. Changing the reporting grid did not beat interpolation. The same caution applies to the failed WMT22 comparison.
* **Scope and assumptions.** The design optimum assumes unrestricted mixtures, a free exact pass fraction, a fixed set of observations and the stipulated decimal precision. No monotonicity constraint enters the main auditor. Four MBPP+ profiles violate feasibility of the optional monotone exercise. Prompt bands concern individual judge accuracies. We have not established whether they dominate missing-table uncertainty on the paired gaps deciding a winner. The main text now says so explicitly.

## What was checked separately

The extracted v5 archive passed its file hashes, 27 tests, four source-level GPQA verifiers against the pinned public files, all five exact design certificates, the four-row example, the rotation bound, two aggregate edit examples, 94 masked audits, the 15 translation reports and both published comparisons. Separate execution of the rubric witnesses reconstructed Moderate 28.577938 versus Strict 28.525263 or 28.591557 at three. These are author-side checks. Neither blind reviewer had execution access.

The final archive contains identical copies of the 394 supporting files outside the manuscript, README and hash list. Its revised manuscript audit additionally checks the two-column proof, common omitted counts, persistent leaders, extra IFEval field, grid definitions, transcribed publication numbers and shape exclusions. Both rendered PDFs were inspected and both main arguments end on page eight. The verifier uses aggregate records for empirical panels, with source reconstruction limited to the documented checks. Arithmetic certificates for grid optima rely on the analytic ordering lemma.

## Remaining judgment

I would lead a talk with Figure 1 and let the audience compute the two-column answer. The exact identification theorem explains why the original comparison summaries could not decide it. The existing evidence supports that focused oral pitch. It leaves the case for a better deployment decision on future prompts unresolved. Neither the ratings nor the present evidence justify predicting an award.
