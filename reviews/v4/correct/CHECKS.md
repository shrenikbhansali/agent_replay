# Checks prompted by the reviews

These are author checks after the blind round. Neither reviewer received them. The [frozen manuscript](anonymous.pdf) remains unchanged.

## What happened when the next token was exchanged?

Codex inferred from Table 12 that many later exchanges must have changed one grade even when they did not swap both grades. We checked the original grades behind the inference experiment. The consequence is more specific than the reported swap rates.

On each problem the same writer sees both display orders. Call a grade pair unequal when one order passes and the other fails. Exchange the tokens produced by the two runs at the first difference between the proposals, denoted by *j*, or one step later. Continue decoding both in their original contexts. As in the paper, pairs where an exchange cannot change a token remain in the denominator.

| Outcome among the 7,002 originally unequal pairs | At *j* | At *j* + 1 |
|---|---:|---:|
| The other order now passes and the original success fails | 6,905 (98.6%) | 357 (5.1%) |
| Both orders fail | 47 (0.7%) | 4,524 (64.6%) |
| Both orders pass | 36 (0.5%) | 77 (1.1%) |
| Same order still passes alone | 14 (0.2%) | 2,044 (29.2%) |
| Total | 7,002 | 7,002 |

**The first exchange usually redirects generation to the other program. A later exchange often destroys the sole successful answer.** The exact output sequences also trade places in 6,584 of the original 7,002 unequal pairs at *j*, and in just one pair at *j* + 1. The later intervention can have a large effect even though few pairs fully reverse. This concerns inference. It does not identify how much a supervised update at either position influences learning.

Including the originally equal pairs, exactly one grade changed in **4,606 of 11,484** pairs (40.1%) one step later, compared with 120 at *j*. Of 18,360 SQL responses per condition, the grader marked 3,171 invalid in free generation, 3,164 at *j* and 8,246 one step later. Those are response counts, distinct from the pair counts above. We did not classify every failure as a syntax error. APPS uses a separate execution grader.

These are retrospective descriptive counts from six panels, two writers per panel and three seeds. They reuse 957 problems. Conditioning on initially unequal grades selects for order dependence. No newly trained model, untouched test or independent replication is implied.

[Aggregate transitions and status counts](transitions.json) · [Reconstruction from 24 private grade files with digest checks](transitions.py) · [Existing public aggregate reports](../../../results/v4/decode_exchange/quality/) · [Grade definitions](../../../src/v4/exchange_quality.py). The offline [check](check.py) compares the transitions with previously released panel totals and reversal, gain, loss and change counts. Only the full reconstruction requires local grade records. No prompts or generated programs are included.

## Corrections and distinctions

* **Section 2 counts.** Both readers found the same error in the prose. The four-flip event occurred in 1,998 of 4,590 SQL comparisons and 108 of 1,152 APPS comparisons. The stricter event in which all twelve outputs also exactly copied proposals occurred in 1,764 SQL and 90 APPS comparisons. We checked both against [the six source rows](../../../paper/branch/tables/hd_switch.tex), corrected the [working text](../../../paper/correct/opening.tex) and added a [build check](../../../paper/correct/verify.py). Both totals, 2,106 and 1,854, were correct in the reviewed PDF. The inference study above is a different experiment.
* **Advice.** Keep minus Remove points in opposite directions by family. Sensitivity is 19.23 versus 22.54 for Qwen and 18.25 versus 14.96 for OLMo. Both intervals for the difference include zero. Claude's shorthand “Remove ≥ Keep” applies to Qwen only. There is no equivalence test establishing equality. Keep minus Redraw is a separate, well supported contrast. The 236-question operand edit used earlier position-trained writers, as Appendix F states. It cannot serve as a direct test of Keep and Redraw.
* **Greedy decoding.** Table 8's Mix is the 5/8 and 3/8 weighted average of two forced-heading greedy contrasts. It does not measure end-to-end sampling from the fitted model. Neither a null effect under sampling nor persistence across decoders follows from this comparison.
* **Gradient and swap labels.** The [gradient table](../../../paper/correct/tables/gradients.tex) separates a single next token from the aggregate continuation. On Python with Qwen, coherence is 0.492 at *j*, 0.532 at the next token and 0.378 for the continuation. The two comparisons can coexist. The symmetric-writer comparison lists the symmetric count first (2,202) and the opposed count second (2,196). Label both explicitly in a revision.
* **What the moving boundary identifies.** In Eq. 3 the difference between the two competing weights simplifies to qρ − (1−q)(1−ρ) = q + ρ − 1. This has the same sign as the log odds for positive weights. The directional prediction alone cannot distinguish a model that adds cue strengths from one that represents normalized odds. Table 9 already cautions against treating matched odds as matched behavioral magnitudes.
