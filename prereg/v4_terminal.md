# Separating comparisons with and without an unmatched ending

27 December 2026. The [archived training audit](../results/v4/hidden/end_marker.json) found 479 training ties where only one answer retained a terminal token, and a net difference of 59 such markers under the alternative conventions. [Generated outputs](../results/v4/hidden/generation_sensitivity.json) have a length difference opposite to the difference in the training targets. We have no results from either new DPO model. This study asks whether **the subset of pairs with an unmatched ending** accounts for a disproportionate change. It cannot establish that the token itself caused a change.

Reuse the two [natural-rate training banks](v4_hidden_order.md), references, order, seeds and optimizer. Define $E$ on a training tie if exactly one of the two tokenized continuations ends in the tokenizer EOS token. Define $C$ on the remaining training ties. Strict labels are unchanged. The common, fixed record for each reader will report counts, orientation totals, clipping and terminal token ID. Embedded EOS can make this indicator imperfect. Separate opposing signs are assignments to $E,C$ in that order.

| Treatment | $E$ | $C$ |
|---|---|---|
| Released | released | released |
| End positive | released | reversed |
| End negative | reversed | released |
| Reversed | reversed | reversed |

For every endpoint $Y$ compute both simple effects, the two factorial effects, and the interaction. The two averaged main effects sum exactly to the observed Released minus Reversed change.

$$D_E=(Y_{++}+Y_{+-}-Y_{-+}-Y_{--})/2,\qquad D_C=(Y_{++}-Y_{+-}+Y_{-+}-Y_{--})/2.$$

Primary outcome is generated token count before the stop marker, administratively capped at 1,024, on each of the two [new banks](v4_anonymous_generation.md). Other outcomes are cap exhaustion, lexical score on up to 128 tokens (also report the common length across all four answers), strict IFEval pass, and the earlier H4 exposure winner indicator on both external preference panels. For the latter the deployment candidates and exposure ordering are fixed across treatments. Report both absolute levels and paired changes. Use 10,000 joint normalized prompt and fit draws. Correct for four reader × population tests on length with 98.75% intervals on $D_E$. First-fit data are exploratory. If the terminal subset drives the change, expect the same direction as the full effect and a magnitude larger than $D_C$. Do not report a percent explained for a near-zero full change or a cancellation. The number of rows affected is a descriptive comparison, not a linear scaling law.

Only if these results implicate $E$ should a subsequent study isolate the token by preserving every comparison and holding the content part of the loss fixed. Opposite main effects, results confined to clipped test answers and small absolute effects would all weaken a simple stopping account.
