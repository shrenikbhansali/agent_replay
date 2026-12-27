# A hidden selection rule under the actual preference objective

27 December 2026. Retrospective mechanism check on [E1.5](e15_zephyr_h4_dpo.yaml). Its [recorded results](../results/oral/e15_zephyr_h4_dpo/summary.json) are already known. The 270-pair sequence margin shifts by 5.35 nats. Per-token and binary conclusions do not pass the joint success rule. Keep that failure. This follow-up asks a different question before computing the following contrasts. It has no new independent test set.

## Prediction and scale

The H4 collector associates original generation order with which answer gets preferred on equal scores. The DPO model sees one prompt and continuation at a time. It cannot read the original list index. A held-out effect requires the convention to travel through a correlate in the retained data, a dependency across splits or chance variation. Candidate quality may also vary with order. E1.5 changes the orientation of actual training pairs, with the same strict comparisons. It does not hold individual preferred-answer frequencies fixed as our paired display experiment does.

For each response measure the log probability under the fitted model minus that of the frozen SFT model, using the stored sum over scored tokens. Subtract the rejected answer's value from the chosen answer's value and multiply by the original DPO coefficient 0.05. This gives a pairwise logit. Compare Released and Reversed on the fraction of these logits above zero, assigning half weight to equality. Also show mean sigmoid, loss with the released orientation, difference from the unadjusted win-rate contrast, and the same contrast when each answer's log ratio is divided by its own response length. These are reward comparisons for prespecified pairs. Do not describe them as generation accuracy.

The exploratory prediction is a larger positive difference in reference-relative wins than in raw sequence wins. For this to be an interesting transfer signal require a contrast of at least five percentage points and a positive paired 95% lower endpoint on the 270 actual H4 test ties. Also check that reference-relative wins on the 1,728 strict pairs remain equivalent within two points by the 90% interval. Show all four treatments, including random and soft-tie credit. Show the 562 reconstructed pairs separately after measuring overlap by normalized prompt and unordered answer pair. They are from the same underlying data. Exclude no cases in the main analysis. Compare on prompt-disjoint reconstructed examples if any exist.

## Length diagnostic

Let $s_c$ and $s_r$ be the changes in *mean* token log probability between the Released and Reversed models for the earlier and later response. Write $l_c,l_r$ for the counts of scored response tokens. Decompose the sum contrast exactly into

$$
\frac{l_c+l_r}{2}(s_c-s_r) + (l_c-l_r)\frac{s_c+s_r}{2}.
$$

The first term weights the normalized contrast by average response length. The second measures how a common change combines with unequal lengths. This identity does not remove style, source or quality confounds. Recover token counts from sum and mean only if identified within rounding, cross-check across fits and confirm by tokenization where possible. Do not use character length for this identity. Report the subset with no clipping separately. Give all paired seeds, leave-one-seed ranges, mean and paired prompt-cluster and seed bootstrap (10,000 draws) across all primary panels. Preserve the native E1.5 checks, report all deviations and keep any follow-up claim explicitly exploratory.

## Comparators

The [DPO paper](https://arxiv.org/abs/2305.18290) motivates the reference ratio. [Tie-aware DPO](https://arxiv.org/abs/2409.17431) and [work on length](https://arxiv.org/abs/2403.19159) address distinct problems with the usual binary loss. We claim no novelty for these techniques. The question here is whether *changing the resolution of actual equal-score comparisons* alters a held-out preference in a way that survives how the loss itself scores examples.
