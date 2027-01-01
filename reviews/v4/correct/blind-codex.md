# What Do Models Learn When Every Demonstration Is Correct?

The paper claims that verified demonstrations can teach systematic mistakes through the association between context and target, even when the marginal distribution of correct answers is unchanged.

## Summary

The paper investigates two ways that supervised adaptation on verified outputs can induce reliance on misleading cues. First, it constructs training histories that give two passing programs identical marginal credit but associate them differently with interchangeable response headings. On held-out problems with one passing and one failing proposal, the resulting writers exhibit opposing position preferences. Further experiments manipulate supervision at the first token where programs diverge and exchange generated tokens during inference.

Second, the paper shows how filtering a teacher's choices for correctness can make an initially randomized suggestion informative. Students trained with the original suggestions differ substantially from students trained on the same verified calculations with newly randomized suggestions. The resulting accuracy differences are large and opposite under helpful and misleading advice, nearly cancelling under an even mixture.

I find this a strong empirical paper. Its best contribution is not the observation that models exploit shortcuts, but the unusually precise control over what changes in the supervision, together with evidence about which resulting mistakes transfer.

## Strongest contributions

**1. The matched-history construction is compelling.** Figure 1 and Appendix A.1 establish a considerably stronger control than equal frequencies of correct answers. At a fixed display, both histories give each program four units of credit, and both give the headings five and three units. Reversing the display also matches complete-reply frequencies across orders. Nevertheless, conditional on `Answer`, the preferred program has odds of 4:1, with its position reversed between histories. The distinction between sampling a complete reply and greedy decoding is important and correctly drawn.

The transfer to conflicts is not guaranteed by this construction. Table 7 provides convincing empirical evidence for it, including absolute accuracies and copy rates. Moreover, the training sets contain single-success examples that supply corrective supervision; this is not simply training exclusively on ambiguous cases.

**2. The token interventions separate several commonly conflated explanations.** Equation 2 is a correct regrouping of weighted teacher-forced cross-entropy, and the prefix-tree bound is valid for terminated sequences. I particularly appreciate lines 173–180: unchanged conditional targets do not imply unchanged gradient contributions.

Table 3 is striking. On APPS, reweighting about 0.31% of supervised positions produces contrasts of 74.5 and 64.9 pp, whereas reweighting the continuation produces 0.3 and 4.9 pp. The unaided-success control is also informative: Table 11 gives 1,034 joint errors among 2,630 opportunities under First versus two among 2,829 under Next. Appendix B appropriately reports that the stronger claim about superiority at matched effective update magnitude was not established.

**3. The selection experiment has an unusually good counterfactual.** Equation 5 follows directly from randomized advice and conditioning on success. For example, Table 4 gives \(97.70/(97.70+41.74)=70.07\%\) for OLMo on GSM8K. The opposite association for Mistral is scientifically interesting, especially given the unrestricted-token and wording checks in Appendix D.

Keeping the accepted questions, displays and numerical targets fixed while rerandomizing advice is the right way to isolate the training-policy contrast of interest. The full-trace endpoints in Table 24 strengthen the evidence beyond generic accuracy degradation. The paired analysis in Appendix E is also valuable: the cross-minus-within disagreement identity is correct, and the authors recognize that the ordered seed pairs are dependent.

**Novelty.** The closest precedent I know is Wei et al. (2023), who demonstrated that synthetic data with correct targets can reduce sycophancy. This paper adds the selection-induced association, a controlled comparison on identical accepted traces, and the cost of suppressing helpful advice. The program experiments also go beyond ordinary demonstrations of position bias or underspecification. I am less certain about priority relative to the very recent branching-prefix and selection papers cited in §7; my novelty assessment does not depend on claiming that these are the first token-level interventions.

## Priority-ordered weaknesses

### 1. The conditional-odds account is less discriminating than it appears — moderate

The moving-boundary experiment successfully rules out an invariant preference for the favored tag's program and a fixed threshold on \(\rho\). It does not distinguish learning the conditional odds from a particularly simple additive shortcut.

Specifically, the sign predicted by Equation 3 is exactly the sign of

\[
q\rho-(1-q)(1-\rho)=q+\rho-1.
\]

After the other tag, the corresponding difference is \(q-\rho\). Thus a model combining an overall slot preference \(2q-1\) with a generic tag-matching preference \(2\rho-1\), adding or subtracting the latter depending on the tag, predicts **all the same directional boundaries** without representing normalized conditional odds.

This does not invalidate the mathematical prediction or the observed reversals. It limits what the reversals establish about the learned rule. The matched-odds failures in Table 9 make the distinction consequential: eleven of its twelve reported changes are positive, consistent in direction with the increase in the unnormalized favored-tag weight difference at the new settings.

I would like a comparison of the actual token logit differences at the disputed prefix against conditional log-odds and raw weight differences, separately on training ties and evaluation conflicts. Otherwise, the paper should explicitly present these as observationally indistinguishable directional accounts.

### 2. The decoding intervention understates the influence of the next token — moderate

**My most decisive additional check from the manuscript** is to combine Table 12 with the swap counts in lines 283–285.

Weighting its six rows by the numbers of order pairs (2,760 per BIRD writer, 1,830 per Spider writer and 1,152 per APPS writer), the pooled free contrast is approximately 59.3 pp. After exchange at \(j+1\), it is approximately 14.0 pp. Yet the 357 complete grade swaps at that position can account for at most

\[
100(2\times357)/11{,}484=6.22\text{ pp}
\]

of this 45.3-point decrease. Since the underlying grades are binary, at least approximately **39% of all order pairs must change exactly one grade**, moving into or out of an equal-grade pair.

The reported 98.6% versus 5.1% comparison is valid for *bidirectional grade exchange*. It should not be read as evidence that the later intervention has little behavioral influence. A plausible explanation is that exchanging the later token frequently disrupts a copy without successfully redirecting it. Report the transition counts between the four possible grade pairs, together with malformed outputs and exact-copy changes. This would make the distinction between successful redirection and disruption substantially clearer.

### 3. Selection-induced learning versus suppression of existing reliance — moderate, limited scope

The Keep–Redraw comparison establishes a causal effect of the two training policies on the selected population. It does not establish that Keep creates susceptibility relative to otherwise comparable training without endorsements. Indeed, Qwen's \(S\) is 22.54 under Remove, 19.23 under Keep and 5.97 under Redraw (Table 5). The paper acknowledges this at lines 444–449; the distinction deserves greater prominence.

An informative additional control would independently regenerate suggestions with the same approximately 70% correctness rate as Keep, rather than 50%, on the retained examples. This would distinguish transmission through aggregate cue reliability from additional question-specific associations induced by teacher selection.

The operand-edit experiment also needs clearer positioning. Appendix F, lines 1284–1311, establishes that this used an earlier **position-based intervention without endorsements**, not the Keep–Redraw students. The result supports the plausibility of executing a selected calculation, but does not directly validate that interpretation for the central advice experiment. Applying the same edit to those students would be particularly informative.

### 4. A factual discrepancy in the headline event breakdown — minor but necessary to correct

Table 1 sums to

- SQL: \(408+680+373+537=1,998\);
- APPS: \(77+31=108\).

These correctly total 2,106. Lines 138–140 instead report 1,764 and 90, summing to 1,854, apparently the subsequent all-twelve-exact-copies subset. Please verify and distinguish the two breakdowns explicitly. The headline total itself is supported by the table.

## Questions for the authors

1. Do the first-disagreement logits distinguish the conditional-odds explanation from the additive slot-plus-matching explanation above?
2. How often does the \(j+1\) exchange turn one successful and one unsuccessful generation into two failures, versus two successes?
3. Does the operand-edit event remain more frequent under Keep than Redraw on the same eligible problems?
4. Can the authors provide the proposal inventories, conflict identifiers and exact intervention masks needed to reconstruct the reported comparisons?

## Limitations and ethical considerations

The limitations are unusually candid. The results establish an existence phenomenon under controlled enrichment of ties and conflicts, not its prevalence in deployed systems. Appendix C's selected longer-list pilot and Appendix F's unsuccessful whole-workload criterion further constrain practical generalization. The stronger-proposer baselines in Tables 16 and 26 also prevent interpreting these interventions as established improvements in overall solution quality.

The uncertainty analysis respects repeated views and paired seeds, including database clustering for SQL. Nevertheless, three or five observed seeds provide limited information about extreme bootstrap quantiles. The reused development banks and separate adjustment families warrant interpreting the intervals as conditional evidence rather than comprehensive confirmation of the research program.

I see no substantial ethical objection. Reporting both the benefits and costs of reduced advice reliance is important. The logging recommendation in §8 should additionally mention privacy and retention constraints for unsuccessful proposals and user context.

## Reproducibility

Appendices A–F provide substantial implementation detail, including optimizer settings, seeds, training exposures, execution rules and grading conventions. However, no code or proposal bank was supplied. Exact proposer prompts, generation configurations, extraction implementations and several hash-based selection details are insufficiently specified for faithful reconstruction of these highly selected cohorts. I could verify the central algebra and reported aggregate arithmetic, but not the generated programs, individual event classifications, gradient measurements or bootstrap intervals.

## Scores and recommendation

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strong controlled evidence; some mechanistic interpretations remain underdetermined. |
| Excitement | **4/5** | Memorable construction, substantial empirical effects and useful implications for verified-data collection. |
| Overall | **4/5** | Conference-level contribution despite correctable reporting and interpretation issues. |
| Confidence | **4/5** | High confidence in the central assessment; less certainty about recent precedent and uninspected artifacts. |
| Reproducibility | **3/5** | Conceptual replication is feasible, but exact reconstruction would be difficult without the generated data and implementation. |

**Current recommendation: Accept at conference level.** The central contribution survives the alternative explanations above because the controlled behavioral effects are valuable independently of a unique account of their mechanism.

**Potential after revision:** Resolving the event discrepancy, decomposing the decoding effects and directly testing competing explanations would materially strengthen the paper. It has high oral-presentation potential: Figure 1 supplies an accessible puzzle, and the reversal of the apparent benefit of rerandomization under helpful versus harmful advice supplies a consequential conclusion.
