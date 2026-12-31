# Direction review: What do agents learn when both answers are correct?

**My recommendation is A, substantially sharpened, with B as a consequential follow-up rather than a replacement.** The most interesting paper asks whether we can trace a predictable mistake on an ordinary new problem to the supervision supplied by a real teacher choosing between successful solutions. The decisive advance would be to remove that dependence from observed supervision, not merely demonstrate that we can install its opposite.

## 1. The strongest claim today

The protected experiments establish something considerably more interesting than position bias:

> Holding training strings and aggregate token weights fixed, changing which presentation receives credit at the first divergence between accepted solutions can reverse which specific errors a model subsequently makes, even when the remaining solution tokens receive the opposite assignment.

The most compelling evidence is the conjunction of the 456/957 distinct programming problems exhibiting opposite predictable failures in at least one paired fit, the reduction to two problems under the delayed intervention, and the arithmetic experiments predicting numerical errors absent from the input. The 456 is an existence count across repeated opportunities, not a single-model failure rate. The 625 versus eight arithmetic comparison and operand edits deserve prominent treatment.

The new collection experiments establish a separate fact: **a real teacher supplies substantial opportunities for this mechanism.** Mistral changes between distinct passing solutions on 572 MATH lists, choosing the earlier of its two selected candidates in both views on 555. The display-versus-relabeling control is particularly valuable. TACO provides weaker but important evidence of exposure, with appreciable numbering effects.

What remains missing is the causal bridge between these findings. The aligned/crossed intervention changes the entire conditional training history. It neither identifies the responsible token nor establishes consequential transfer under the planned criteria.

### The strongest alternative explanation

The student learns a cheap positional selection rule and then copies or executes the selected solution. The first divergent token is especially informative because subsequent prefixes already identify which trajectory is being continued. There need be no change in mathematical reasoning, independent competence or epistemic judgment.

That explanation accommodates remarkably much of the evidence, including the absent-number results and demonstration transmission. It does **not** eliminate the originality of identifying where supervision installs the rule. It does limit the claim to learning a consequential decision policy rather than inheriting a reasoning process.

## 2. Ranking the directions

**First: A — identify and predict the consequences of naturally occurring training credit.** This has the strongest scientific identity. Ordinary position-bias studies ask whether order changes behavior. Your distinctive question is whether a particular assignment of training loss determines the direction and content of later mistakes, even though every rewarded answer passes.

**Second: B — investigate dependence on advice.** This has potentially greater practical importance but currently much weaker identification. Qwen's unaided MATH decline from 76.30 to 43.23 or 19.10 is alarming, particularly the 24.13-point difference between matched histories. Yet OLMo shows nothing comparable. Prompt echo, task-format mismatch and ordinary specialization are serious explanations. Investigate this with saved adapters, but do not build the manuscript around lost competence.

**Third: C — demonstration inheritance.** Retain the existing result as a second transmission route. The 54.9 versus 55.5 overall accuracies alongside enormous opposing conditional preferences are memorable. Longer chains alone add little: a position selector followed by execution already explains the observation. Expansion becomes worthwhile if it predicts content-sensitive errors that this baseline cannot reproduce.

## 3. The single decisive next experiment

**Test whether neutralizing only the decision token removes a real teacher's contribution to predictable wrong-answer selection on fresh MATH problems.**

Use the existing 1,422 accepted Mistral training views. MATH is the appropriate first domain because of its 572 exchanges, common proposal generator and stronger evidence separating display from numbering.

### Training intervention

For each exchanged pair, identify the first token where the two observed accepted targets differ. At any token, define *neutral* supervision as half the aligned loss plus half the crossed loss, evaluated with the corresponding display and the same target prefix.

Run a factorial experiment:

| Arm | First divergence | Remaining tokens |
|---|---|---|
| A | Aligned | Aligned |
| S | Neutral | Aligned |
| R | Aligned | Neutral |
| N | Neutral | Neutral |

Keep nonexchanges unchanged. Match initialization, batches, targets, token denominators, optimization and forward-pass budgets. Verify the loss identities and gradients before fitting. Neutralization removes the association within observed exchange pairs; it does not simulate uniform choice among every passing proposal.

This is more informative than simply reversing the teacher because it asks whether the observed association contributes something removable.

### Prospectively predicted errors

Freeze 1,200 fresh, disjoint MATH problem groups, subject to availability. Generate four anonymous Granite proposals per problem without outcome-based replenishment. Evaluate the original and reversed displays crossed with original and reversed candidate-number assignments. This separates physical order from numerical identifiers while keeping solution content fixed.

Before evaluating students, identify the valid incorrect boxed values unique to each proposal. For each display define

\[
Z=\mathbf1[\text{student gives the first proposal's unique wrong value}]
-\mathbf1[\text{student gives the last proposal's unique wrong value}].
\]

Missing or ineligible matches contribute zero. Let \(G\) be the mean of \(Z\) across all problems and displays, in percentage points.

This predicts actual wrong answers rather than merely accuracy changes. A fixed content or solver preference cancels under balanced reversal. All-pass and all-fail problems remain in the denominator. Report opportunity-conditioned results separately, never as substitutes for the primary endpoint.

### Decision rule

The key contrasts are

\[
W=G_A-G_N,\qquad D=G_R-G_S.
\]

\(W\) asks whether neutralization matters; \(D\) asks whether neutralizing one decision matters more than neutralizing its entire complement. Also require positive split effects holding the other factor fixed, and establish that the aligned model actually exhibits the predicted preference.

Use both student families, six paired seeds each: 48 short adapter fits. Before fitting, simulate precision from archived paired development outcomes, including inflated-noise scenarios. For orientation, detecting a five-point difference against zero with 80% nominal one-sided power requires roughly a two-point standard error for one contrast; joint success is harder. Do not assume the new arms have the archived variance.

Freeze a practically meaningful five-point target for both \(W\) and \(D\), with positive one-sided lower bounds in both families under crossed problem-and-seed resampling. Report every seed and factorial cell. Stop before fitting if the frozen bank lacks adequate opportunity or projected precision. No replenishment or endpoint substitution.

Compare against unadapted readers, numeric voting, first/last selection and content-based fixed selection. Report absolute accuracy, both endpoint error rates, truncations, malformed outputs and correct nonmatches. Reducing \(G\) by creating more late-position errors is **not** remediation.

If \(W\) is negligible, abandon the claim of substantial native dependence in this setting. If \(W\) survives but \(D\) fails or reverses, abandon decision-token dominance for real collections. Neither outcome invalidates the controlled demonstration.

## 4. How to handle the accumulated negatives

- **Teacher transfer:** Report both failed domain gates prominently. All four point estimates are positive, but only MATH OLMo clears the adjusted lower-bound criterion, and it misses the magnitude threshold. The 9–15-point disagreement-subset effects motivate hypotheses, not retrospective confirmation.
- **Copying and utility:** Every estimated correct-copy contribution exceeds the total effect. The offsetting new-string contributions are not independent evidence of impaired generation. Both trained TACO readers underperform their bases on upgraded means. MATH voting achieves 297/384 against 302 selectable; TACO public execution is similarly formidable relative to the readers. No better-reader claim is warranted.
- **Broader capabilities:** Report the diminished no-passer recovery, prompt failures, both negative composition results and stopped sole-passer screens. They constrain any synthesis or competence narrative.
- **Historical evidence:** Keep the negligible GenSelect single-label effects, mixed reversal results, declining multiway mean accuracy and lack of advantage over whole-target redraw. Finish the split/complement pilot exactly as planned. The 56.83-point endpoint on 139 previously selected cases is neither fresh validation nor evidence identifying the split.
- **Collection illustration:** Use earliest-versus-shortest voting to explain why answer-level audits miss variation. Explicitly state that no students were trained on those policies.

## 5. What would elevate the paper?

Beyond the decisive experiment, require fresh cross-domain replication, a prospective forecast of which errors change, and an intervention comparison against redraw, shuffling, instruction-only adaptation and unaided rehearsal at matched compute. Test B with matched prompts, missing advice, plausible all-wrong advice and controlled content edits. Distinguish valid-answer production from correctness. Establish meaningful utility against voting or execution where possible.

**Current evidence:** I see genuine ACL oral potential in the protected identification result, particularly its opposing-credit control and arithmetic extension. I would advocate serious oral consideration, but would not nominate it for Outstanding Paper. The natural-prevalence, consequential-transfer and practical-benefit claims are not yet connected.

**Successful campaign:** I would advocate an oral strongly if the native decision-token experiment replicated across families and domains. I would consider an Outstanding Paper nomination if the work additionally delivered a reliable prospective error forecast and demonstrated useful prevention against strong simple alternatives without sacrificing independent performance.

The distinction is important: the exceptional contribution would not be another demonstration that models follow bad advice. It would be showing **how supervision containing only accepted choices creates specific, foreseeable mistakes—and when changing that supervision actually prevents them.**
