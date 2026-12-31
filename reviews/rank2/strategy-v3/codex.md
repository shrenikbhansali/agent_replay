# Strategic recommendation

**I would redirect the project toward the value of judge selection relative to the value of using a judge at all.** The most consequential finding in the dossier is not the leaderboard instability, the Bhojpuri incident, or even the failure of the primary forecast. It is that a simple alternative to the entire evaluation-and-selection pipeline appears to outperform its retrospective ceiling.

My strongest alternative is a theory-first paper on the statistical complexity of evaluating and selecting judges across search budgets. I would develop these as competing projects, not as sections of one manuscript.

## 1. Candid assessment of the current science

| Contribution | Assessment |
|---|---|
| Exact leaderboard attainability | Exceptional demonstration of possibility; weak evidence of practical consequences. |
| Search-budget identification and reporting | Strong mathematical work; uncertain importance given the ease of publishing full profiles. |
| Prospective ESA comparison | Excellent research discipline, scientifically informative negative result, insufficient alone for a major paper. |
| Bhojpuri mechanism | Outstanding case study; currently inadequate evidence of a general phenomenon. |
| Fixed-system comparison | Most promising empirical discovery, subject to substantial falsification. |
| Label-complexity theory | Potentially excellent independent contribution, conditional on proof quality and separation from precedent. |
| Practical label allocation | Respectable engineering and honest comparisons; no demonstrated methodological breakthrough. |

Overall, I would grade the research program **A− for methodological seriousness, B for established scientific contribution, and not yet oral-caliber as a single paper**. The issue is not insufficient work. It is that the strongest mathematical, empirical and practical results currently answer different questions.

The prospective failure is valuable. Full was forecast to help, did not reliably help, and even the shrinkage forecast lost to predicting zero. Do not rescue the original hypothesis with another exploratory criterion. Investigate why optimizing judge choice appears to be the wrong allocation of effort.

## 2. Primary direction: When is selecting a judge worth doing?

The current ESA results imply this striking hierarchy:

| Deployment policy | Grade |
|---|---:|
| Pair-selected judge | 78.56 |
| Full-selected judge | 77.99 |
| Best reported four-candidate criterion | 78.91 |
| Retrospectively best available judge per panel | 79.64 |
| Prospectively selected fixed translation system | **81.78** |
| Retrospective human oracle | 92.46 |

On these assessment data, perfect selection among the available raw-score judges could improve Pair by only 1.08 points, whereas dispensing with judge-based routing gives 3.22. The fixed system beats the retrospective judge ceiling by 2.14.

That is a much stronger observation than two evaluation metrics disagreeing. **It suggests that conventional judge evaluation may optimize within an inferior action class.**

But the distinction between an observed ceiling and a population ceiling is crucial. And the conclusion applies only to choosing one available raw-score judge per panel, not to learning a better routing policy.

### Establish the mechanism

For judge routing probabilities \(p_s(x)\), system mean human grades \(\mu_s\), marginal selection frequencies \(q_s\), and prospectively chosen fixed system \(b\), decompose:

\[
V(j)-V(b)=
\underbrace{\sum_s \operatorname{Cov}(p_s(X),Y_s(X))}_{\text{within-system routing value}}
-
\underbrace{\left(\mu_b-\sum_s q_s\mu_s\right)}_{\text{system-mix cost}}.
\]

This is elementary, but potentially the paper's most useful analytical instrument. Use the actual evaluation weights.

A judge can exploit substantial segment-specific information while losing overall because it routes too often to inferior systems. Alternatively, it may extract almost no useful segment-specific information. These explanations demand different interventions.

Measure both terms, including uncertainty, and distinguish systematic routing errors from a handful of catastrophic systems. Compare against randomized routing preserving the judge's system frequencies. Examine the relationship with between-system quality dispersion, using independently estimated dispersion rather than assessment-derived subgroup selection.

### Try hard to destroy the result

The fixed-system comparator needs a serious family of alternatives:

- Regularized estimates of system quality, including appropriate cross-panel pooling.
- Strong fixed systems chosen using realistic prior information, not just the same historical labels.
- Judge routing restricted to the best two, four and eight systems identified on selection data.
- System-calibrated judge scores and simple supervised prediction using system identity and judge scores.
- A conservative policy starting from the fixed system and switching only when predicted incremental grade justifies it.
- Identity-only and score-only ablations.

Compare under equal historical human-label budgets, including the cost of identifying the fixed system. Also report the setting where historical grades are already available. These are different decision problems.

The strongest objection is that WMT supplies persistent, identifiable generators of markedly different quality. Exploiting identity is obvious in that setting. The paper becomes interesting if it establishes **how much conventional evaluation misses, why, and under what conditions that conclusion disappears**.

## 3. A decisive prospective test

Treat all existing ESA panels as development evidence for this new hypothesis, notwithstanding the original context control's preregistration.

Seek WMT26, conditional on access, permitted use, sufficiently complete common support, and credible independence from metric development. Freeze the policy family, budget, fitting procedure, exclusions and analysis before accessing assessment grades.

**Primary estimand:** the advantage of the prospectively chosen fixed system over the population-best available raw-score judge chosen separately for each panel.

This is deliberately demanding. A useful inferential approach is to construct a lower confidence bound for the minimum advantage over all panel-wise judge assignments. For each fixed assignment, a valid lower bound exists; the minimum of those bounds is conservative for the minimum population advantage. This is an intersection–union argument, not ordinary post-selection inference on the empirical winner. Develop a computationally tractable implementation accounting for shared components. Avoid naïve bootstrap inference through maxima near ties.

My proposed success criteria:

1. Fixed-system advantage over the empirical judge ceiling of at least one grade point, with the population advantage's one-sided 95% lower bound above zero.
2. The conclusion survives removing the most influential language and is not attributable solely to visibly broken entrant systems.
3. The decomposition replicates a prespecified explanation, with a corresponding intervention or ablation behaving as predicted.

Assess power before committing. If the available archive cannot distinguish such effects, do not present inconclusive replication as validation.

**Abandon the central dominance claim** if it vanishes on fresh data, depends on one panel, or relies on an unrealistic information advantage. If a simple calibrated router consistently beats both fixed selection and conventional judge selection, that is potentially an even better paper—but identify it as a separate, prospectively tested hypothesis.

A particularly judgment-changing finding would be that judges provide positive routing information across many panels, systematically squander it through system-mix errors, and a simple correction recovers a meaningful held-out advantage over the strong fixed baseline.

## 4. Design and independence concerns

Your document-component construction is thoughtful. It does not solve every dependence problem.

- **Selection:** Conditional intervals answer how locked decisions performed, not how reliably the evaluation procedure selects good decisions. Report both conditional and full-procedure uncertainty. The Egyptian Arabic reversal makes this essential.
- **Overlap:** Document overlap, repeated translations, system families, metric development data, reference access and recurring annotators require separate audits. New documents do not establish generalization to new generators.
- **Statistical unit:** Thousands of rows do not constitute thousands of independent deployment environments. Distinguish inference for the fixed roster of panels from generalization across languages, years and generator populations. Report panel effects and influence analyses.
- **Support:** Restriction to rated outputs may define an unusually favorable setting for fixed-system choice. Specify which actions were genuinely available on every evaluated segment.
- **Human outcomes:** Preserve separate rating-stream analyses. Retrospective human maxima include selection on rating noise; do not interpret 92.46 as achievable headroom.

A non-MT replication would materially increase impact. Prefer an independent archive with repeated identifiable generators, multiple frozen judges, and comparable human outcomes. A single-generator reasoning pool is an informative boundary condition, not a direct replication of the identity mechanism.

## 5. The entrant result: valuable, but resist building around it

The Bhojpuri finding is exceptionally persuasive **about that case**. One severe incumbent-Pair failure among 253 highly overlapping additions is not a reliable basis for a general safety intervention. Moreover, prior work already identified anomalous aggregate behavior.

The minimax recommendation's mean-regret loss is substantive adverse evidence. Eight matching its worst regret with much better mean performance further weakens the case.

I would authorize a limited follow-up: use entrant scores to identify high-exposure additions, purchase a small randomized sample of grades concentrated on changed decisions, and compare continued deployment, entrant exclusion, reselection and ridge-based alternatives at identical budgets. Include false alarms, missed improvements and the cost of always excluding entrants.

Proceed toward a paper only if genuinely independent consequential failures recur and the intervention improves a prespecified risk–utility tradeoff. Otherwise retain this as a mechanism illustration, not the contribution.

## 6. Strongest alternative: theory-first evaluation design

The adaptive separation between estimating contrasts and making simultaneous decisions is the most promising theoretical result. The conceptual question is excellent:

**When does learning enough to choose cost fundamentally less than learning enough to publish an accurate leaderboard?**

Make the precedent comparison exact. Identify which rates follow from extending a single-curve argument, which require new lower-bound constructions, and where adaptivity changes the answer. Verify finite-population transitions, parameter regimes and whether the separation survives restrictions resembling actual judge rankings.

The empirical priority is not another PPS variant. It is equal-budget, held-out **decision regret**, comparing adaptive selection, contrast estimation, direct regression, corrected regression and strong simple baselines. Include settings where theory predicts separation and settings where it predicts none.

I would pursue this instead if fresh empirical validation is unavailable and the theoretical separation is genuinely substantial. I would downgrade it if novelty reduces to indexing an existing result by judges, or the adaptive distinction requires scientifically implausible regimes without yielding a deeper decision-theoretic insight.

## 7. What to leave out, and the award question

The old exact ranking result does **not** belong in the primary paper. Changing opponents, changing hidden score arrays, choosing evaluation criteria, and choosing deployment policies are different interventions. Combining them risks implying a practical causal chain your evidence actively undermines. The eleven-column theorem also deserves separate consideration rather than serving as mathematical decoration.

A successful prospective demonstration that an entire familiar judge-selection action class is dominated, accompanied by a replicated explanation and a useful remedy, would put this in **credible oral territory**.

For Outstanding Paper relevance, I would want something more: evidence that changes how researchers evaluate judges beyond this particular MT archive, preferably a transferable diagnostic or decision protocol validated in a second setting with meaningfully different failure modes.

The opportunity is not to prove that leaderboards can be manipulated. It is to establish when improving a leaderboard cannot solve the decision problem researchers thought they were evaluating.
