# Should a Judge See More Answers? Evaluating Selection When the Candidates Change

The paper claims that the value of expanding a candidate pool depends substantially on its initial composition and the information available to the judge, while the additional value of knowing the precise grouping of equally exposed candidates can be theoretically large but empirically difficult to realize.

## Summary

The submission studies selection from fixed banks of generated answers using pointwise judges. It distinguishes uniformly sampled candidate sets from sets containing historically strong generators and evaluates the consequences of admitting additional systems. Across five LLMRouterBench tasks, expanding four uniformly sampled systems to twenty improves recorded acceptance by 6.37 percentage points, whereas expanding the historical top four reduces it by 8.98 points.

The paper then establishes a sharp minimax regret bound for choosing among judges when the distribution of four-way competitions is unknown but pairwise exposure probabilities are fixed. Exploratory experiments investigate whether historically learned schedule-specific judge choices transfer to held-out questions.

Finally, experiments on Natural Questions and RAGTruth show that supplying relevant passages substantially mitigates the deterioration associated with expanding the candidate pool. The authors appropriately distinguish this interaction from demonstrating that expansion itself is beneficial.

## Strongest contributions

**1. The controlled reversal is practically informative.** Holding the answers, scores, selection procedure and final pool fixed makes the comparison considerably cleaner than experiments in which adding candidates also changes the judge's context or the generation process. The distinction between expanding a representative sample and expanding an incumbent ensemble is important for interpreting evaluations of multi-model systems.

**2. Theorem 1 is a genuinely interesting result.** The construction demonstrates that even complete agreement in utility under uniform sampling at every width, supplemented by identical named-pair decision histograms, can leave substantial uncertainty about which judge to deploy. The missing information is the distribution of simultaneous competitors, not merely another deficiency in a ranking metric. The sharpness construction is considerably more interesting than the upper bound alone.

**3. The experimental reporting is unusually candid.** The authors disclose the failure of their primary prediction in §3, the failure to establish positive expansion utility with evidence in §5, and the competitiveness of inexpensive alternatives. The historical leader, lexical matching, swapped passages, generator adjustments, alternative grades and historical refits are valuable controls. Appendix D.1 also provides a useful negative result on actual translation displays.

**4. The contribution is reasonably positioned.** Reward overoptimization, as studied by Gao et al. (2023), already makes declining selected quality with increasing search unsurprising. Similarly, Deutsch et al. (2023) and Perrella et al. (2024) motivate distinctions between evaluator agreement and downstream selection quality. The manuscript acknowledges still closer precedents involving accuracy-ordered pools and tournament selection (§6). I regard the controlled comparison of starting rosters, the evidence interaction and the sharp information bound as the substantive advances, rather than the observation that more candidates can hurt. I cannot independently establish priority relative to all the recent references.

## Technical assessment and decisive checks

The most decisive empirical check available from the manuscript is to reconstruct the reversal **task by task**, combining Tables 1 and 2:

| Task | Random four → twenty | Historical four → twenty |
|---|---:|---:|
| BBH | +7.97 | −8.91 |
| KOR-Bench | −0.46 | −23.35 |
| FinQA | +0.72 | −5.27 |
| MedQA | +2.54 | −1.27 |
| Knights & Knaves | +21.19 | −6.08 |

The first column is approximate because Table 2 rounds to one decimal place. Four of five tasks exhibit the reversal individually. Removing Knights & Knaves, which contributes heavily to the random-expansion gain, still gives approximately +2.69 versus −9.70 points. Thus the headline result is not solely an artifact of averaging incompatible task effects. The displacement accounting also checks: \(1.00+3.40-13.38=-8.98\).

The central mathematical argument appears sound. Pair balance implies marginal inclusion \(5/20\). A union bound on higher-ranked competitors guarantees respective selection masses \(5,4,3,2,1\) divided by 20, leaving only \(1/4\) unconstrained. Since grades lie in \([0,1]\), this bounds each judge's utility diameter. The minimax argument then bounds regret by
\[
\frac14\left(1-\sum_jp_j^2\right)
\leq \frac14(1-1/J).
\]
The diagonal/off-diagonal payoff gap in Figure 2 is \(5/20\), so choosing the least probable judge's favorable layout establishes the matching lower bound.

The affine-plane construction and the rotation/reversal argument in Appendix B are convincing. I inspected both supplied verifiers as text. The first checks the relevant intersections, realized utilities and histograms; the second uses factorial moments to verify named-pair exposure under within-class sampling. The generalized diameter formula also gives the stated \(15/76\) and \(27/124\) four-judge bounds. I did not execute the verifiers or independently enumerate all layouts and fractional count tables.

## Priority-ordered weaknesses

### 1. Moderate: The empirical schedule experiment does not measure the theoretical quantity

The distinction between Equation 5 and the matching-versus-swapping experiment deserves considerably more emphasis.

The theorem concerns the optimal robust mixture against all admissible distributions, with population utilities known. The experiment searches a restricted family of schedules using noisy historical utilities and then transfers two fitted recommendations. A near-zero held-out contrast could arise from negligible intrinsic schedule dependence, poor estimation of substantial dependence, or cancellation across panels.

The manuscript correctly recognizes much of this problem (lines 357–364 and Appendix C). In particular, the midpoint argument is valid, and the authors explicitly acknowledge that a negative transferred advantage supplies no upper bound on population regret. Nevertheless, the concluding comparison at lines 561–564 risks suggesting that the practical importance of higher-order grouping has been established to be small.

The historical Natural Questions zero-regret certificate in Appendix D is particularly useful precisely because it addresses the actual game, albeit on one fitted population. I would find the empirical-theoretical connection substantially stronger with corresponding finite-sample game bounds for the development panels, reported separately from historical-to-assessment transfer. Even bounds sufficiently tight to distinguish negligible empirical regret from several percentage points would be informative.

### 2. Moderate: The role of question-specific discrimination remains unclear

The reversal is real as an archive-level policy comparison, but it need not involve any ability to distinguish better answers on individual questions.

For example, suppose four systems always succeed, a fifth succeeds 75% of the time, and fifteen always fail. A judge with a fixed generator preference ordering that ranks the fifth system above the four strong ones, followed by the failures, achieves 75% with all twenty, 100% with the historical four and approximately 66.8% with a random four. This reproduces both headline directions without using answer content.

This is not a counterexample to the paper's estimand. It is an alternative explanation that matters for interpreting the intervention. Equation 4 may largely suppress harmful generator preferences rather than preserve useful answer-level discrimination. Indeed, the adjusted four-way result implied by lines 236–238 is approximately 76.40%, barely above the historical leader's 76.19%.

A particularly informative diagnostic would decompose each policy's utility into the contribution from its marginal generator selection frequencies times generator mean grades, and the residual association between question-specific selections and grade deviations. Reporting this alongside adjusted entrant-selection and displacement rates would clarify what the judge contributes beyond generator identity.

### 3. Moderate: Evidence availability and evidence reasoning should remain separate claims

The Natural Questions interaction is persuasive for the specified intervention. The arithmetic is consistent: \(21.83-8.26=13.57\), equivalently \(1.75-(-11.82)=13.57\). Appendix E further shows both increased corrections and reduced losses.

However, first-match reaches 41.97%, versus 39.83% for the raw evidence-informed judges. This makes lexical support a strong competing mechanism, not a peripheral baseline. RAGTruth provides useful evidence against dependence solely on short-reference matching, but there the question-only judge must predict support from passages it cannot inspect. The intervention supplies information directly implicated in the definition of success.

The authors largely acknowledge these limitations. My concern is one of scope rather than correctness: the experiments establish sensitivity to access to relevant benchmark evidence, not a general improvement in reasoning or a demonstrated benefit from deploying retrieval. The near-disappearance of the RAGTruth interaction after historical adjustment (lines 504–508) further limits the operational conclusion.

### 4. Minor: Two mathematical qualifications need clarification

Equation 3 is correct with historical priority favoring incumbents. The general statement about random tie priorities at lines 72–74 requires replacing the strict raw-score comparison with comparison under the realized tie-broken order. With two equally scored candidates and opposite grades, random tie-breaking can produce a nonzero expansion effect that the displayed strict inequality misses.

Also, the economical grading recommendation in §7 should specify sampling according to the target analysis weights. Uniform sampling among changed questions does not generally recover the stated equal-group estimand when linked groups have unequal sizes.

## Questions for the authors

1. How large are the empirical minimax regret bounds on the 30 development panels, independently of whether historically selected schedules transfer?
2. How frequently do the adjusted policies select entrants or depart from the historical leader? What are the fitted slopes in Equation 4?
3. Which generators constitute the historical four and which reward judge is selected on each main task? How often does the agreement criterion effectively collapse to an all-ties solution, as it does on Natural Questions?
4. Can the authors provide the precise definitions of the restricted and broader parser-signature sets used for the grading sensitivity analysis?

## Reproducibility and suggested revisions

The protocol is comparatively detailed: Appendix A specifies the archive revision, judge families, scoring precision, clipping, fitting and uncertainty procedures. Appendix E describes the lexical controls, linkage, perturbation analysis and alternative grading checks. The supplied exact verifiers materially improve reproducibility of the mathematical contribution.

However, the enclosed material lacks the empirical replay code, score banks, split salts or explicit split manifests, exact verdict prompt templates, and the actual forecast commitment artifacts. The selected generator and judge identities are also insufficiently documented for a paper specifically about composition. Consequently, I could check the published arithmetic and inspect the mathematical verification procedures, but not reproduce the empirical estimates, intervals, chronology or LP certificate.

I recommend releasing machine-readable policy and split manifests, exact prompts and replay scripts, together with the numerical dual certificate where redistribution permits. The taskwise reversal table above would also improve the main presentation.

## Limitations and ethical considerations

The stated limitations are substantive and appropriate. These are conditional comparisons on fixed archives, not estimates over new generations, future providers or independently sampled tasks. The broad grading sensitivity interval of \([-1.24,19.02]\) on the five-task contrast deserves attention, although the positive result excluding both flagged tasks is reassuring. The paper appropriately avoids medical or financial deployment recommendations and acknowledges uncertainty about inherited annotations. I see no major additional ethical concern.

## Scores and recommendation

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Convincing central mathematics and carefully controlled empirical comparisons, with residual interpretive and reproducibility limitations. |
| Excitement | **4/5** | A memorable practical reversal and an elegant sharp construction with relevance beyond this particular benchmark. |
| Overall | **4/5** | Conference-quality contribution whose principal claims survive scrutiny. |
| Confidence | **4/5** | High confidence in the main argument and reported arithmetic; finite enumerations and empirical pipelines were not independently executed. |
| Reproducibility | **3/5** | Strong methodological documentation and theoretical verifiers, but important empirical artifacts are unavailable. |

**Current recommendation: Accept at conference level.** The failed primary predictions do not undermine the contribution; reporting them strengthens the credibility and usefulness of the study.

**Potential after revision:** A clearer separation of intrinsic schedule sensitivity from learnable schedule-specific advantages, together with a decomposition of generator identity and question-specific discrimination, would make this a substantially stronger paper.

**Oral presentation potential:** High. Figures 1 and 2 offer complementary, accessible demonstrations of why candidate composition matters and why pairwise balance alone cannot settle a selection decision. The presentation should emphasize the distinction between a sharp worst case and the much smaller transferred effects actually observed.
