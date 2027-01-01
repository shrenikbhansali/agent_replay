# Initial Review: Correct Answers, Different Lessons: What Verification Leaves Uncontrolled

## 1. Summary

The paper investigates whether verifying the correctness of supervised demonstrations is sufficient to control what a language model learns from them. It identifies two routes through which consequential dependencies can survive verification:

1. **Pairing among multiple passing answers.** The authors construct training histories with matching marginal supervision, including weighted token counts at every output position, but different associations between response headings, candidate positions, and demonstrated programs. These histories produce predictable reversals in which incorrect programs students reproduce.
2. **Selection with a unique passing answer.** A teacher receives randomized advice and selects between calculations. Conditioning on successful selections makes the advice informative. Students trained with the retained advice exhibit substantially greater sensitivity to a particular numerical error than students trained with independently redrawn advice on the same accepted examples.

The paper additionally investigates single-token interventions, transmission through successive learners, and applicability to released mathematical selection data.

**Overall assessment:** This is a thoughtful, unusually well-controlled empirical paper. Its principal contribution is not the observation that models learn shortcuts, but the demonstration that consequential differences in behavior can be induced while preserving unusually strong properties of the verified supervision. I find the two central experimental contrasts convincing within their stated scope. Generalization to less constructed workflows, statistical precision across training runs, and reproducibility of several secondary experiments remain concerns.

## 2. Contributions and originality

The main contributions are:

- A precise account of which aspects of autoregressive supervision are not captured by marginal token and complete-response counts (§2–3.1).
- A controlled demonstration that these differences can determine *which particular incorrect answer* a student produces on held-out conflicts.
- Evidence that changing supervision at a single branching token is sufficient to induce a substantial behavioral effect (§3.4).
- A paired comparison of advice-assignment policies after verification, holding accepted examples and numerical targets fixed (§4).
- An evaluation showing that reducing sensitivity to misleading advice can simultaneously reduce accuracy under helpful advice, leaving the average nearly unchanged (§5.1).

The theoretical observations themselves are relatively elementary. The originality primarily lies in the experimental constructions, identification strategy, and behavioral measurements.

## 3. Strengths

### S1. Particularly strong control of the training intervention

The construction in Figure 1 and §3.1 is elegant. Both histories give the headings total weights of five and three, respectively, and both programs four units each within a display. Reversing the display also balances the complete-response weights for each specific program across histories.

Consequently, the intervention changes the conditional association without introducing a simple difference in program frequency or response length. Retaining zero-weight rows and matching updates further strengthens the comparison (Appendix A.1).

The distinction between greedy decoding and sampling from an ideal conditional fit (p. 2) is especially important and correctly stated.

### S2. The behavioral evidence goes substantially beyond average accuracy

Table 1 is compelling because the predicted reversal must occur jointly across conditions on the same question and paired fit, rather than merely appearing in aggregate.

Of 5,742 question–family–seed observations:

- 2,106 exhibit the prescribed joint reversal.
- 1,854 additionally satisfy the strict reproduction criterion.
- Zero exhibit the mirror pattern.

Approximately 88% of joint reversals therefore satisfy the stronger copying criterion. This provides significantly better evidence for the proposed behavioral interpretation than an accuracy interaction alone.

The single-token experiment is also striking: 1,034 prescribed failure events under First, compared with two under Next and eight under Later (Table 5). The additional requirement that both fitted models solve the problem unaided makes this a particularly informative diagnostic.

### S3. The advice experiment identifies a meaningful intervention

The Keep–Redraw comparison (§4.2) appropriately holds fixed the accepted questions, candidate order, labels, numerical targets, initialization, and training schedule.

The authors correctly distinguish this comparison from the total effect of filtering. In particular, screening out difficult questions cannot explain the difference between these two arms because both lose the same questions.

The numerical-error outcome is also well designed. Requiring a specific incorrect result absent as a numeric literal from the input, and subsequently checking the complete incorrect numerical trace (Table 7), provides stronger evidence than measuring agreement with an endorsed letter.

### S4. Honest treatment of negative and inconclusive results

The paper reports numerous results that qualify its preferred interpretation:

- The failed joint directional criterion in Table 2.
- Failure to establish matched-odds equivalence.
- Failure to establish an intrinsic advantage per unit of gradient or optimizer update (Appendix A.2).
- The opposite advice-selection effect for Mistral.
- The inconclusive Keep–Remove comparisons.
- Mixed results on released lists and free explanations.

This candor substantially increases my confidence in the paper.

## 4. Weaknesses, ranked by significance

### W1. The strongest evidence concerns deliberately constructed supervision; broader applicability is less established

**Significance: High for impact, not fatal to internal validity.**

The program experiments deliberately enrich ties, present both orders together, and impose a strong position-conditioned association through specially constructed loss weights. Approximately 70% of SQL training questions and 50% of Python training questions contain ties (§3.1).

The resulting effects also differ considerably by domain. From Table 1, the joint reversal rate is approximately:

- SQL: 1,998/4,590 = **43.5%**
- Python: 108/1,152 = **9.4%**

The experiments most closely resembling existing data-collection workflows are considerably less decisive. On GenSelect, the single-label intervention produces effects of approximately half a point with inconsistent seed signs; the broader intervention passes the planned comparison for only one student family (§5.3). Only two of six free-explanation comparisons pass their planned test.

The paper acknowledges these limitations, which is appropriate. Nevertheless, the distinction between **demonstrating that an association can be taught** and **establishing that ordinary verification pipelines commonly teach consequential associations** should remain central to the framing.

I would particularly welcome a compact quantitative table for the public-workflow experiments, including seed-level effects and uncertainty. These experiments are important enough to merit more than the current narrative summary.

### W2. Several experiments are insufficiently specified for independent reproduction

**Significance: Moderate to high.**

Appendices A and B provide useful information about optimization, splits, grading, and decoding. However, important details remain difficult to reconstruct from the manuscript:

- Exact teacher prompts, suggestion formatting, and letter-logit extraction conventions.
- Complete program-generation and arithmetic-proposal-generation procedures.
- Exact model revisions and proposal-bank construction.
- The precise supervision applied in the GenSelect single-label intervention.
- Detailed methods and outcomes for the free-explanation comparisons.

The missing teacher-prompt details are particularly consequential given that Mistral exhibits the opposite selection effect from OLMo (Table 3).

Appendix C explicitly distinguishes reconstructing reported summaries from repeating generation. I cannot assess the accompanying outcome arrays from the supplied manuscript alone. The authors should provide sufficient anonymized generation and preprocessing specifications to reproduce the underlying experiments, not merely their reported statistics.

### W3. Training-run uncertainty deserves more prominence

**Significance: Moderate.**

The statistical design is generally careful: the authors preserve paired observations, resample database clusters for SQL, and distinguish repeated fits from distinct questions.

Nevertheless, three or five paired training seeds provide limited information about the distribution of training variability. In particular, the adjusted 99.167% bootstrap intervals in Tables 2 and 6 should not be interpreted as providing highly precise estimates of behavior over arbitrary new training runs.

Table 6 illustrates the issue well. For Qwen's Keep–Redraw contrast, the questions-only interval is [11.93, 14.60], whereas the seeds-only interval is [9.27, 17.24]. Training variability is substantial relative to question uncertainty.

I recommend reporting the individual paired-seed estimates for the principal experiments, together with task-specific estimates for the advice experiment. For Table 1 and Table 5, uncertainty around the descriptive event rates would also be useful.

This is not a reason to dismiss the large observed effects. It is a reason to distinguish confidence in the observed experimental phenomenon from precision about its expected magnitude under replication.

### W4. The advice intervention identifies an assignment-policy effect, not a unique mechanism

**Significance: Moderate.**

Keep versus Redraw changes more than the overall probability that advice is helpful. It can also change associations between advice and question difficulty, candidate identity, display position, and other properties of the accepted examples.

These are legitimate components of the intervention. However, the experiment does not establish that the aggregate 70.07% helpful-advice rate alone explains the observed transfer.

A useful additional condition would independently assign helpful advice with the same overall frequency as Keep, while breaking its item-specific relationship to teacher success. This would help distinguish learning from aggregate reliability from learning more structured selection dependencies.

The Remove result is also important. Qwen's sensitivity is actually higher under Remove than Keep (22.54 versus 19.23 points), and neither student's adjusted Keep–Remove interval excludes zero (Table 6). Thus, the strongest supported conclusion is relative: **preserving selected advice produces greater sensitivity than randomizing it**, not necessarily that filtering creates sensitivity that would otherwise be absent.

The authors largely respect this distinction, but it merits greater visibility in the abstract or conclusion.

### W5. The transmission experiment would benefit from a directional analysis

**Significance: Moderate to minor; concerns a secondary contribution.**

Section 5.2 reports a mean within-fit absolute contrast of 28.5 points under preserved displays versus 4.4 under independently redrawn displays.

Absolute contrasts can be positive even when the direction varies arbitrarily between fits. Appendix C recognizes this issue by reporting that the latter estimate becomes 1.3 points when signed effects are averaged first.

I would like to see the corresponding signed analysis for both conditions, oriented according to the judge's observed preference, and the frequency with which the downstream learner inherits the predicted direction.

The existing comparison is suggestive of transmission, but directional consistency would make the interpretation considerably stronger.

## 5. Concrete technical and statistical checks

| Claim | Assessment |
|---|---|
| Matching marginal supervision (Figure 1) | Correct under the specified weighting and tokenization assumptions. |
| Prefix decomposition, Eq. 1 | Correct grouping of teacher-forced cross-entropy. It does not establish gradient equivalence or generalization, as acknowledged. |
| Position contrast, Eq. 2 | The Qwen/BIRD example gives approximately \((41.9-(-57.2))/2=49.55\) points, consistent with Table 1 up to rounding. |
| Conditional odds, Eq. 3 | Correct. At \(\rho=3/4\), the selected \(q\) values yield odds \(5:9\) and \(7:3\). The boundary is \(q+\rho=1\). |
| Selection probability, Eq. 4 | Correct. OLMo gives \(97.70/(97.70+41.74)\approx70.07\%\); Mistral gives approximately 41.55%. |
| Advice sensitivity, Tables 4 and 6 | The reported 13–14 point contrasts are consistent with the displayed component rates, allowing for rounding. |
| Equal-exposure accuracy | The misleading-advice gains and helpful-advice losses nearly cancel. The authors correctly refrain from claiming equivalence. |

Two interpretive qualifications deserve emphasis:

- **The conditional-odds experiment does not identify a quantitative transfer law.** Table 2 supports a directional tendency, but one seed violates the planned criterion, the marginal amount of program credit changes, and matched-odds equivalence is not established.
- **The specified numerical error is not the complement of accuracy.** For example, under helpful advice, Qwen's accuracy differs by approximately 11.1 points between Keep and Redraw, whereas the specified wrong-result rate differs by only 4.53 points. Other errors therefore contribute materially to the deployment trade-off. A decomposition into correct, specified incorrect, other incorrect, and malformed outputs would improve interpretation.

I did not identify an obvious arithmetic inconsistency or fatal identification error in the two principal experiments.

## 6. Relationship to prior work

Section 6 appropriately positions the paper relative to shortcut learning, selection bias, verified self-training, preference-based transmission, and permutation or format debiasing.

Based on the cited descriptions, the closest distinctions are:

- Unlike the preference-supervision studies of Moya et al. and Magistrali et al., the central interventions use likelihood training on passing answers rather than preferred/rejected labels.
- Unlike the permutation and format interventions of Liusie et al. and Yu et al., the paper explicitly studies what happens when the accepted target remains fixed while its visible context changes.
- Relative to conventional verified self-training, the paper emphasizes dependencies involving proposals and cues that remain visible to the student.

I would strengthen the discussion of why ordinary permutation augmentation is insufficient: the heading construction demonstrates that even balancing both candidate orders can leave a consequential higher-order association intact.

I cannot establish exhaustive novelty from the supplied references alone. The strongest novelty claim is the controlled empirical isolation of these dependencies, rather than a new theory of selection bias or autoregressive learning.

## 7. Questions for the authors

1. Can you report individual seed-level estimates for the principal program and advice contrasts, including task-level advice effects?
2. What are the realized helpful-advice, letter, and position distributions in each Keep and Redraw training seed?
3. Can you provide the exact teacher prompts and logit-scoring procedure, particularly given Mistral's unexpected negative selection effect?
4. In the GenSelect single-label experiment, how is the changed token supervised relative to the remaining continuation? Does the intervention preserve a valid complete demonstrated answer?
5. What proportion of preserved-display transmission contrasts have the direction predicted by the originating judge?
6. Which components of the generation pipeline and proposal banks will be available for independent replication, rather than reconstruction of the reported tables?

## 8. Limitations and ethics

The limitations section is unusually substantive and accurately identifies incomplete execution checks, restricted student families, repeated questions, and limited seed counts. The distinction between passing an execution check and establishing semantic correctness is appropriate.

The provenance and licensing discussion is sensible. Given the execution of generated Python programs, a brief description of execution isolation and resource restrictions would improve the methodological and ethical documentation.

## 9. ARR assessment

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strong paired interventions and appropriately qualified conclusions; some uncertainty and replication limitations. |
| Excitement | **3.5/5** | Memorable experimental construction and useful implications for verified supervision, tempered by uncertain prevalence in ordinary workflows. |
| Overall assessment | **3.5/5** | Borderline conference; strong Findings recommendation. |
| Reviewer confidence | **4/5** | The principal experimental logic and reported numerical relationships are clear. Confidence is lower for the secondary experiments and exhaustive prior-work assessment. |

**Recommendation:** I favor acceptance, at least to Findings. The paper offers a convincing existence demonstration with unusually careful controls and a worthwhile methodological lesson for researchers constructing verified training data.

I would not require additional model families, a mechanistic explanation, or a demonstration of improved end-to-end utility for acceptance. Those are valuable future directions rather than prerequisites for the stated contribution. My principal reservations about main-conference placement concern the comparatively limited evidence outside the constructed settings and the incomplete reproducibility of the experiments closest to real data-collection workflows.
