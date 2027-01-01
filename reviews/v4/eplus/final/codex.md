# Initial review: *Correct Answers, Different Lessons: What Verification Leaves Uncontrolled*

## Summary

The paper investigates whether verification of training demonstrations is sufficient to control what a language model learns from them. It identifies two ways in which consequential associations can remain.

1. **Pairing among passing answers (§3).** The authors construct training histories with identical marginal supervision statistics but different associations between proposal order, output heading, and demonstrated program. Models subsequently exhibit different positional preferences and reproduce different failing programs on held-out problems.
2. **Selection with a unique passing answer (§4).** A teacher receives randomized advice before selecting between calculations. Conditioning on successful selections makes that advice informative. Preserving versus independently redrawing the advice during student training changes the student's propensity to produce a particular incorrect numerical result.

The paper further investigates interventions at individual output decisions, transmission through successive learners, and applicability to released solution-selection data.

**Overall assessment:** This is a carefully controlled empirical paper with a convincing central finding. Its strongest contribution is demonstrating that fixed verified targets and surprisingly strong matching of supervision statistics can coexist with substantially different learned behaviors. Its principal limitations concern external validity, the interpretation of the interventions, and incomplete reporting of several secondary experiments.

## Contributions and strengths

### 1. Particularly strong control of the supervision in the first experiment

The construction in Figure 1 and §3.1 is elegant. I checked the matching argument: within each display, both histories allocate five units to `Answer`, three to `Solution`, and four to each program. Reversing the display also matches the complete heading–program counts for each question across histories.

The resulting difference is therefore not attributable simply to training more frequently on a particular program, heading, or output token at a particular position. The authors correctly distinguish these marginal counts from prefix-conditional supervision in Eq. 1.

The distinction between greedy generation and sampling from an ideal conditional fit (pp. 2–3) is especially important and well explained.

### 2. Evidence beyond differences in aggregate accuracy

The same-question conjunction in Table 1 is substantially more informative than a comparison of average positional biases. Across 5,742 question–family–seed observations, 2,106 satisfy all eight predicted forced-heading grades, with no reverse-pattern observations. Of these, 1,854 additionally satisfy the stringent copying and free-generation conditions.

The single-token intervention also produces a striking result: 1,034 prescribed paired failures, compared with two and eight under the subsequent-position controls (Table 6). Requiring both models to solve the problem without proposals makes this a particularly useful diagnostic.

### 3. A well-identified comparison in the advice experiment

The arithmetic experiment separates the teacher's selection from the numerical target supplied by execution. Matching the retained questions, actual targets, proposal displays, initialization, and training schedules makes Keep versus Redraw a credible intervention on the context accompanying successful demonstrations (§4.2).

The results are substantial and consistent across the reported task and seed means (Tables 8–9). The full-wrong-trace and paraphrase checks, together with high response validity after adaptation (Table 10), strengthen the evidence that this is not merely a formatting artifact.

### 4. Unusually candid reporting of negative and inconclusive results

I appreciated the explicit reporting of the failed joint directional prediction in Table 2, unsuccessful matched-update comparisons, failed independent-transfer coverage criterion, and limited results with free explanations. The paper generally distinguishes failure to establish equivalence from evidence of a difference.

The removal control is also important: it prevents the paper from incorrectly attributing all student sensitivity to teacher filtering.

## Weaknesses, ranked by significance

### 1. The practical scope of the findings remains uncertain

**Significance: Major, but not fatal to the central controlled claim.**

The principal experiments establish that these behaviors *can* be induced under carefully constructed supervision. They provide considerably less evidence regarding their prevalence or importance in ordinary verified-data pipelines.

- The program training sets deliberately contain approximately 70% SQL ties and 50% Python ties (§3.1).
- The training protocol groups both proposal orders and multiple alternative replies into the same optimizer update (Appendix A.1).
- The arithmetic evaluation selects 924 of 8,029 problems under restrictive execution and numerical-literal criteria (§4.3).
- The independent transfer experiment obtains only 26 eligible questions from 10,529, with one stratum represented by a single question (Appendix B.1).

The public-data experiments in §5.3 are therefore particularly important, but their results are mixed. Single-label interventions have small, seed-inconsistent effects; the broader intervention passes the planned comparison for only one learner; and the follow-up incurs placement-averaged accuracy losses of 3.6–4.4 points.

The manuscript acknowledges these limitations. Nevertheless, the natural-workflow results receive much less quantitative documentation than the constructed experiments.

**Requested revision:** Give the released-list experiments a complete results table, including training and evaluation sizes, per-seed effects, uncertainty, original accuracy, intervention accuracy, and the exact planned success criteria. This would substantially improve the reader's ability to judge practical relevance without requiring a new large-scale study.

### 2. The evidence for copying is strong, but its contribution to the aggregate effect is not fully quantified

**Significance: Moderate to major.**

Section 3.2 concludes that literal reproduction accounts for much of the effect. The strict-copy conjunction establishes that this mechanism is common among questions satisfying the complete predicted pattern. It does not directly decompose the aggregate positional contrast.

For example, the APPS–OLMo row contains 19 strict-copy events among 576 question–seed observations. These events contribute approximately 3.3 percentage points to the forced-`Answer` contrast of 31.0 points. Other observations may also involve copying, but the reported conjunction does not establish how many do.

Similarly, \(C\) is a difference of positional gaps. Its sign alone does not establish that both individual histories prefer opposite positions, although the joint-flip evidence establishes this behavior on many individual questions.

**Requested revision:** Report the underlying positional gaps \(G_F,G_L\) and decompose \(C\) into contributions from exact reproduction of the failing proposal versus other failures. This could be done using existing generations and would make the paper's behavioral interpretation considerably sharper.

### 3. The advice experiment identifies a reassignment effect, not necessarily acquisition of a new preference through filtering

**Significance: Moderate.**

The primary finding is convincing, but its interpretation deserves continued restraint.

Table 4 reports:

| Student | Keep \(S\) | Redraw \(S\) | Remove \(S\) |
|---|---:|---:|---:|
| Qwen | 19.23 | 5.97 | 22.54 |
| OLMo | 18.25 | 4.18 | 14.96 |

The approximately 13–14-point Keep–Redraw differences do not establish that Keep creates the sensitivity. They are also compatible with randomized advice teaching an already-responsive learner to disregard that advice. The authors appropriately recognize this in §4.4.

Furthermore, the reliability experiment in Table 11 suggests that much of the effect survives random reassignment of advice while preserving its helpfulness rate. For the OLMo teacher, the permutation-versus-fair contrast accounts for approximately 76% and 82% of the respective Keep-versus-fair contrasts.

Thus a relatively simple explanation—adaptation to the empirical reliability of a visible cue—appears sufficient to explain much of the phenomenon. The additional contribution of item-specific assignment is less firmly established.

**Requested revision:** Report paired Redraw–Remove uncertainty directly, and distinguish more prominently between learning cue reliability, preserving item-specific associations, and inheriting a teacher's preference. These are related but different claims.

### 4. Statistical precision is limited by the number of independent fits

**Significance: Moderate.**

The resampling procedure is generally thoughtful. It preserves pairing, clusters SQL questions by database, and retains multiple displays of the same question together (Appendices A–B). These are important strengths.

Nevertheless, three or five paired training seeds provide limited information about the distribution of training outcomes. Generating 10,000 bootstrap samples does not overcome this limitation, particularly for the reported 99.167% intervals. The 11 BIRD database clusters also limit tail estimation.

Table 9 illustrates the importance of training variability: for Qwen Keep–Redraw, the question-only 95% interval is [11.93, 14.60], whereas the seed-only interval is [9.27, 17.24].

I regard the main effects as credible given their sizes and directional consistency, but place less confidence in the exact coverage of the adjusted intervals or fine comparisons between effects. Reused evaluation questions and shared fitted models likewise prevent interpreting the reported conjunction counts or 18 transmission estimates as independent replications.

The paper should also clarify whether the secondary removal comparisons belong to the original six-comparison family or merely use its critical quantiles (Appendix B and Table 9).

### 5. Several secondary claims are difficult to audit or reproduce

**Significance: Moderate.**

The appendices provide useful implementation details, but several results lack the corresponding quantitative evidence:

- Table 2 omits the intervals for the difference between settings and the matched-odds equivalence comparisons.
- Appendix A.2 describes unsuccessful gradient- and optimizer-matched tests without reporting their individual estimates.
- Table 12 refers to a joint success criterion involving an error endpoint that is not displayed.
- The stronger transmission decomposition mentioned in §5.2 is not reported at sufficient resolution to assess which panels failed.

Appendix C also distinguishes reconstructing tables from regenerating the experiments. The latter requires model revisions and proposal banks. Based on the manuscript alone, I cannot assess whether the accompanying artifacts permit full reproduction.

I recommend documenting exact checkpoint revisions, proposal-generation procedures, split identifiers, and intervention specifications, alongside the reported outcome arrays.

## Identification and statistical checks

Several aspects of the paper withstand direct inspection:

- **Conditional odds:** Eq. 3 follows from the assigned weights. At \(\rho=3/4\), the two settings yield odds of \(5:9\) and \(7:3\), respectively. The decision boundary \(q+\rho=1\) is correct. However, changing \(q\) also changes marginal program credit, and the experiment does not uniquely validate an odds-based model of transfer. The authors correctly acknowledge this.
- **Selection:** Eq. 4 is ordinary conditioning. For OLMo, \(97.70/(97.70+41.74)\approx70.07\%\), consistent with Table 3. The causal contribution of the study is the subsequent randomized reassignment on fixed successes, not this identity.
- **Sensitivity:** The reported 13–14 points are differences in *changes in a specified error rate*, not unconditional error reductions. This distinction is essential.
- **Accuracy trade-off:** For Qwen, the approximately 10.73-point improvement under misleading advice and 11.11-point loss under helpful advice imply a change of approximately −0.19 points at equal exposure, consistent with §5.1. This establishes cancellation, not equivalence or a general deployment benefit.
- **Single-token intervention:** The results establish sufficiency under the specified training protocol. They do not establish that the first differing token has an intrinsically privileged causal role per unit of optimization, especially given the failed matched-magnitude controls.

## Novelty and relationship to prior work

As described in §6, the broad ingredients are familiar: shortcut learning, annotation artifacts, endogenous selection, positional bias, and sensitivity to user endorsements. Neither the cross-entropy decomposition nor the selection identity is itself a substantial theoretical contribution.

The more distinctive contribution is the **experimental identification strategy**. In contrast with the preference-supervision work attributed to Moya et al. and Magistrali et al., these effects arise under likelihood training on passing targets without explicit rejected-answer labels. Relative to the permutation and format interventions attributed to Liusie et al. and Yu et al., the fixed-target comparisons make the cost of removing a genuinely informative cue particularly clear.

I find this distinction meaningful. The contribution is best positioned as a controlled empirical investigation of verified supervision rather than a new general theory of spurious feature learning. I cannot independently verify literature coverage from the supplied manuscript.

## Questions for the authors

1. What fraction of each positional contrast is attributable to exact copying of an incorrect proposal, rather than other incorrect generations?
2. In the tag experiment, how frequently do the fitted models actually generate the favored tag? Does the predicted reversal persist when that tag is supplied?
3. What are the paired uncertainty intervals for Redraw versus Remove?
4. Can the authors provide the missing quantitative results and joint-test definitions for the public-list, matched-odds, and explanation experiments?
5. Which artifacts permit regeneration of the proposal banks and verification outcomes, rather than only reconstruction of summary tables?

## ARR assessment

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strong paired interventions and convincing primary evidence; some secondary claims are under-documented. |
| Excitement | **3.5/5** | Elegant experimental controls and practically relevant findings, although the underlying statistical principles are familiar. |
| Overall assessment | **3.5/5 — Borderline Conference** | A substantial and credible empirical contribution, with unresolved questions about practical generality and the interpretation of secondary experiments. |
| Reviewer confidence | **4/5** | The principal constructions and reported comparisons can be assessed closely from the manuscript; artifacts and independent literature coverage remain unverified. |

**Recommendation:** I would support publication in Findings and am inclined toward main-conference acceptance if the authors strengthen the quantitative reporting and clarify the scope of the behavioral claims.

I see **no fatal identification flaw in the two principal controlled experiments**. The most important revisions concern existing evidence and its interpretation. Broader model families, alternative decoding strategies, more natural tie frequencies, and independent large-scale replication would be valuable future work, but I would not require all of them for acceptance.
