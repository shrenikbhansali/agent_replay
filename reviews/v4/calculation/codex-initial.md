# A Judge’s Option Labels Shape Arithmetic Errors Two Generations Later

The paper claims that an arbitrary choice of option labels can create a positional shortcut that survives two rounds of training on arithmetically verified demonstrations and changes which specific wrong answers a downstream model produces.

## Summary

The authors construct arithmetic problems with two candidate calculations and ask a judge to choose between distinct successful solutions. They intervene on the judge’s A/B labeling while leaving the expressions in place. A teacher learns to generate the selected numerical traces, then supplies verified demonstrations on different problems to a fresh student from another model family. Neither learner receives the judge’s labels.

The central result is a substantial reversal of downstream order sensitivity under the two labeling conventions. Independently randomizing the final student’s display, while preserving its training replies, largely eliminates the measured interaction. Additional experiments isolate changes in the pairing of inputs and demonstrations, forecast transfer from other judges, manipulate credit at a single divergent token, and investigate weaker effects with prose and public solution lists.

I find the central existence result convincing and interesting. The strongest evidence comes from the combination of complementary interventions, rather than the magnitude of any individual headline number.

## Strongest contributions

**1. A consequential and unusually well-controlled demonstration of shortcut transmission.** Position bias in judges and permutation-based debiasing are established topics. The closest precedent I know is the teacher–student permutation debiasing work of Liusie et al. (2024). The preference-transmission work discussed in §7 is also relevant, particularly Magistrali et al. (2026), although I cannot independently establish priority against all the recent papers cited here. The distinctive contribution is that the original judge disappears, the intermediate learner becomes a generator of demonstrations, and a specific downstream error remains predictable despite checking every demonstrated numerical step. This is considerably more informative than another observation of order sensitivity.

**2. The matched interventions substantially improve causal interpretability.** Equation 2 and Appendix B.3 distinguish changing the available demonstrations from changing their assignment to displays. The four-arm design is particularly valuable because it evaluates the exchange intervention against both backgrounds of the unmatched examples. For Mistral–OLMo on GSM8K, Table 14 gives

\[
R=\frac{28.2-(-1.8)+21.2-(-11.1)}4=15.575,
\]

consistent with the reported 15.6 points. Appendix C.4 then implements matching at *both* teaching transitions. The latter is a strong control even though its selected population is not representative.

**3. The outcomes go beyond aggregate accuracy.** Testing whether the student produces the particular wrong result specified before evaluation, checking complete numerical trajectories, and changing operands are much stronger diagnostics than measuring accuracy alone. The same-problem reversals in Tables 17 and 36 are especially persuasive against an explanation based solely on changes in general competence or formatting.

**4. The paper distinguishes mathematical identities from empirical behavior.** The shuffle identity in §4 is correct under the stated independence assumption. Appendix E’s pairwise-balanced construction is a useful counterexample: setting \(S=JL\) preserves all pairwise uniformities while making the signed demonstrated position equal to the chosen letter sign. Equations 5–8 also appear correct under their explicit prefix and loss assumptions. In particular, cancellation of the shared-prefix log normalizer establishes a property of the objective, not a guarantee about optimization or generalization. The authors appropriately acknowledge the unsuccessful update-magnitude controls in Appendix L.

### Most decisive checks available from the submission

Table 35 independently gives the headline Linked contrast as

\[
[(80.6-24.3)-(41.7-68.6)]/2=41.6
\]

points. The Independent contrast is approximately −2.65 points, consistent with Table 1 after rounding. The 232 versus 2 predicted and reverse full-trajectory events also sum correctly from Table 36, across \(3\times2\times(247+181+496)=5,544\) opportunities.

More revealingly, summing Table 34 gives **4,160/4,655** first-position demonstrations on retained distinct ties under AB, versus **1,089/4,549** under BA. Independent reordering changes these to **2,307/4,655** and **2,234/4,549**. Thus the measured supervision imbalance is genuinely large and its proposed removal is quantitatively credible. Both histories even contain 7,232 student examples pooled across directions and fits, despite differing counts within fits. These checks support the proposed transmission channel without relying solely on the endpoints.

## Priority-ordered weaknesses

### 1. Moderate: The principal relay experiment does not isolate how much transmission comes from ties versus acceptance on single-success problems.

In §2, the two histories can retain different questions, responses and numbers of updates (Appendix D, lines 1518–1523). A teacher inclined to follow the first calculation can disproportionately pass single-success problems when the sole correct proposal is first. The resulting student learns a position–correctness correlation even without any ambiguous teaching target on those questions. Appendix R explicitly recognizes this possibility for a related experiment.

This does **not** invalidate the total effect of relabeling or the within-history display intervention. Nor can it explain away the matched-chain result, where single successes cannot change their target assignment. But it limits the interpretation of the large single-response effects as consequences specifically of choosing among ties at the second transition. The matched chains use different training mixtures and substantial joint filtering (Tables 27–28), so their effect sizes cannot identify that contribution.

The most informative extension would independently redraw student orders on retained distinct ties and single successes in a factorial comparison, keeping the same accepted rows and replies within each history. At minimum report the demonstrated-position rates on accepted singles alongside Table 34.

### 2. Moderate: The evidence for attenuation is stronger than the evidence for reliable removal.

The primary reduction statistic is signed \(T_{\text{Linked}}-T_{\text{Independent}}\), as confirmed by `relay_check.py`. A large positive reduction could also arise from a substantial reversal. The reported small Independent point estimates are reassuring, but the absolute summaries at lines 149–151 average fits before taking absolute values. They therefore do not quantify the typical magnitude for an individually trained student.

This distinction matters empirically: the three Independent SingleOp estimates at lines 471–473 average approximately 2.9 points but have mean absolute magnitude approximately 20.5 points. This is a different experiment, not evidence that Table 1 suffers the same instability.

I would report individual Independent estimates for the headline experiment, paired intervals on magnitude reduction, and a prespecified equivalence margin if claiming practical removal. With three fits, the crossed bootstrap is sensible for preserving pairing but has only ten distinct fit multisets (Appendix A). Multiplicity adjustment does not remedy limited training replication or adaptive expansion. The manuscript is commendably transparent about this.

### 3. Moderate: The practical scope is narrower than the abstract’s combined narrative suggests.

The numerical task explicitly invites proposal selection and requires execution in a highly standardized language. The simplest explanation—learning a positional selector followed by competent execution—is sufficient. This is an important failure mode, but it is not evidence of a general degradation in arithmetic reasoning.

The prose results make this distinction consequential. Table 25 supports the matched judge effect in only two of six comparisons, both for OLMo. Moreover, that comparison changes training population, number of updates, target representation and inference instructions relative to the numerical experiment. It demonstrates weaker effects in another regime, not an isolated protective effect of prose. It also does not establish attenuation through two prose-teaching generations.

The public-list follow-up is worthwhile, especially the same-problem reduction experiment in Table 81. Nevertheless, Table 77 reports exact copying of some candidate in approximately 96–98% of trained Logged responses. This is evidence about generative selection, not an independent reproduction of hidden-result arithmetic transmission. The distinction deserves greater prominence in §6.

### 4. Moderate, localized: An appendix decision appears inconsistent with its results.

Appendix N, lines 2205–2209, reports zero successful paired-command comparisons. Yet Table 55 gives positive adjusted intervals for both the accuracy and error differences on all three primary Qwen panels. The remaining requirement is positive accuracy differences in every fit.

Under the specified crossed bootstrap, this is difficult to reconcile. For example, a nonpositive ASDiv fit would be selected three times with probability \(1/27\). Conditional on that draw, the item contrast lies in \([-2,2]\); its resampled mean has variance at most \(4/568\). Even a conservative one-sided variance bound puts at least approximately 1.46% of the overall bootstrap distribution below 6.8 points, inconsistent with a 6.9-point lower endpoint at the stated 0.417th percentile, apart from extremely unlikely simulation error. Please reconcile the criterion, table and underlying fit estimates. This does not affect the primary relay result.

### 5. Minor: Forecasting and literal exclusion need precise wording.

The forecast is a useful prospective test on familiar tasks, not a calibration-free prediction before any student training. It uses one deterministic calibration fit per reader and benchmark (Appendix C.1). Since every calibration is positive, predicted rankings are identical across all six reader–benchmark panels. The 84.7% ordering score therefore reflects six judge pairs evaluated repeatedly, not 36 independent judge-pair predictions. Table 20 also shows that AB-only has substantially lower regret for selecting the least affected judge.

Likewise, “appears nowhere in the input” (lines 47–49) is stronger than the primary numerical-literal screen. Appendix K correctly explains the distinction.

## Questions and recommended revisions

1. What are the accepted-single position frequencies in the §2 chains? Does the tie-only display intervention account for most of the observed reduction?
2. What are the three fit-specific Independent effects in each Table 1 panel? How often is the absolute effect reduced within a fit?
3. Which precise criterion produced the zero-success statement in Appendix N?
4. Can the authors provide the operand-edit construction and eligibility algorithm? Appendix H appears to contain only a heading in the supplied text; Table 45 gives outcomes but insufficient detail to reconstruct the edits.

I would prioritize these clarifications and a consolidated table distinguishing the single-response, matched-chain and deliberately weighted-token experiments over further benchmark expansion.

## Reproducibility and supplement

I inspected the supplied source statically; I did not execute it. The supplement is unusually substantial. The masking and batch-normalization code implements the claimed token conservation, and the grade-analysis scripts generally preserve the intended paired units. For example, the three `path-o37-gsm` numerators in `tallies.csv` give \(100(138+192+211)/(6\cdot247)=36.5\) points, reproducing Table 5.

There is nevertheless an important distinction between **reanalysis and regeneration**. The full advertised archives should permit extensive grade-level reanalysis. The numerical arrays themselves were omitted from this review packet, so I could not independently recalculate bootstrap intervals, verify trajectory flags or check file digests. The original generations and proposal identities are also absent by design.

The optional drivers support reconstruction of the token-weighting experiments, related cross-family teaching experiments and public-list training from external inputs. However, `supplement.zip/relay.py` implements the deliberately weighted teachers, not the Mistral-letter relay in §2. The separate `relay.zip` supplies analysis of already recorded grades, not that experiment’s training and filtering pipeline. I would strongly encourage releasing its generation driver and anonymized acceptance/assignment records. Also, `student_design.evaluation` hard-codes historical conflict counts despite the acknowledged possibility that regenerated proposal banks differ.

## Limitations and ethical considerations

The limitations section accurately recognizes enrichment, benchmark reuse, pretraining exposure and restricted model coverage. The masked semantic assessment in Appendix K is useful but appropriately not presented as independent human validation. Exact numerical success need not imply a semantically correct solution. I see no substantial ethical concern beyond respecting dataset and model licenses and avoiding overgeneralization of the proposed mitigation.

## Scores and recommendation

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strong complementary interventions and coherent mathematics; residual attribution and uncertainty issues. |
| Excitement | **4.5/5** | Memorable, consequential demonstration with a practical diagnostic and an elegant supervision-level intervention. |
| Overall | **4/5** | Conference-quality contribution on the strength of the controlled transmission result. |
| Confidence | **4/5** | Main arguments and extensive supporting material are inspectable; raw measurements and recent-priority claims remain unverified. |
| Reproducibility | **3/5** | Excellent reanalysis support and considerable reconstruction code, but incomplete regeneration coverage of the headline experiment. |

**Current recommendation: Accept at conference level.** The central result survives my strongest alternative explanation as an existence claim, even if the relative contributions of the transmission pathways remain unresolved.

**Potential after revision:** Stronger conference paper, potentially award-competitive if the authors resolve the reporting discrepancy and establish reliable per-fit attenuation and clearer pathway attribution.

**Oral presentation potential:** High. Figure 1, the matched demonstration exchange, and the pairwise-balanced counterexample would make an unusually accessible presentation of a technically substantive result.