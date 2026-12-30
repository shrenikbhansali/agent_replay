# One Token of Training Credit Can Decide When a Model Copies the Wrong Program

The paper claims that assigning training credit at the first token where two passing solutions diverge can determine which proposal a model subsequently copies on unseen problems, even when every later token receives the opposite assignment.

## Summary

The authors study language models trained to produce solutions given two candidate programs. Their principal experiment holds the teacher-forced sequences and total weight of every target token fixed, changing only which presentation order receives that weight. They separate credit at the first differing token (FIRST) from credit on subsequent tokens (LATER), including a factorial experiment in which these assignments compete (OPPOSED).

Across SQL and Python tasks, the first assignment overwhelmingly determines the direction of the learned order preference. The authors extend this observation to independent proposers, arithmetic computations, transmission through verified demonstrations, and training distributions with identical token marginals. Finally, they distinguish these deliberately induced effects from those measured on released mathematical solution lists.

**My assessment is that the central empirical result is compelling and unusually well controlled.** The main reservations concern interpretation of the token's exceptional efficacy, the precision of the practical conclusions, and the auditability of several secondary experiments.

## Strongest contributions

**1. A convincing experimental decomposition.** The four-sequence construction on p. 2 is the paper's main contribution. It separates the supervision of a choice from supervision of its continuation without changing the available strings, total token weights, or teacher-forced histories. The pairing within microbatches and common optimizer-step denominator (Appendix A.2) matter substantially here. This is considerably more informative than comparing two ordinary fine-tuning datasets with different selected answers.

**2. The result survives direct competition and meaningful transfer tests.** FIRST versus NEXT is striking, but OPPOSED is more persuasive: a large behavioral effect survives assigning substantially more tokens to the other position. The independent-proposer experiment (§4, Tables 20–24) addresses a credible alternative explanation involving recognition of the writer's own backbone or familiar proposal styles. On 111 new conflicts, the pooled FIRST contrasts are 64.1 and 64.3 pp, versus 0.6 and 2.7 pp for NEXT. The authors also report an execution inconsistency and demonstrate that excluding it does not change the directional conclusions.

**3. Several genuinely informative extensions.** The heading experiment (§6) establishes that even matching per-display program frequencies and token marginals does not suffice to match greedy behavior. The more general prefix-linkage experiment (Appendices E–F) is particularly illuminating: the tag preference stays positive while the program preference reverses. Appendix H's inference intervention further separates acquiring a preference from redirecting an already initiated copy.

**4. Appropriate restraint about utility.** The distinction between installing a preference and finding one in collected data is valuable. Reporting the competitive simple baselines, failed comparisons, and the Mistral unaided-generation failure makes this a substantially more credible paper.

### Novelty

From my knowledge of the literature, the closest conceptual precedents include Qi et al. (2024) on concentration of alignment behavior in early tokens and Lin et al. (2024) on identifying consequential token decisions. The closest precedent as described in the manuscript is Ren et al. (2026), which explicitly trains at divergent branches. I cannot independently establish priority relative to that recent work. Nevertheless, the matched intervention between *two accepted answers*, opposition of choice and continuation credit, and subsequent reversal of errors on different problems constitute a substantive contribution beyond observing that early tokens matter.

## Technical assessment and decisive checks

The mathematics in §2 and Appendix B checks out. The KL decomposition follows from the chain rule on terminated strings, and the bound on branching prefixes follows from counting tree edges. Common support is necessary for the stated finite comparison, as the authors recognize. The softmax normalizers in Eq. 2 cancel within each display, giving the claimed signed logit contrast. These identities identify a difference in objectives at fixed parameters; they do **not** guarantee a particular trained model's behavior. The manuscript generally maintains this distinction well.

My most decisive check is the factorial reconstruction from the reported accuracies. For OLMo on APPS (p. 3, Tables 7–11), the four signed gaps are approximately

| Credit at the first difference | Later favors first | Later favors last |
|---|---:|---:|
| First | 68.6 | 67.7 |
| Last | −52.8 | −68.6 |

Changing the first assignment while holding later credit fixed therefore changes the gap by **121.4 or 136.3 pp**, whereas changing later credit at fixed first assignment changes it by 0.9 or 15.8 pp. These also reproduce \(C_{\mathrm{ALL}}\approx68.6\), \(C_{\mathrm{OPPOSED}}\approx60.25\), and the later-credit coefficient of approximately 4.17 pp. The latter is evidence against treating suffix credit as universally irrelevant.

One can establish something stronger than an aggregate difference from Table 9 alone. For APPS–Qwen, the fixed-continuation difference is 150.9 pp. Each problem–seed observation contributes a difference between two order gaps in \(\{-1,0,1\}\). Unless both writers pass exclusively in opposite predicted orders, that difference is at most one. Consequently, **at least approximately 51% of these observations must exhibit the full opposing grade pattern** for that contrast. This does not require an assumption of independent observations or establish solo success, but it reinforces the substantive size of the effect.

The headline counts also reconcile: Table 12 gives \(188+168+100=456\) distinct problems and \(403+392+239=1,034\) events. These are different quantities. Only ten problems exhibit the event in every fit; the abstract correctly says “at least one paired fit.” Of the 1,034 events, 998 involve two exact wrong copies, implying that at least 420 distinct problems exhibit that stronger pattern.

## Priority-ordered weaknesses

### 1. Moderate — exceptional efficacy per unit of learning signal remains unresolved

The strongest alternative explanation is that these writers are readily trained as selectors that subsequently copy. The disputed token has a comparatively large, coherent, position-dependent learning signal, while most continuation tokens are easily predicted from the answer prefix. Matching token counts is not matching optimization pressure.

This explanation is compatible with the central result, rather than a refutation of it. However, the most relevant additional evidence is unusually buried: Appendix L, lines 1637–1664, reports that **none of twelve program comparisons and none of twelve numerical comparisons** passed the planned criteria after gradient- or update-magnitude matching. The arithmetic intervention was substantially attenuated by matching.

The authors appropriately acknowledge that the experiment is inconclusive, but provide neither the arm-level results nor sufficient implementation detail to assess it. The distinction between efficacy under the specified training objective and efficacy per unit of parameter change deserves explicit discussion in the main text. The failed matched tests do not establish equivalence either.

### 2. Moderate — the practical single-label conclusion is less secure than the controlled result

On GenSelect (§8), the observed changes of 0.5 and 0.6 pp are small point estimates, but sign disagreement across three seeds does not establish a small underlying effect. I could not find intervals or individual-fit results for this particular comparison in Appendix L.

Moreover, sampling a token from a uniformly selected passing solution need not change the recorded token. With more than two passing solutions, several may share the same outgoing branch. Thus the actual intervention strength is unclear. This is especially relevant given the paper's own prefix-tree analysis.

The fixed-target display reversal is interesting but tests a different intervention. Its primary criterion fails jointly across families (lines 1719–1723). The secondary released-order improvements are arithmetically consistent: Qwen's \((168-106)/1920=3.23\) pp and OLMo's \((210-194)/1920=0.83\) pp. Table 45 appropriately identifies the retrospective emphasis and nominal intervals. I would retain these results while avoiding an inference that the single-label effect has been demonstrated negligible.

### 3. Moderate-to-minor — reporting discrepancies and incomplete secondary evidence

Tables 40 and 44 do not straightforwardly reconcile. For APPS–Qwen, Table 44 gives \(C_{\rm Log}=76.6\) and \(C_{\rm Shared}=5.2\), implying attenuation of 71.4 pp and a majority contrast of 33.1 pp under Table 40's definitions, rather than 69.8 and 31.5. BIRD–OLMo similarly gives 35.7 rather than 34.9 pp attenuation. These differences exceed rounding. Taking absolute values before versus after averaging seeds could explain them; the estimand needs clarification.

Appendix K also asserts that the student experiments meet adjusted criteria on both accuracy and specified errors (lines 1628–1633), but Tables 42–43 principally report accuracies and random-control gaps. The student error contrasts and corresponding uncertainty should be available for inspection.

### 4. Minor — uncertainty and scope

Three paired seeds provide limited information about variability across training runs, irrespective of the number of bootstrap draws. The authors acknowledge this and report seed signs, which is helpful. I would particularly temper interpretation of borderline intervals and distinguish the conditional-on-fitted-policies intervals in §7 from those resampling fits elsewhere.

The observed behavior is predominantly selection rather than successful synthesis: Table 24 reports zero assisted successes when neither new proposer passes. Appendix H also finds similarly effective redirection under symmetric training on common exact-copy events. These observations strengthen the behavioral interpretation but limit broader claims concerning reasoning or correction of faulty advice.

## Questions for the authors and revision priorities

1. **Magnitude matching:** What were the individual FIRST and later-token effects, uncertainty intervals, and retained contrast magnitudes in the program experiments of Appendix L? Did either intervention retain a substantial effect at matched strength?
2. **Released lists:** How many training lists actually changed the supervised token under uniform drawing, and what were the paired intervals for the 0.5/0.6 pp results? Please distinguish these estimates from the deliberately installed earliest-versus-latest contrast.
3. **Aggregation:** Is Table 40 computing the mean of absolute per-fit contrasts rather than the absolute mean in Table 44? Please specify the order of operations.
4. **Secondary evidence:** Please report the student-specific error results and make the matched-strength experiment visible in the main discussion. These additions would be more informative than further model scaling.

## Limitations, ethics, and reproducibility

The limitations section is candid about reused development cohorts, tokenizer dependence, finite execution tests, potential benchmark exposure, and the distinction between solo success and knowledge during aided generation. The arithmetic results establish predictable numerical behavior, not necessarily faithful reasoning; Appendix K's operand-edit control is useful in this respect.

The ethical discussion appropriately identifies risks from incorrect generated programs and recommends isolation of untrusted execution. I see no major unresolved ethical issue.

Reproduction is aided by detailed training schedules, seeds, cohort definitions, grading procedures, and extensive absolute results. However, the anonymous supplement referenced on p. 11 and in Table 9 was not supplied for this review. I could not independently verify masks, proposal generation, per-example grades, dataset reconstruction, or bootstrap calculations. Releasing executable construction and analysis code, together with permitted identifiers, digests and anonymized cluster counts, would improve auditability without requiring publication of generated programs.

## Scores and recommendation

| Criterion | Score | Justification |
|---|---:|---|
| Soundness | **4/5** | Strongly identified central intervention and convincing controls; secondary reporting and magnitude-matching evidence remain incomplete. |
| Excitement | **4.5/5** | A memorable, technically clean observation with implications for supervision design and evaluation. |
| Overall | **4/5 — Conference** | The principal contribution is independently valuable and supported well enough for publication. |
| Confidence | **4/5** | High confidence in the mathematical and experimental assessment; less certainty about recent precedence and unavailable underlying artifacts. |
| Reproducibility | **3/5** | Substantial procedural detail, but exact reconstruction and independent verification remain difficult without the referenced materials. |

**Current recommendation:** Accept at conference level. The weaknesses do not overturn the main result.

**Potential after revision:** Stronger consideration would be warranted if the matched-strength results were fully documented, the practical claims better quantified, and the aggregation discrepancy resolved.

**Oral presentation potential:** High. The factorial reversal and heading intervention offer unusually clear demonstrations of a surprising phenomenon, and the contrast with the weaker natural-log results provides an intellectually honest conclusion.
