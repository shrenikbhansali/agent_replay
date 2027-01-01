# Historical assessment of E

*Scope: the supplied first eight pages of each manuscript. I treat recurring experiments as shared evidence, not independent replications.*

**The earlier idea with the largest stakes for NLP is the transmission of an incidental preference through successive generations of fully verified demonstrations** (T07–T11). A judge can disappear, its labels can disappear, and every demonstrated calculation can pass, yet the original convention still predicts a later model’s mistakes. This matters directly for synthetic-data production and iterative distillation.

**T11 makes the strongest earlier case as written.** It organizes that discovery around an intelligible collection process, separates two transmission routes, tests an intervention and measures its cost. T03 is the strongest narrower competitor for experimental clarity. E offers a more ambitious account of conditional supervision than either, but sacrifices some of T11’s coherence and practical significance.

## What to recover from each manuscript

### Program and system studies

- **T01 — Can an evaluation log identify where to upgrade a solver?** Recover the missing interaction between application and position. On 1,594/2,802 matched OLMo SQL question–seed pairs, the same allocation gains 11.64 points under one history and loses 9.94 under another. Crucially, these are selected matches; the complete logs distinguish the readers. The sequential audit is useful but belongs to a separate systems paper (pp. 2–5).

- **T02 — Can training on correct answers determine when an otherwise successful writer copies a mistake?** Recover the six-response illustration and its precise denominators: 665 events among 2,255 SQL comparisons with two unaided successes, spanning 305 questions, versus zero mirrors. Also retain the uncomfortable finding that directly returning a preferred proposal beats the inferred ordering policy in five of six original comparisons (pp. 1, 3–5). The chronological upgrade experiment overlaps T01, not a second replication (T01, pp. 6–7; T02, p. 6).

- **B — Is credit at the first divergent token sufficient?** The opposed-continuation experiment is the centerpiece: 1,034 paired errors under first-token credit, 1,004 under opposition, two one token later, in the same 5,742 opportunities. Recover the explicit distinction between 456 distinct affected problems and repeated observations. The new-proposer test is especially valuable because it was specified before proposal generation (pp. 1–4).

- **T03 — Does the first decision dominate when continuation credit is independently varied?** This alternate B presentation improves the argument with the actual two-by-two comparison: holding later credit fixed, OLMo’s APPS order gap goes from +68.6 to −52.8 points. These are raw gaps, not the half-difference statistic. It also adds the symmetric-training decoding control and replaces B’s one-seed practical comparison with three paired seeds, without establishing superiority over whole-answer resampling (pp. 3–7; B, pp. 6–7).

- **D — Does the one-token account extend beyond copying and matter in released data?** This expansion of B retains T03’s factorial argument but brings numerical execution, checked transmission and public-list evidence into the main narrative. Recover the released-order baseline: reversal improves Qwen by 3.23 points, whereas OLMo gains an uncertain 0.83 and remains below its unadapted model. That distinction is more informative about utility than a reduction in position sensitivity alone (pp. 3–7).

### Numerical training and distillation studies

- **T04 — Can intermediate supervision affect an answer before any intermediate step is written?** The one-operation comparison is unusually discriminating: identical required answers, yet 28.8–77.5-point effects under WORK and at most 0.5 under DIRECT. Matched practice substantially attenuates this, particularly for Qwen. Recover both facts together. The initial draft-and-box transmission experiment is different: 818/6,624 accepted teaching replies contain the wrong draft result, so it does not demonstrate transmission through flawless calculations (pp. 3–7).

- **T05 — Can letters visible only to a judge affect an unlabeled student?** Recover MATCH and OTHER, which separate exchanging demonstrations across prompts from changing the demonstrations themselves. Mistral’s matched contribution is 9.7–21.5 points in the first fit; the second judge is considerably weaker. Do not privilege these initial estimates over the expanded comparison (pp. 2–4).

- **T06 — Does judge-mediated transfer survive repeated fits and stronger balance checks?** With three fits, Mistral passes all six total-effect comparisons but only four matched comparisons, insufficient for the stated two-datasets-per-student criterion. OLMo as judge passes none of the matched tests. Recover the explanation of how three jointly assigned variables can carry information despite perfect pairwise balance (pp. 3–5).

- **T07 — Can the original lettering matter two generations later?** This is the substantive narrative pivot. The final student’s independent shuffle reduces the six-panel mean absolute accuracy effect from 28.5 to 1.3 points when fits are averaged first. It does not improve mean conflict accuracy. The main experiment fixes replies within lettering; the separate, jointly screened experiment fixes them across letterings as well. Keep that distinction explicit (pp. 1–4).

- **T08 — Does the two-generation account survive stricter behavioral and collection tests?** Beyond T07, the anonymous version reports 232 complete predicted calculation reversals against two mirrors in 5,544 comparisons, becoming five against four after reshuffling. It also develops the balanced three-variable experiment and reports the completed full-list versus reduced-list comparison on 256 new problems. These are material additions, not just formatting changes (pp. 4–5, 7–8).

- **T09 — What exactly has the verified-distillation experiment established?** The corrected reading copy otherwise looks substantially identical to T08 in these pages. Prefer its narrower numerical-literal wording and its conclusion explicitly separating ties from single successes, where position-dependent acceptance can itself generate supervision (pp. 1–2, 8).

- **T10 — Can the same account support a predictive audit?** These pages look substantively identical to T09 apart from supporting-material references. The shared prospective four-judge forecast is worth retaining: accuracy-effect error of 2.58 points versus 4.47 for the common-rate alternative, calibrated on familiar students and questions. The extended record is not another experiment (pp. 2–6).

- **T11 — Which part of verified distillation actually carries the preference?** The strongest synthesis. Redrawing ties versus singles allocates 21.7 versus 7.4 points of the observed signed reduction, although the stronger joint prediction misses its criterion. It also corrects the interpretation of residual dependence: taking absolute values within fits gives 4.4 points after shuffling, not 1.3. Worse-placement accuracy rises from 31.9% to 42.9% while the better placement deteriorates. Recover this combination of mechanism, uncertainty and cost (pp. 3–6).

## Where E advances the argument

E wisely promotes the matched-heading construction from a late demonstration in B/D to the opening argument. It is a stronger example of underspecification than simply opposing first and last targets: even position-wise token marginals agree, while greedy behavior differs. The new conditional-odds experiment is the principal intellectual advance. Varying \(q\) at fixed association distinguishes the proposed account from a fixed association threshold or an unconditional early-choice rule. The six mean reversals are persuasive; the failed joint criterion and the 23.17-point discrepancy between matched-odds settings appropriately limit the claim to directional prediction (E, pp. 1–4).

The no-tie experiment is also a genuine advance over T11’s positional selection analysis. It introduces randomized **user advice**, establishes opposite selection directions for two teachers, and tests post-selection randomization with fixed verified calculations. The 13.25- and 14.06-point sensitivity contrasts are supported by changes in specific wrong results, complete traces and paraphrased advice. The approximately ten-point gains under misleading advice and corresponding losses under helpful advice make the evaluation consequence unusually clear (E, pp. 5–7).

What E loses is the demonstration that a convention can travel across model generations after its original cue disappears. T11 also tests both routes within one pipeline; E connects them through a general principle but changes domains, cues and interventions. I would recover a short account of that earlier transmission experiment at the transition to Section 5, rather than restore every numerical study.

## Strongest counterevidence and checks

**The strongest counterexample to attributing student deference to the filter is E’s own Remove condition.** Qwen’s sensitivity is actually higher after Remove than Keep (22.54 versus 19.23 points), and neither family’s Keep–Remove interval excludes zero. Redraw may actively suppress an existing tendency. The identified result is the effect of preserving versus randomizing the association, not the creation of reliance from scratch (E, pp. 6–7).

Likewise, do not generalize the program result into a universal first-token mechanism. Equalizing the first numerical disagreement leaves sensitivity differences of 46.16 and 32.21 points; matched-update comparisons do not establish privileged influence for the earlier token; and recorded public-list credit produces little measurable first-label effect (E, pp. 4–6; T09, pp. 6–7).

Three checks deserve priority in the full-paper session:

1. **E, p. 2:** Table 1 sums to **1,998 SQL and 108 APPS** four-flip events, not 1,764 and 90. The latter sum to 1,854, apparently the stricter twelve-exact-copy subset, as B and D make clearer (B, pp. 5–6; D, p. 6).
2. **T07 versus T08:** Reconcile the ostensibly three-fit numerical intervention tables, especially Qwen/GSM8K NEXT (−8.3 versus +2.7), and document the change from 231/2,510 to 705/7,530 one-operation events (T07, pp. 5–6; T08, pp. 6–7).
3. **E, p. 6:** Confirm the provenance of the 236-question operand-edit result. Its identical range in T09 (p. 6) appears to concern positional training, not Keep versus Redraw. Label it unmistakably as separate evidence.

My editorial recommendation is to retain E’s conditional-credit opening and reliability-dependent evaluation, while borrowing T11’s discipline about what travels, what is held fixed, and what an intervention actually improves.
