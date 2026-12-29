# How Position Bias Survives Two Rounds of Verified Distillation

The paper claims that changing the option letters seen by an upstream judge can reverse a downstream student's preference for calculation order, even across two rounds of numerically verified supervision, and that independently reassigning positions after verification substantially attenuates this effect.

## Summary

The authors construct arithmetic tasks with two candidate calculations. An upstream judge chooses between successful calculations whose intermediate numerical results differ. A teacher learns to produce these results without seeing the option letters, then supplies verified demonstrations on different problems to a student from another model family.

The central experiment compares two judge letterings and two ways of displaying the teacher's demonstrations to the student. Additional experiments separate supervision from ties and single successes, hold teaching replies fixed across histories, construct pairwise-balanced display assignments, and investigate transfer to free explanations and public solution lists.

**I recommend conference acceptance.** The main finding is convincing within the deliberately constructed setting. The particularly valuable contribution is identifying how verification itself can leave position-dependent supervision among accepted examples, including when there is no choice between correct solutions. The paper is unusually careful about distinguishing its successful experiments from stronger predictions that failed.

## Strongest contributions

### 1. A well-controlled demonstration of behavioral transmission

The distinction between upstream option-identifier preference and downstream physical-position preference is important. Neither downstream model receives the original identifiers, and the final student's training problems differ from the first teacher's. The result is therefore more interesting than reproducing an ordinary multiple-choice bias.

The main contrast is also readily interpretable. From Table 10, for OLMo teaching Qwen on GSM8K,

\[
G_{\mathrm{AB}}=80.6-24.3=56.3,\qquad
G_{\mathrm{BA}}=41.7-68.6=-26.9,
\]

giving \(T=41.6\) points, as reported in Table 1. Independent reassignment gives gaps of approximately −0.7 and 4.6 points, hence \(T\approx-2.6\) using the underlying unrounded rates.

The specified-error endpoint makes a simple explanation based on general performance degradation considerably less plausible. Moreover, Table 11 shows comparable effects when requiring complete execution traces rather than just final values. The 232 versus 2 complete reversals out of 5,544 question–fit opportunities are particularly informative, although these are repeated observations and represent only about 4.2% of opportunities in the predicted direction.

### 2. The single-success result is substantive

**My most decisive independent check was reconstructing the selection imbalance from Table 9.** Across the paired attempts, AB accepts 1,667 first-position successes and 929 second-position successes, versus 1,154 and 1,542 under BA.

Because the same proposals and teacher display are used across histories, at least

\[
(1667-1154)+(1542-929)=1126
\]

of the 4,608 paired single-success attempts must have different acceptance decisions. This is a lower bound of 24.4%, before trimming. Thus the observed imbalance cannot be explained simply by having drawn slightly more questions of one orientation.

The surviving demonstrations supply a substantial observable training association. The hybrid interventions then establish that changing the placement of these demonstrations matters to the learner. From Table 3, the mean effects for Linked, redraw-ties, redraw-singles and Independent are approximately 28.5, 6.0, 20.3 and −0.6. These recover the reported allocation of 21.7 and 7.4 points.

### 3. Strong separation of explanations and honest negative results

The matched experiments (§5, Appendix B) address the alternative that different teaching content, rather than input–target pairing, explains everything. Holding reply collections fixed within updates is a particularly good control. Table 18 supports sufficiency of pairing on the selected population, without establishing its contribution in the original population.

The three-bit construction (§6, Appendix D) is mathematically elementary but useful. Under uniform pairwise distributions the joint law indeed has the stated single remaining degree of freedom, and \(S=\pm JL\) realizes its extremes. The authors correctly distinguish this training-data identity from any guarantee about learned behavior.

I also appreciate the explicit reporting of the failed stronger hybrid prediction, the failure of Fresh to lie between both sorted conditions in every comparison, and the weaker free-explanation results.

### 4. Novelty

From my knowledge of Zheng et al. (2024) on option-identifier bias and Liusie et al. (2024) on permutation debiasing, neither the existence of position shortcuts nor shuffling as a mitigation is itself novel. The contribution is the experimentally isolated relay through verified numerical demonstrations, especially the acceptance mechanism and the matched two-transition control. Relative to Magistrali et al. and Ma et al. as characterized in §8, the changing role of the intermediate learner and the dependence of the demonstrations on upstream ordering are meaningful distinctions. I cannot independently establish priority against the most recent cited work.

## Priority-ordered weaknesses

### 1. Moderate — The single-success intervention is not a complete causal decomposition of filtering

The association among accepted single successes is well established. The causal interpretation of the 7.4-point contribution deserves slightly more restraint.

Redrawing singles changes the display of *all* retained singles, including those retained under both histories with identical targets. Such common examples could affect how strongly the student learns from the differing tie examples. The measured \(V\) therefore includes possible moderation of other supervision, not exclusively transmission through history-dependent acceptance.

The paper already acknowledges interaction splitting and unequal exposure (§3, lines 228–232). This is not an algebraic error. Rather, the factorial allocation is an intervention-specific attribution, not an identified natural mediation effect. A particularly informative control would isolate the singles retained in only one history, keeping the common singles unchanged.

### 2. Moderate — The headline sensitivity measure is not the sensitivity of one deployed student

Taking absolute values before averaging across fits is an important improvement over averaging signed effects. I independently obtain approximately 28.47 and 4.37 from the rounded accuracy entries in Table 12.

Nevertheless, \(|T|\) remains an interaction **between two counterfactual training histories**. It can vanish when both students strongly favor the same position. This distinction matters especially given the motivation at lines 260–264 concerning collectors who train only one student.

Fortunately, Table 15 permits an additional calculation: the average within-student absolute placement gap, obtained from higher minus lower accuracy, falls from approximately 28.5 to 5.8 points. I would report this directly alongside the 4.4-point interaction.

The worse-placement result is legitimate but partly mechanical: the lower accuracy equals mean accuracy minus half the absolute placement gap. It does not establish that more individual questions are answered correctly under *both* orders. The existing grades should permit that stronger diagnostic.

### 3. Moderate — Limited independent training variation and adaptive scope

The crossed fit/question bootstrap in Appendix A appropriately preserves pairing. However, three fits yield only ten distinct fit-weight multisets. The 18 displayed fit-by-task results are not 18 independent training replications. For example, the second OLMo-to-Qwen fit has Independent residuals of −9.9, −8.3 and −9.6 across the three tasks (Table 12).

The large primary effects and consistent directions are persuasive despite this limitation. I place less weight on precise adjusted endpoints, especially the hybrid result resting at zero (Table 3). The follow-up selection of Mistral, reuse of the conflict bank and deliberate enrichment for distinguishable ties further limit population-level inference.

Appendix A and the limitations section disclose these issues well. The appropriate conclusion is a demonstrated failure mode, not an estimate of its prevalence or expected magnitude in ordinary distillation.

### 4. Minor — Two claims need tighter wording

- Lines 370–372 should specify **uniform** pairwise distributions. Arbitrary pairwise distributions can constrain \(E[JLS]\). The appendix proves the correct restricted statement.
- The phrase “least affected judge” (lines 415–417) is potentially misleading. Static inspection of `forecast_metrics.py` shows that low regret concerns the smallest *signed* effect, not the smallest magnitude. In `forecasts.json`, AB-only has its most negative coefficient for Gemma, but its smallest absolute coefficient for Phi. The scaled predictor also favors Phi by magnitude. The practical recommendation therefore depends on the objective.

## Questions and suggested revisions

1. **How many single-success examples are retained under both histories, AB only, BA only, or neither?** Report these paired counts by placement. Would redrawing only the history-specific survivors account for most of \(V\)?
2. **Does Independent improve per-question robustness?** Report the fraction correct under both displays, the fraction switching correctness, and the corresponding malformed-output rates. These would distinguish reduced aggregate dependence from cancellation across questions.
3. **How dependent is transmission on the explicit execution instruction?** The relay archives contain direct-answer and constructed one-operation evaluation panels. A compact descriptive summary of these already measured conditions would sharpen the boundary of the claim without requiring additional benchmarks.
4. **What exact procedure generated the original expression bank?** Please provide the solver prompt, executable expression grammar, verification code and deterministic sampling specification, including how the inherited second pool was selected.

The first two checks would most materially affect my interpretation of the mechanism and practical benefit.

## Reproducibility and supplemental code

I inspected the supplied source statically; I did not execute programs. The packet omits the numerical NPZ contents, so I could not verify checksums, regenerate bootstrap intervals, inspect individual assignments or independently reproduce the reported measurements.

The supplement nevertheless provides substantial value:

- `relay_check.py` and `channels.py` implement the stated contrast signs, paired resampling and factorial identities. The latter correctly computes nonlinear summaries within fits.
- `train_chain.py` implements the main intervention from supplied verified banks. Its filtering canonicalizes parsed rational sequences and rejects unfinished work. Display reassignment occurs before scheduling, so the common `Linked` argument passed to the scheduler is not itself a treatment error.
- `sequence_check.py` and `joint_metrics.py` provide meaningful checks of matched assignments and balanced display counts. The public-list reconstruction in `selection.zip` is especially detailed, with pinned inputs and training instructions.

With the original arrays, downstream statistical reanalysis appears feasible. End-to-end reproduction of the central arithmetic study is substantially less complete: the proposal banks, raw judgments and generations are withheld, and the workflow begins after proposal verification. Consequently, the original eligibility screen, execution correctness, tokenization and correspondence between recorded grades and generated outputs remain dependent on the authors' measurements. Appendix F accurately acknowledges much of this distinction.

## Limitations and ethical considerations

The most plausible behavioral explanation is straightforward: students learn to execute the proposal occupying a rewarded position. This is sufficient to explain the results and is consistent with the authors' stated interpretation. The study does not establish degradation of independent mathematical reasoning or an unobservable preference transmitted through otherwise unrelated numbers.

The limitations are candid. The ethical risks are modest, and the analysis has practical value for auditing synthetic supervision. Withholding benchmark text and generations is understandable, although releasing the missing verifier and construction code would improve auditability without necessitating redistribution of those materials.

## Scores and recommendation

| Dimension | Score | Justification |
|---|---:|---|
| Soundness | 4/5 | Strong interventions and complementary controls; some causal and inferential boundaries remain. |
| Excitement | 4/5 | Memorable demonstration that verified supervision can transmit a consequential shortcut through selection alone. |
| Overall | 4/5 | Conference-quality empirical contribution with a clear, actionable lesson. |
| Confidence | 4/5 | Main reasoning and substantial reported arithmetic are checkable; raw measurements and recent-work priority remain unverified. |
| Reproducibility | 3/5 | Strong downstream replay infrastructure, incomplete upstream reconstruction. |

**Current recommendation:** Accept at conference level.

**Potential after revision:** A stronger conference paper if the authors isolate history-specific acceptance effects, report individual-question robustness, and improve upstream auditability.

**Oral presentation potential:** High. The introductory example, the reversal across two generations, and the distinction between balanced display logs and biased surviving demonstrations form an unusually clear presentation narrative.