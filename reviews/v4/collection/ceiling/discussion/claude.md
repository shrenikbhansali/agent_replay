# Decision memo: shortcut-dose lead versus v2.1 (design only, no outcomes)

## Verdict

**I favor this direction over v2.1 as the lead, but I would not yet advocate it for an exceptional award.** It asks a learning question with position-free outcomes, which v2.1 could not do. As specified, however, a success would establish less than it appears to. Three gaps remain.

1. **The deployment criterion is close to tautological.** In ALTERNATIVES, the deployed best-of-two decision is the argmax of the same isolated score you use to measure ranking. Your own identity says the workload gain equals the conflict fraction times the conditional gain. So any ranking change "changes a deployed decision" by construction. Deploying a co-display-trained writer as an isolated scorer is also a pipeline no one runs, and V is its natural competitor. **Fix:** treat isolated ranking as the mechanism measure. Make the deployment outcome the trained interface itself: co-displayed writing, order-averaged, on the same same-solver conflicts. Require item-level concordance between the isolated ranking loss and co-displayed C loss.

2. **The 0% and 100% endpoints are far from nature.** A perfectly predictive slot on singles makes content unnecessary for the loss on those rows. That harm follows from a well-known class of shortcut-learning results, so it would not be surprising. If natural teachers sit near the GenSelect-like excess of about 1.5 points (an assumption until D0), the endpoints say little about real pipelines. Novelty must come from either:
   - harm at teacher-calibrated doses, or
   - a clean loss below the base model.

3. **"Loss of prior ability" is not yet specific.** Any writer fine-tune may degrade an off-task binary probe. **Fix:** register the conjunction "endpoint below base **and** 50% arm not below base", within pre-set noise bounds. This requires base isolated ranking on same-solver pairs to sit clearly above chance. For 7–8B students on one-generator APPS pairs, that is unverified and possibly near floor.

## Strongest remaining false positive

**Position variety and interface drift masquerading as crowding-out.** The endpoint arms differ from the 50% arm in two ways besides cue predictiveness:
- they have less display variety, so the 50% arm gets a mild augmentation benefit;
- they train a fixed "copy candidate k" habit, which can distort the label-token distribution on the isolated probe and compress or noise the margin.

Either mechanism lowers isolated ranking without any change in content sensitivity. Three seeds per cell, with the endpoints pooled from six fits against three at 50%, make a spurious monotone pattern across three doses easy to obtain.

**Fix:**
- Promote the conditional-predictiveness control from supplementary to the **primary causal contrast**.
- Treat the dose arms as descriptive.
- Add a calibration check: a margin-scale test on the probe (for example, a fixed set of trivially wrong or truncated candidates) to separate compression from reordering.
- Report rank-based and margin-based ranking measures separately.

## A cleaner control

Your tag design is valid, but it adds a foreign token and needs the model to learn a tag×position interaction in one LoRA epoch. If the student fails to learn the rule, the control is uninformative, not a null. **I would use the candidate labels already in the interface instead:**

- **Both arms:** the physical slot is balanced 50/50 within strata.
- **Predictive arm:** the passer always carries label "A", whichever slot it occupies.
- **Neutral arm:** labels are assigned at random.

This holds the global slot marginal, display variety and token inventory fixed, and varies only cue predictiveness. Your teacher audit already crosses physical order with label assignment, so the infrastructure exists. Isolated evaluation shows no labels.

**Rule-learning check:** on co-displayed development items, swap labels and test whether adoption follows the label.

**Predictions:**
- If the crowding hypothesis is true, the predictive arm is harmed about as much as the endpoints.
- If augmentation explains the endpoint result, the predictive arm looks like the neutral arm and only the endpoints are harmed.

Keep your tag version as a robustness check if budget allows.

## Minimal decisive pilot

**D0 (no fits).** Measure:
- natural conditional skew and paired acceptance;
- same-solver one-pass conflict yield per domain;
- base isolated ranking with a confidence interval, plus label-reversal agreement.

Natural skew should gate **relevance claims**, not the artificial pilot. The pilot itself is gated by headroom and pair yield.

**P1 (24 fits).**
- **Domain:** math only, because the grader is validated.
- **Teacher and students:** Mistral, both students, three seeds.
- **Arms:** 0%, 50%, 100%, and the label-predictive arm at 50% slot.
- **Outcomes:**
  - isolated same-solver ranking relative to base;
  - order-averaged co-displayed C on the same pairs;
  - the rule-learning check;
  - the margin-scale check;
  - crossed H on development items, as secondary.
- **Before reading outcomes:** fix the smallest worthwhile ranking difference from D0 seed and refit noise.

Code and the 30%/70% doses follow only if P1 passes.

## Where I would stop

- **Before P1:** stop if base isolated ranking is near chance, or if same-solver conflicts are too few to resolve your registered difference.
- **After P1, stop the lead if any of these holds:**
  - the endpoints are not below the 50% arm beyond refit spread;
  - the label-predictive arm learns the rule but matches the neutral arm, which points to augmentation or drift;
  - isolated harm does not carry over to co-displayed C, which points to probe drift with no decision consequence.
- **After calibrated doses:** stop the lead if harm disappears at doses matching measured teacher skews. The honest paper is then: "perfect shortcuts crowd out content learning; natural verified collection is below the harmful range." That is publishable, not exceptional.

## Would success suffice for my advocacy?

Only with all of the following:
- the predictive-label arm reproduces the endpoint harm;
- the endpoints fall below base while the 50% arm does not;
- the harm appears in co-displayed, order-averaged accuracy on unseen generators outside both student families;
- it is non-negligible at teacher-calibrated doses;
- the public pipeline audit shows that post-acceptance balancing is not already routine.

## Keep the claims separate

- Run S vs L, S vs J1, and S vs B (charged for grading) as a separately α-controlled deployment family. Do not let either family gate the other.
- Zero-pass distraction stays a diagnostic.
- I cannot verify Ma et al. (arXiv:2611.28638) or its overlap with this design. Treat novelty as open until you have read it closely and completed the audit.
