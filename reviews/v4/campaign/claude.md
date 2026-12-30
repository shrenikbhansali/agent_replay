# Decision memo: `recognition-1` (PAPER_V4_CAMPAIGN.md)

## 1. Verdicts on significance

**Oral, if every stated criterion is met: a qualified yes.** The claim would be that verified-correct distillation data can make a student worse at cue-free recognition and writing, at skews that real collectors produce. That claim is crisp and counterintuitive, and it matters for current reasoning-distillation practice. The design earns credibility through:

- byte-identical targets across arms;
- comparisons against the base model, not just a balanced arm;
- label removal;
- the J0/J1 decomposition, which separates count effects from content–position pairing.

The qualification concerns what "natural" means. As written, natural exposure comes from the project's own collectors, which choose by scoring index-token likelihood. Real pipelines use generative selection, often with reasoning (see the AIMO-2 and GenSelect-style entries in PRIOR_ART). The only public trace available is 535/1,054, which is 0.76 pp above half. If the skew that drives J1 is produced by this constrained interface rather than reproduced in a traced public pipeline, I would advocate main conference, not oral.

**Outstanding Paper: no.** The setting is narrow:

- 7–8B students;
- one epoch of rank-16 LoRA on at most 1–2k stems;
- a two-candidate writer interface that is itself nonstandard;
- academic subsets.

The targeted effects are also small: 2.5 pp on recognition and 0.5 pp on the full workload. The remedy, reshuffling after acceptance, is close to familiar shuffling work (Ma et al.). Spurious-cue harm under post-training is established (arXiv 2505.05704). Novelty rests on two things: harm relative to base on a cue-free readout, and the claim of field exposure. Neither changes the field's conceptual picture enough for an award.

**Minimum pattern I would defend for an oral** (the remedy may fail, and B may win):

- the controlled cue lowers isolated R below base, not merely below N;
- it also lowers unnumbered writing;
- this holds in both students and both domains;
- it survives the second prompt and FP32 rescoring;
- a dose–response shows harm still resolvable at a skew documented in a traced public pipeline.

**Solid main conference only:**

- the extreme-cue result with no field support;
- harm only relative to N (the "foregone improvement" reading);
- harm that probes recover from the base-trained readout (an elicitation-only claim);
- a single domain;
- "natural" harm only under the project's own index-likelihood teachers.

**Below that:** uptake alone, or a W loss without an R loss. A slot copier scores 50% on conflicts by construction, so a W loss alone is uninformative.

## 2. Is the plan sound?

**Should D0 start? Yes.** It uses zero writer fits and settles the question everything else depends on: whether credible exposure exists. Enrollment, grading, isolation and the base readouts have to happen regardless.

**Is the 34-fit math pilot sound if its gates pass?** The manipulation and its controls are well built: paired seeds, hash equality, mirrored arms, and a separate N-noise estimate. The gates have four defects.

1. **Point thresholds equal the powered effect.** The precision gate sizes for an 8 pp ranking contrast, but the screen then requires a *point* loss of at least 8 pp. If the true effect is exactly 8, each such condition passes about half the time. The screen conjoins roughly a dozen correlated point and lower-bound conditions: two students × two cue families × {R vs base, R vs N, W vs N, U vs N}, plus seed signs. A real target-sized effect would therefore probably be stopped. That is a false stop, not a conservative screen. The P2 point gates (2.5 pp, 0.5 pp) repeat the pattern.

2. **The P1 and P2 targets imply incompatible doses.** If harm scales roughly linearly with signed skew, the P2 effect is about P1 effect × (2s − 1), where s is the pass-first fraction among accepted singles.
   - With an 8 pp extreme effect, a 2.5 pp J1−J0 loss needs s ≥ 0.66.
   - At the public 50.76%, the predicted effect is about 0.12 pp.

   Unless D0 finds a panel-average skew near two-thirds, or a strongly nonlinear response, the P2 bridge is close to impossible. Spending 288 fits on it would be uninformative.

3. **Development intervals ignore fit variance.** The bootstrap resamples problems conditional on the fitted bank. Seed noise enters the precision simulation but not the interval, so the "positive lower bound" is anti-conservative with three seeds. The 2-of-3 sign rule only partly compensates.

4. **Two gate-logic errors.**
   - The base unnumbered-interface floor (≥55%) blocks all of P1, although U only matters for interpreting the label arms. That is a false stop. If U fails, drop the readout and keep the pilot.
   - P2 requires J0 "within 1 pp of base," which is two-sided. Confirmation requires only a one-sided lower bound above −1 pp. If balanced fine-tuning improves R by 2 pp, P2 fails while confirmation would pass. Pick one.

**Conservative screens that are appropriate:**

- base R lower bound above 58%, which OLMo may fail;
- the uptake requirement, correctly framed as manipulation failure rather than absence of harm;
- the FP32 and second-prompt robustness checks;
- the rule that a straddling interval is not called a null.

**What blocks a confirmation commitment:**

- Every confirmation cost field in the JSON is null, and `check_cost` correctly refuses.
- No skew has been measured.
- No public pipeline has been traced.
- The joint-power simulation has not been run. Requiring Gemma-alone replication at α = 0.0125, in both domains, at a few-pp effect may make ≥80% joint power unaffordable.
- At 1,800 fits plus generation and grading, the cost cannot be judged until D0 and P1 profiles exist.

**Minor issues.**
- *Naming collisions:* "R" means recognition but also "independent refit" in the source arm codes. "U" means the unnumbered readout but also the uniform arm.
- *Interface:* N's balanced labels put label 2 on the first slot in half the rows, which departs from the natural "first slot numbered 1" interface.
- *Bank seeding:* the C enumeration reuses bank number 1. Confirm that the draw hash includes phase and namespace.

**Can the plan produce the evidence I would need?** For the controlled claim, yes. For the field claim, probably not as written. The fix is cheap; see section 4.

## 3. The strongest misleading success

Suppose every gate passes:

- J1 < J0 by about 3 pp on R in both domains, in both students, and with the held-out Gemma collector;
- U shows the loss persists;
- probes do not recover;
- the workload loses 0.6 pp;
- S beats L.

This could still be a result about the project's selector, not about collection. All four collectors choose by the highest likelihood among legal index tokens. That interface is plausibly far more position-biased than generative selection with reasoning. Held-out Gemma shares the same interface, so its replication does not address this.

The listed safeguards do not close this gap:

- cue removal and recovery probes address *what* changed in the student;
- the two student families address generality across students;
- J1/J0 addresses *why* the schedule hurts;
- none addresses whether the exposure that drove J1 exists outside this pipeline.

A bounded behavioral claim needs no proof of internal erasure, and the probe rule correctly avoids requiring one.

**Decisive safeguard:** measure exposure under at least one traced public pipeline's actual selector and ordering, regenerating both accepted and rejected attempts. Then show harm against measured skew in a dose–response, with that pipeline's skew marked. Describe harm as "natural" only within the range that pipeline reproduces.

An implementation check belongs with this: verify in the traced trainer whether order survives to the loss. Many pipelines reshuffle per epoch, which would make the exposure moot.

## 4. Changes, in priority order

1. **Before D0 analysis is closed (and before P1): add a bridge-feasibility rule and dose arms.**
   - Trace the public pipeline and measure its skew alongside the three-teacher panel.
   - Add two intermediate-strength arms to P1: one at the D0 panel skew and one near 75%. This costs about 12 fits.
   - Pre-register the forecast P2 effect = P1 slope × (2s − 1).
   - If the forecast upper bound is below 1 pp, or the public skew lower bound is within about 2 pp of half, do not run P2 as a natural-harm test. Reframe it as a dose–response study, or skip it.

2. **Before P1: repair the gates.**
   - Use lower bounds against smaller margins: for example, a point loss of at least half the target plus a positive lower bound.
   - Report the simulated joint pass probability under the target alternative and under nulls.
   - Add fit-seed variance to the development intervals.
   - Decouple the U floor from the D0 → P1 gate.
   - Reconcile the two J0-versus-base rules.
   - Pre-declare how a 3–5 pp effect with a positive lower bound will be read. It is scientifically meaningful and should not be stopped.

3. **Before confirmation: confirm only what survived development.**
   - Supply the measured cost profile.
   - Run the joint-power simulation, including the Gemma-alone component.
   - Confirm the controlled-learning family alone if P2 is unresolved. The remedy family and the B/affordable-alternative comparisons should enter only if P2 showed a resolvable field effect.

**When to pivot:**

| Outcome | Action |
|---|---|
| D0 skew ≈ 0 under the traced pipeline | The field paper ends. A controlled mechanism paper remains. |
| P1 uptake passes but R vs base has an upper bound near −2 to 0, or only W moves | Harm is a choice policy, not recognition. Keep the existing submission rather than add fits. |
| Matched probes retain base ranking | Elicitation paper. |
| Math passes and APPS fails | Single-domain, main-conference scope. |
| A tight null on J1 − J0 in P2 | Publishable as a boundary ("realistic skews are harmless"), but further natural-strength fits would not strengthen it. |

**Recommendation:** start D0 now. Run P1 only after the gates are repaired and the dose arms are added. Treat the field claim as the experiment most likely to fail, and test it cheaply before committing roughly 2,000 fits.
