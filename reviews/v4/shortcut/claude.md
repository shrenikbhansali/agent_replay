# Decision memo: PAPER_V4_SHORTCUT, D0 screen and 30-fit math pilot

**Basis.** I relied only on the packet. I could not verify the linked files, the prior-art claims, the checkpoints or any counts. Every number below is either a reported exploratory observation or arithmetic I label as conditional. No new outcomes exist.

## 1. Verdicts

- **Feasibility screen (D0): go, but narrowed.** It is the cheapest way to learn the two facts the whole bet depends on:
  - whether the base students rank same-generator conflicts clearly above chance;
  - whether a realistic teacher creates a single-success exposure per incoming problem that replicates across banks.

  The public-pipeline replay and the three-teacher audit can run in parallel. They should not block the pilot.
- **Math pilot (P1): conditional go, not as written.** The design is sound: five arms, paired targets and mirrored label and position controls. The continuation rule is not. "Intended change," "uptake," "wide uncertainty" and the "locked tolerance" have no numbers. A conjunction of four unquantified conditions over 30 fits will produce an argument, not a decision.
- **Confirmation: do not commit now.** Natural relevance is unsupported. The only measured public signal is 535/1,054 single-success lists with the passer first (50.76%), and rejected attempts are unobserved. P1 tests 100% cue strength.
- **Ceiling.** Suppose shortcut arms fall below base at endpoint strengths only. That is a solid main-track mechanism paper, and it is close to existing spurious-correlation work, though I cannot verify that work's details. Outstanding territory requires more: a below-base loss at measured collector cue strengths, replicated across banks and both domains, that survives a recoverability test.

**Would I advocate for Outstanding if every proposed outcome held?** Yes, including the natural-strength figure. "Verified correct demonstrations erode prior recognition" is a broadly consequential, counterintuitive claim. Evidence of that form is sufficient in principle, given the fix in §2. It is implausible here, for two reasons. The observed natural single-success skew is about 0.76 pp. The prior positive redraw result (+1.34 pp) was chosen post hoc and reversed sign on answer-only prompts (−0.03, −1.75, −0.57 pp).

**What would change my decision:**
- *Upward:* D0 shows a teacher-induced single-success exposure that replicates in sign and magnitude across two independent banks, combined with a base isolated-ranking lower bound clearly above chance.
- *Downward:*
  - The base students' isolated ranking is indistinguishable from chance. This kills the loss claim before any fitting.
  - P1 shortcut arms rank below N but match base. That is foregone learning, and the ceiling drops.

## 2. Strongest positive-looking result with a mundane explanation

The tempting result: **F/Lst and I1/I2 writers make more errors than N and base on crossed displays, and per-cluster writing losses are concordant with isolated-ranking losses beyond the permutation reference.** This would read as "lost recognition with a task cost." Each part has an ordinary explanation.

**The writing deficit follows from uptake alone.**
- Prior writers reproduced a proposal exactly in 5,431 of 5,742 opportunities, so "writing" is effectively choosing a slot.
- A writer trained to copy a slot scores exactly half credit on conflicts when displays are crossed.
- Therefore, if base or N choose by content at all, a shortcut arm's deficit is guaranteed by successful shortcut learning. That is the authors' own first row (choice policy), not lost discrimination.
- The proposed concordance statistic uses "fraction correct across displays." That metric mixes slot policy with content sensitivity.

**Concordance inherits a ceiling structure.**
- Only clusters that base gets right can lose credit on either outcome.
- The permutation preserves base difficulty, which helps.
- But the noise reference comes from three N seeds, which gives three pairwise comparisons.

**The isolated loss can be a readout artifact.**
- A monotone rescaling cannot reverse a ranking. It can, however, compress margins into exact ties under BF16 scoring, and ties earn 0.5.
- Shortcut and balanced arms also differ in per-token loss trajectories, and so plausibly in update norms. "N is noninferior" therefore does not fully control generic adapter drift.

**Losing versus failing to gain.** The plan handles this distinction correctly. It is still the likeliest landing spot.

**Arm checks.**
- The counterbalancing is correct as specified. N uses each position-label combination once per group of four. F/Lst preserve N's label sequence. I1/I2 preserve N's physical order.
- Averaging F with Lst can hide asymmetry against any pre-existing slot preference in base, so report the arms separately.
- Ties are held fixed, yet ties carried the larger public skew (+0.286 versus +0.057 under uniform choice). Report the Mistral bank's tie exposure.

**Decisive test.**
- Fit a regularized linear probe on frozen hidden states for each arm. Train it on calibration-split candidates' pass labels and evaluate it on held-out evaluation pairs.
- If pass information remains decodable at base levels while verbalized isolated ranking drops, the effect is changed elicitation, not lost recognition.
- In that case the headline must say so.
- Alongside it, rescore the isolated probe at FP32 and report the exact-tie rate per arm.

**Challenge to the preferred interpretation.** "Worse at recognizing a correct answer" is a representational claim. The plan measures only prompted outputs.

## 3. Can the pilot answer its question?

**Missing, and none of it can be imputed:**
- Eligible dev MATH items after filters.
- Granite and Phi pass rates, and therefore conflict yield.
- Mistral acceptance rate.
- Accepted singles per arm, and so the number of optimizer updates (eight rows per update, one epoch).
- The smallest useful loss.
- The noninferiority margin.
- The uptake threshold.
- Refit variance on *this* interface. Earlier refits used different tasks.

**Hard upper bounds from the packet:**
- At most 1,024 development training stems.
- 480 evaluation problems.
- One-pass yield per generator is at most 2p(1−p) ≤ 50%, so at most 240 conflicts per generator, clustered within 480 problems.

**Conditional illustration, not a planning assumption.** Assume about 200 conflicts and 15% of items changing between arms. The paired SE is then roughly √(0.15/200) ≈ 2.7 pp before any seed variance is added. With three seeds, a refit-variance estimate has two degrees of freedom. Under these assumptions the pilot can resolve only large effects, on the order of 10 pp on conflicts. The authors' own arithmetic says a 0.5 pp workload effect at 20% conflicts needs 2.5 pp on conflicts. That is far below what this pilot can see.

The training-side unknown matters just as much. A few hundred singles may be too few for LoRA uptake. The plan correctly calls a failed label control uninformative. That outcome would still consume the pilot.

**Grading.** Exact rational checking of final values is adequate for math. Note that a pass certifies the final value, not the reasoning. The APPS standard-input path is not validated yet, so APPS correctly waits.

**Resolve before the pilot:**
- D0 counts and the base headroom bound.
- Training-set size and composition per arm.
- Numeric thresholds for loss, the noninferiority margin, uptake and precision.
- A redefined writing metric (change 1).
- Tie and precision handling in the probe.
- The frozen-feature probe.

**Can wait for confirmation:**
- Gemma holdout and transfer.
- Crossed task variants and the content-scorer falsifier.
- The public-pipeline replay. This gates confirmation, not P1.
- L/S/T/B deployment arms.
- Inference-family splitting.

D0 and P1 share the same 480 evaluation items. That is acceptable for development but rules out reusing them for any claim.

## 4. Ranked changes

**1. Replace the writing link and add the recoverability test.**
- *Primary writing outcome:* content sensitivity at a fixed slot. This is the passer-adoption rate when the passer sits in the arm's disfavored slot, minus the failer-adoption rate in that same slot, computed per cluster.
- Run concordance on that quantity against the change in isolated ranking.
- Add the frozen-feature probe and FP32 tie check from §2.
- *Cut from the pilot:* the content scorer and crossed variants.
- *Stop rule:* if decodability is preserved while verbalized ranking falls, retire "recognition loss" and reframe as elicitation.

**2. Freeze numeric decision criteria before reading D0 outcomes, and buy refit variance.**
- Specify:
  - the minimum conflict-level loss;
  - the noninferiority margin for N against base;
  - uptake, defined as the cue-following rate against N, with a threshold;
  - the required interval width.
- Add two extra N seeds per student (+4 fits) so refit noise is estimable.
- *Stop rule:* if D0 projects that the interval cannot exclude the minimum loss, do not fit.

**3. Make dose the gate to confirmation, not an afterthought.**
- After uptake is shown, add one intermediate schedule at the strongest *measured* replicated collector skew, with its mirror.
- *Stop rule:* if F/Lst/I effects vanish at that schedule, publish the controlled mechanism paper and do not run the 2,000-stem confirmation.

**Alternative bet.** I would not switch bets yet, because D0 settles the choice. If replicated natural exposure is near the public 0.76 pp, the realistic contribution is a well-controlled foregone-learning or mechanism paper aimed at the main track, not Outstanding. Resources would then be better spent there than on a natural-harm headline.
