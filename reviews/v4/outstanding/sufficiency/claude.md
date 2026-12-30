# Decision memo: Paper D under the proposed collection study

## Verdict on the full-success counterfactual: YES

I would personally argue for this paper, but only if the paper is reframed around the collection finding. My bar is personal, not an official criterion.

Under the scenario, the paper would do what my earlier memo set as the threshold, in a sharper form than I proposed:

- a natural-exposure effect on independent collections;
- a frozen, falsifiable prediction (the singles/ties separation) confirmed out of sample;
- a forecast that chooses a better policy than simple rules;
- a net error reduction per incoming problem against strong baselines.

Together with the controlled factorial and the restored exchange demonstration, the paper would both explain a channel and change how verified selection data are prepared. A standard audit of answers and grades cannot see that channel.

## 1. Strongest case against, and what the plan establishes

**The strongest case against my verdict.** The core mechanism may be ordinary selection bias followed by copying. An order-sensitive teacher succeeds more often when the correct answer is shown first. Keeping only accepted rows therefore teaches "first tends to be right." The fix, redrawing display after acceptance, sounds obvious once stated.

A second objection is coherence. The one-token story concerns ties, where two correct programs branch. The predicted mistake prevention comes from singles, which have no such branch. Reviewers could see two papers stapled together.

I still vote YES because "obvious once stated" is not "known in practice." The separation is non-obvious and counterintuitive. In the retrospective audit, redrawing ties removes most order sensitivity but gains 0.07 pp. Redrawing singles gains 1.34 pp. Redrawing both loses 0.40 pp. A forecast that picks the right rows is a real contribution. The factorial then plays a clear role: it shows that ties form a pure preference channel, which is exactly why fixing them does not prevent errors.

**What the plan establishes, by dimension:**

| Dimension | Established under the scenario | Not established |
|---|---|---|
| **Verification** | Acceptance filtering of an order-sensitive selector creates a signed position association (S₁ identifies half the acceptance difference). | That verification itself is the culprit. The deterministic verifier is innocent; the selector's order-dependent success plus retention is responsible. "Can verification teach the wrong lesson?" slightly overclaims. |
| **Learning** | Students fitted by whole-reply likelihood inherit a correctness-conditional position cue that drives held-out errors. Ties teach a choice that does not discriminate. | Anything beyond select-then-copy or select-then-execute. Only 6 of 5,742 FIRST comparisons lack exact copies, so the program evidence is copy-regime. Natural one-token localization stays weak, so the mechanism section must be presented as a controlled demonstration, not as the cause of the collection effect. |
| **Generality** | Math and code, several families, natural tie rates, LoRA plus a full fine-tuning check. | Pipelines without displayed candidates (ordinary single-sample rejection sampling), sampling-heavy deployment, and long-form repair. |

**Remaining gaps, by type:**

- *Scientific:* no gap blocks the award case. The scope limits above must be stated.
- *Presentation:* change the headline (see Q3), shrink the one-token material, and make the tie-versus-single logic the spine of the paper.
- *Related work:* check whether shuffling after acceptance or position debiasing is already routine in released aggregation and GenSelect-style pipelines, and position the work against judge position-bias studies.
- *Execution:* power is the main risk. The retrospective gain is about 1.3 pp against seed spreads of about ±5 pp. Contamination checks on reserved cohorts and the cost of extra grading are secondary.

## 2. Partial scenarios

**(a) Today's evidence plus editorial restoration: NO.** This is a strong oral. The natural primary test failed, the GenSelect one-label effects are null, the teaching result relies on a sensitivity-selected judge, and no full-workload benefit is shown.

**(b) Robust separation and a useful fixed intervention, but the forecast never beats the best simple rule: YES, narrowly.** The separation is itself a frozen, falsifiable prediction, which can substitute for a quantitative forecast. This holds only if two conditions are met:
- the winning simple rule is the non-obvious one ("redraw singles"), not "redraw everything";
- the plan's discrimination test shows that redrawing singles changes discrimination between passing and failing proposals, rather than mere willingness to follow proposals.

**(c) Forecast and practical gain succeed, but the separation fails: CONDITIONAL.** I would advocate if the forecast's advantage comes from the display-conditional exposure statistics, beating teacher pass rate, solver strength and pooled counts, and if it selects a policy with real regret reduction. If the winning policy is simply "redraw all displays" and the forecast only sizes it, I vote NO: the paper becomes a solid demonstration with an obvious recommendation.

**(d) Only the fallback theory succeeds, including genuine repair and computation: CONDITIONAL.** I would advocate only if all of the following hold:
- predictions are frozen and quantitative (curves and magnitudes, not signs);
- they are tested on unseen representations;
- they beat frequency, position and continuation-loss baselines;
- they correctly predict where the idealization fails.

This would be an understanding contribution rather than a practice contribution. Without repair and computation it would collapse to the elementary greedy-versus-mode calculation.

**Ingredients:**
- *Essential:* independent natural-exposure collections; net per-problem gain over the strongest applicable alternative, with regressions reported; teachers chosen by a declared rule.
- *Substitutable:* a confirmed prespecified separation and a forecast beating simple predictors (one of the two suffices); the fallback theory can replace the collection route only as a different, understanding-focused paper.
- *Excessive:* natural one-token localization, update-matched efficacy, more model sizes under artificial 2/0 weights, and homogenization claims.

## 3. Most serious way success could mislead us

**The risk.** The gain could depend on the teacher. If the singles gain scales with how position-sensitive the selector is, the result would describe weak or idiosyncratic judges rather than verified collection in general. This is the trap the retrospective audit already sits in.

**The control.** The plan already contains it, and I consider it sufficient:
- teachers chosen by a declared capability and cost rule;
- insensitive judges preserved;
- S₁ measured per collector before training;
- forecasts that must predict near-zero effects for low-S₁ collectors;
- a held-out teacher family.

Enforcing this as a dose relationship across collectors, frozen before student fits, is the decisive check.

**What would change my vote to NO.** For collectors chosen by the declared rule, the Singles-minus-Logged gain per incoming problem cannot be distinguished from the second-Logged-fit noise, and the effect appears only with sensitive judges.

**If the mechanism is ordinary selection followed by copying.** My verdict does not change, because the award case rests on the collection-level discovery, which survives that mechanism. What changes is the claim: drop any suggestion of general reasoning corruption, and scope the result to learners that select among displayed candidates.

**Headline: replace it.** "One Token…" names the supporting instrument, not the discovery. The authors' proposed title also points at the wrong culprit: the problem is not verification but *accepting* the choices of an order-sensitive selector. A title should name acceptance or selection.

**Discovery in one sentence.** When only a teacher's verified picks from displayed candidates are kept, the data record where the teacher happened to succeed; students learn that positional cue and make predictable mistakes, which redrawing the display on single-success rows, not on ties, prevents, as can be forecast from the collection log.
