# Decision memo: recognition-1

## 1. Scientific importance and advocacy

**ACL oral: Yes, if the full stated criteria are met under valid analysis.** I would personally advocate for it. The compelling finding would not be that models learn positional shortcuts. It would be that changing the presentation of *identical verified supervision* can produce a measurable decline from pretraining-era competence under an isolated evaluation, and that ordinary collection can generate enough imbalance to cause independently graded downstream harm. That is a consequential result for how we construct and evaluate post-training data.

**Outstanding Paper: No, not on the stated criteria alone.** I would seriously consider nomination if the results established a particularly convincing connection between the observed collection process, impaired recognition and practical prevention. But the proposed confirmation can succeed without establishing that entire connection. The restricted interfaces, two student checkpoints, single optimization regime and uncertain correspondence to deployed pipelines also limit the breadth of the conclusion.

The novelty is in the conjunction. AIMO-2 supplies a precedent for verified teacher selection; generative selection work already studies correctness across candidate groups; Exchangeable Self-Distillation makes training-time shuffling familiar; the cited shortcut studies make artificial correlation experiments insufficiently distinctive. The packet does not establish priority for the narrower finding of **below-base, cue-free discrimination loss from presentation-only changes to verified supervision**. That overlap needs a more systematic literature comparison before making a priority claim.

**My minimum oral result:** one domain with independent confirmation, both student families, a held-out collector and convincing generator transfer; a material isolated-ranking loss relative to both base and balanced training at measured exposure; and an independently graded, full-workload consequence preventable by changing presentation. The proposed 2.5-point ranking and 0.5-point workload magnitudes are defensible starting thresholds. I would not require S to beat B, both artificial cue families to succeed, or evidence of internal erasure.

A robust two-domain extreme-intervention result without credible natural-strength consequences would be **solid main-conference work**, assuming the recognition measurement holds up. A copying-policy result alone would be materially less distinctive.

## 2. Should the campaign proceed?

**D0: Yes. P1: Yes conditionally, as a large-effect pilot. Confirmation: No commitment yet.** There is a plausible route to oral-worthy evidence, but considerably less assurance of a feasible confirmatory design than the detailed fit schedule suggests.

The fit arithmetic is correct: 30 paired fits plus four additional N fits, 34 for code, 288 for P2, hence 356 development fits. Confirmation ranges from 1,800 to 4,800 fits. The extra N seeds improve characterization of balanced retraining, not treatment replication.

D0 is worth doing precisely because eligible support, actual exposure and grader reliability are unknown. The historical 535/1,054 is only 0.76 percentage points above half among retained singles, not an estimate of directional exposure per incoming attempt. The cross-bank conditional-skew analysis is valuable. It should distinguish reproducible exposure from finite-sample count variation, and specify exactly what prevents one teacher from carrying the panel criterion.

Several numerical issues matter:

- **The feasibility floors are not precision guarantees.** At 10% binary paired discordance, an illustrative normal calculation allowing 2 pp seed SD averaged over three seeds requires approximately 79 effective observations for the 8-point ranking contrast and 124 for the 5-point writing contrast at the prescribed half-widths. Fifty problems per generator, completely overlapping with correlation 0.5, give roughly 67 effective observations. Actual fractional, repeated-view outcomes require simulation. And 128 eligible singles alone supply only 16 full updates; other retained rows must supply the rest.
- **One stress scenario is impossible:** 5% paired discordance cannot support an 8-point mean difference on bounded outcomes. Simulate admissible joint outcomes. Also, zero seed-mean noise does not establish that more fits cannot help if substantial problem-by-fit variation remains.
- **Preservation may be the binding gate.** At a true zero difference, a 90% lower bound clearing −3 pp needs a standard error below about 1.82 pp even for the expected estimate to pass. Five N fits cannot eliminate persistent problem uncertainty. P2's literal requirement that J0 be *within* one point of base would reject a genuine two-point improvement. That is a false stop, not sensible preservation.

Requiring both students, both mirrored means, individual directions, uptake and unnumbered losses is conservative but coherent for a deliberately exceptional P1 result. Failure does not refute a narrower natural-position effect. A weak manipulation, wide preservation interval or failed artificial label intervention is not evidence against that effect.

## 3. The strongest misleading success

**The entire headline conjunction could pass while the original collection schedule never impairs isolated recognition.**

Consider hypothetical ranking accuracies of 70% for base and J0, 65% for J1, and 71% for both L and S. Suppose full-workload accuracy is 62% for J0 and S and 61% for J1 and L. The principal numerical confirmation contrasts can succeed, alongside the required unnumbered and transfer findings. Yet the natural L-to-S remedy changes no isolated recognition whatsoever.

J1 is a valuable randomized counterfactual, but it reinstates counts while destroying the original content-position pairing. A count effect under reassigned content need not describe what happened under L. Moreover, writing gains can arise from changed copying behavior while isolated scores deteriorate for a different reason.

**The decisive measurement is the direct L-versus-base and S-versus-L isolated-ranking comparison**, including the actual mixed-source workload conflicts used for writing, alongside J0/J1. Require this evidence to claim that the original collection process damages recognition and that its remedy restores it. Otherwise report two distinct causal findings.

Cue removal, multiple prompts, both families, recovery probes and actual grades substantially strengthen the behavioral result. They do not identify mediation. Unnumbered displays retain slots; isolated scores can exploit length, completeness or formatting; weak probes cannot establish destroyed knowledge. A bounded claim about diminished elicited discrimination needs no erasure argument.

## 4. Three changes, in priority order

**1. Before D0 — amend the decision rules and precision simulation.** Replace two-sided P2 preservation with directional noninferiority, remove impossible discordance scenarios, and distinguish inadequate uptake, inadequate precision and evidence excluding a meaningful loss. Establish actual enrollment and cluster ceilings before authorizing fits. If reproducible exposure is negligible, retain the controlled pilot only on its own scientific merits.

**2. Before P1 — lock the counterfactual and recognition audit.** Verify rendered inputs, target tokens, clipping, candidate identities, optimizer pairing and grade invariance across interventions. Prespecify the direct natural-schedule comparisons above and a recognition sensitivity analysis on complete, format-comparable candidates, preferably including independently validated minimal correctness changes. If the effect disappears under these checks, pivot to formatting or elicitation. If only writing and copying change, pursue choice policy rather than impaired recognition.

**3. Before confirmation — require demonstrated joint power and affordability.** The one-sided 0.0125 conjunction framework is defensible; independence between claim families is unnecessary. But clearing the −1 pp preservation margin with 80% marginal power at true equality already requires approximately 0.32 pp standard error under an optimistic normal approximation. At 10% persistent binary discordance that corresponds to roughly 9,500 independent paired observations. Averaging can help; shared problems and base predictions limit it. Five or eight banks also leave little information about bank variance. Validate the actual crossed dependence structure, partial nulls and joint power, and measure decoding, grading, probe and storage costs. The current cost fields establish none of this.

**Bottom line:** start D0. If fresh P2 banks show no resolvable realistic harm, or J1 retains essentially all of S's benefit, pivot away from the natural-count explanation. Thousands more fits would not rescue an unsupported mechanism or make an artificial extreme representative of practice.
