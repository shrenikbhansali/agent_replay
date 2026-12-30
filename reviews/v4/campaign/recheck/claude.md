# Decision memo: `recognition-2` (supersedes my `recognition-1` memo)

## 1. Significance

**Oral, if the strongest specified results hold: yes.** The strongest results would be:

- R loss relative to both base and N in two domains and two students.
- The loss persists after label removal, on the second prompt and under FP32.
- Matched probes do not restore base ranking.
- Gemma and held-out-generator replication succeed.
- A pinned public pipeline whose candidate order provably reaches the supervised tokens.
- Confirmed logged-L harm at a skew inside that traced range.

That is a counterintuitive, well-controlled finding that matters to current distillation practice. The revision closes the main gap that kept my previous yes qualified: an untraced, project-only definition of "natural."

**Outstanding Paper: no.** The award-level gap remains:

- 7–8B students, one epoch of rank-16 LoRA, at most 2k stems.
- A nonstandard two-candidate writer interface and academic subsets.
- Small target effects: 2.5 pp on recognition, 0.5 pp on workload.
- A remedy close to familiar shuffling work.
- No native end-to-end intervention on a released pipeline, which the plan itself rules out claiming.

A dose match to a reconstruction does not change how the field thinks about collection.

**Weakest outcome I would still support for an oral:**

- The confirmation Learning family passes in both domains and both students, with probe recovery reported.
- The project panel's measured skew lies inside the interval from a verified public reconstruction.
- The Consequences/remedy family may fail, and B may win.

**Main track only:**

- Controlled extreme-cue loss without field support.
- Field harm defined only by the project's index-likelihood selectors.
- A single domain.
- Loss relative to N only (the foregone-improvement reading).
- Probe-recovered access (an elicitation claim).

**Below main track:** uptake only, or a W loss without an R loss.

## 2. Readiness and soundness

**Resolved from my prior memo:**

- Point gates now sit at half the powered targets (4/8 pp, 2.5/5 pp, 1.25/2.5 pp).
- The full conjunction is simulated before fitting, with an 80% advancement requirement.
- Fit-seed variance is in the intervals, with a 4 pp stress test.
- The U floor is decoupled from the D0 → P1 gate.
- The J0 rule is one-sided in both P2 and confirmation.
- Dose arms and the 8·|2s−1| sensitivity scenario are added.
- Bank draws are namespaced by phase.
- Order identity is logged at the supervised tokens.
- Field claims stay closed without a reconstruction.
- A precise P2 null ends the corresponding claims.

**Partly resolved:** R and U still collide with the legacy arm codes. Confirmation cost fields are still null, which `check_cost` correctly refuses.

**Readiness:**

- **D0: ready.** It needs zero writer fits, and enrollment, grading and exposure measurement must happen regardless.
- **P1: ready once D0 gates and the simulation pass.** The gates are now coherent.
- **Confirmation: not ready, and correctly on hold.** There is no cost profile, no development estimates and no joint-power run.

**Achievability:**

- The controlled screen is plausible but seeks an "unusually large" effect.
- The natural branch is the long shot. At the only public figure (50.76%), the sensitivity scenario predicts about 0.12 pp.
- Confirmation requires at least 2.5 pp on base − L. That is reachable only if collectors are strongly skewed.
- So the conditions that make confirmation achievable are the same ones that would put project skew outside any public range. This tension is not yet ruled on.

**Linkage.** It holds as two separately confirmed families with direct contrasts (base − L, S − L, J0 − J1, S − J1) and no mediation claim. It does not hold as a chain, for two reasons:

1. Public exposure enters only through Dmeas in development. Confirmation tests L under project selectors.
2. Workload harm can be pure slot-policy rather than recognition loss. The paper must say so.

**Most consequential false positive:** confirmed logged-L harm labeled "naturally occurring" when the project panel's skew exceeds the traced public range.

- *Fix:* license "natural" in confirmation only if panel skew lies within the public-trace interval. Otherwise, add a confirmation schedule fixed at the public rate.

**Most consequential false stop or waste:**

- The Dose rule "upper bound below 1 pp" cannot fire when half-widths are near 6 pp.
- "Projected power in P2" is sized against 2.5 pp, not against the dose-forecast effect.
- Together, these let 288 fits proceed and end as *inconclusive*.
- *Fix:* power P2 at the forecast effect at measured panel skew (the Dose estimate, shrunk toward the sensitivity line). If projected advancement is below 80%, skip P2 and record the branch as untestable at feasible scale.

## 3. Decision today

**Start D0 now:** enrollment, grader and code-interface validation, banks 1–2, exposure measurement, and the public-pipeline reconstruction in parallel. Make two cheap pre-outcome amendments before the feasibility screen.

1. **Anchor the natural branch to measured exposure.**
   - Adopt the P2 power rule above.
   - Replace the unreachable Dose drop rule with a precision-projected one.
   - Add the confirmation "natural" licensing condition.
2. **Add an explicit "not testable" outcome class, with fixed contingencies.**
   - Specify in advance what happens if one student fails the 58% base-R floor: continue single-student under a bounded claim, or substitute under a dated amendment.
   - Specify the same for an unreconstructable trace or below-80% simulated power.

**Unsupported or infeasible, not negative:**

- Base R or U below floor.
- Uptake failure (a manipulation failure).
- An unreconstructable pipeline.
- Inadequate simulated power, or cost over limits.
- Intervals straddling the margins.

**True negatives:**

- A precise exclusion of the controlled loss.
- A tight, near-zero cross-bank skew product across the panel.
- A traced pipeline that shuffles before the loss, which is a real, publishable field finding.
- A precise P2 null on logged loss or its remedy.
- Matched probes preserving base ranking, which refutes erasure but supports an elicitation paper.
