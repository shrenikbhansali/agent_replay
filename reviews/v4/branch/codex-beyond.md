# One Token of Training Credit Can Decide When a Model Copies the Wrong Program

**Core claim:** Assigning training credit at the first divergence between two accepted solutions can determine which incorrect suggestion a model subsequently reproduces, even when supervision on every continuation position favors the opposite assignment.

## 1. Assessment after the new evidence

**I maintain my conference recommendation. I would prioritize a substantial scientific pivot over further refinements of the copying experiment.**

The paper has established something more interesting than ordinary position bias: a carefully isolated training intervention can produce predictable, opposing failures on previously unseen problems. Its strongest contribution is the experimental identification of that intervention, not the mathematical observation about branching prefixes.

The most decisive check remains reconstructing the factorial comparison from Table 7. For APPS–OLMo, the signed order gaps are:

| First-difference credit | Suffix favors first | Suffix favors last |
|---|---:|---:|
| First slot | +68.6 | +67.7 |
| Last slot | −52.7 | −68.6 |

Changing the first assignment at fixed suffix changes the gap by 121.3 or 136.3 percentage points. Changing the suffix at fixed first assignment changes it by 0.9 or 15.9 points, using rounded entries. This is stronger evidence than comparing the numbers of manipulated tokens. It requires no additive-effects assumption.

The updated evidence changes my assessment as follows:

- **Shared versus Log:** Four successful panels under the Appendix I criteria strengthen the practical result. The absence of reliable superiority over Draw limits the intervention's methodological contribution.
- **Actual GenSelect selections:** The approximately half-point estimates with inconsistent seed signs do not substantiate the proposed natural-training explanation. They are informative precisely because the imposed convention had much larger effects. I would report this result prominently.
- **Fixed complete-reply mode:** The new construction strengthens the distinction between local greedy decisions and complete-string preferences. It does not establish that models use the selected information in subsequent computation. The OLMo APPS exception also matters.

I cannot independently verify the new estimates, joint distributions or intervals from the supplied summaries. My recommendations below concern what would change my judgment, not results I assume will occur.

## 2. Strongest remaining objection

**Major for the ambitious interpretation; not fatal to the submitted claim.**

A writer can learn three operations:

1. Identify the historically favored proposal.
2. Emit its first distinguishing token.
3. Complete whichever supplied string now matches the generated prefix.

This account accommodates the main training result, the transfer experiment, much of the heading evidence and the inference exchange.

Indeed, Appendix H reports 6,629 successful grade exchanges among 6,703 unequal-grade pairs initially reproducing both proposals. Table 23 reports zero assisted success when neither new proposal passes. These are unusually revealing negative findings.

Equation 1 establishes where conditional target distributions can differ. Equation 2 identifies the loss contrast at fixed parameters. Neither establishes that this contrast dominates optimization, nor that the selected continuation participates in reasoning.

The two experiments below target different parts of that explanation.

---

## 3. Ranked experiment 1 — Can a convention determine a computation requiring information from both sources?

**Highest priority. This is the experiment I would lead with if successful.**

I would favor a new, controlled task over asking the existing program writers to repair unfamiliar intermediates. The latter introduces a substantial task-distribution change, making failure difficult to interpret.

### Design: two valid decompositions of one answer

Construct small executable arithmetic problems involving two independent records and a shared adjustment that must be applied exactly once.

For example:

| Record | Base amount | Proposed calculation including adjustment |
|---|---:|---|
| Cedar | 23 | `18 + 12` |
| Maple | 41 | `20 + 28` |

The shared adjustment is seven. Two valid computations are:

- Evaluate Cedar's proposal, obtaining 30, then add Maple's base: **71**.
- Evaluate Maple's proposal, obtaining 48, then add Cedar's base: **71**.

Generate varied short expressions rather than displaying their evaluated values. Randomize record identifiers, presentation order, numerical values and expression structure. Exclude examples containing the final answer as a supplied numeric token. Hold out combinations of expression structures and operands, while preserving the training interface.

Require an output containing a route identifier, evaluated intermediate and final total. The route identifier should be independent of display position.

Both accepted training trajectories have **exactly the same final answer**. Use the four-row matched design of §2, manipulating only credit at the route decision. Subsequently, both trajectories receive identical supervision across histories, including the final-answer tokens.

Include single-valid-route examples with identical treatment across histories. For example, changing Maple's expression to `20 + 25` makes that route yield 68 rather than 71. These examples teach the intended validity criterion and ensure that evaluation conflicts are not a novel task format.

The crucial feature is that neither record suffices. Even a perfectly selected proposal requires computation and information from the other record.

### Why this discriminates

| Hypothesis | Predicted held-out behavior |
|---|---|
| Literal proposal copier | Cannot systematically produce the required totals. |
| Positional pointer followed by independent problem solving | Route changes with training; final answers remain substantially invariant. |
| Positional pointer followed by genuine conditional execution | Route, intermediate and final answer change coherently; errors equal the particular incorrect computation implied by the chosen route. |
| Greedy-only routing artifact | Large greedy effect, much weaker or absent effect on marginalized final-answer probabilities. |

These are **conjectured predictions**, not consequences of the original results.

### The decisive controls

**Conditional competence.** Before interpreting free generation, force each route separately on clean held-out ties. Both trained histories must reliably evaluate either intermediate and combine it with the other record. Also test literal execution of supplied intermediates, including erroneous ones, in a matched audit condition taught identically to every arm. Otherwise, failure under a forced invalid route could reflect refusal to execute an obviously incorrect calculation rather than inability to compute.

**Necessary combination.** Generate counterfactual families rather than independent questions. In the example, force the Cedar route and independently:

- Change Cedar's expression so its result increases by three; the implied total must increase by three.
- Change Maple's base by five; the intermediate must remain unchanged and the total must increase by five.
- Change only Maple's unused proposal; neither computed quantity should change.

Repeat with roles reversed. Use the audit condition for counterfactual combinations outside the ordinary validity distribution. Score joint correctness across the family, not merely average accuracy.

This defeats an explanation based on extracting a substring from one selected source. A source selector followed by a genuine arithmetic executor remains possible—and would itself be an interesting positive result.

**Causal intervention.** On the same prompts and fitted writers, force the route and then independently overwrite the intermediate while keeping the route fixed. Test whether the final answer follows the substituted value plus the complementary operand. Compare against replaying the original intermediate and supplying an equivalent expression. Measure how much of the F/L difference remains after fixing both route and intermediate.

**Decoder control.** Use a small, explicitly specified answer space that permits summing the fitted model's complete trajectory probabilities, including termination, over routes and intermediate values. Report covered probability mass, unrestricted greedy accuracy and marginalized correct-answer probability. Matching the teacher's marginal distribution is insufficient.

### My proposed pass/fail boundary

I would prespecify the following substantive thresholds; these are reviewer judgments about meaningful effect sizes, not universal constants.

- At least **90% conditional execution accuracy** on clean held-out problems for both routes and both histories.
- At least **80% jointly correct counterfactual families** in the execution audit.
- In both model families, an adjusted lower bound above **10 pp** for the FIRST final-answer order contrast, and a positive lower bound for FIRST minus NEXT, with consistent paired-seed signs.
- A replicated positive contrast in marginalized correct-answer probability, with adequate trajectory coverage.
- Predicted incorrect numerical outcomes substantially more frequent than their mirrors, and a residual history contrast within a prespecified **±5 pp equivalence margin** after fixing route and intermediate.

Keep all variants of a base problem together during resampling. Report unconditional results alongside competence-conditioned diagnostics.

**The most informative failure** would be strong route switching, high execution competence, and essentially invariant final answers. That result would demonstrate that the learned preference controls presentation or trajectory selection without materially controlling the computation.

Conversely, successful counterfactual execution would establish a behavioral causal pathway from an incidental training convention through an intermediate to a non-copyable answer. It would not, by itself, establish that the convention changed the underlying arithmetic algorithm.

---

## 4. Ranked experiment 2 — Make the larger training signal lose

**Highest priority within the original paper's scientific framing.**

The existing NEXT control matches exposure well (Table 6), but does not match difficulty or gradient magnitude. LATER manipulates many positions, yet those positions may contribute little effective preference signal.

I would test whether ordinary scalar measures of training importance predict the outcome.

### Define the competing signals

At common model parameters, let \(L_0\) be the symmetric loss and define

\[
D_r=\frac{L_{r,F}-L_{r,L}}{2}
\]

for a manipulated position or set \(r\), using the actual optimizer-batch normalization.

Measure separately:

- Mean unweighted teacher-forced cross-entropy at the affected positions.
- Absolute weighted loss contribution.
- The norm of the **preference gradient** \(\|\nabla_\phi D_r\|\) on trainable adapter parameters, rather than the norm of the full training gradient.
- As a diagnostic, the corresponding update difference under a common AdamW optimizer state, including clipping.

The last distinction matters because Appendix B correctly notes that fixed-parameter gradient identities do not survive arbitrary optimizer trajectories.

### Matched intervention

For every eligible tie, identify a later position \(k>j\) where both answers continue and their target tokens differ. Select a difficult such position using a separate symmetric reference trajectory, without examining treatment outcomes.

Keep exactly the same prompts, target strings, teacher-forced prefixes, optimizer batches and number of manipulated positions. Restrict all compared arms to the same eligible ties; leave other examples symmetric.

Train the factorial objective

\[
L_{s,t}=L_0+s\alpha D_j+t\beta D_k,
\qquad s,t\in\{-1,+1\},
\]

with \(0<\alpha,\beta\leq1\). This corresponds to weights \(1\pm\alpha\) and \(1\pm\beta\), preserving the total weight of each answer token across displays.

Choose the scales on the common calibration trajectory so that the later preference gradient is appreciably larger—ideally at least twice the first-difference gradient—while retaining a meaningful first-difference signal. Freeze the schedule before evaluation. Verify the ordering during actual training at common checkpoints and report any failures of the intended match.

Lowering \(\alpha\) does not change raw token surprisal. If later positions cannot be matched on that quantity, say so: the experiment would challenge a gradient-size explanation, not every loss-location explanation.

### Fair negative control and falsifier

The negative control is **not** a random easy suffix token or randomly inconsistent slot labels. It is a high-loss, consistently assigned later position, on the same examples, with the stronger measured preference gradient. Include its isolated intervention and confirm that it actually changes the relevant teacher-forced conditional predictions.

**Conjecture:** A shared-choice account predicts that the behavioral order gap continues to follow \(s\), even when the conventional importance measures favor \(t\). A scalar gradient-magnitude account predicts attenuation or reversal as the later signal overtakes the first.

I would require the adjusted lower bound on the fixed-suffix first-assignment effect to exceed the absolute fixed-first suffix effect under verified gradient reversal. A replicated crossover tracking relative gradient magnitude would falsify the stronger claim of structural priority. Failure to achieve the intended measurement reversal would be inconclusive.

One important qualification: even success would not eliminate an explanation based on gradient **direction**, cross-example coherence or alignment with pretrained copying behavior. Equal norms are not equal optimization effects. This experiment tests a meaningful but deliberately limited alternative.

---

## 5. Revision priorities and stopping rule

The closest conceptual precedents I know are work on early-token safety alignment, critical-token interventions and branch-specific preference training (§8). I cannot independently verify priority against the recent 2026 references. The matched causal design remains distinctive.

My recommendations are:

1. Lead with the necessary-combination experiment if it clears the competence and causal criteria.
2. Otherwise retain the current copying paper, foregrounding the factorial comparison and independent transfer.
3. Report the natural-log null alongside the imposed-convention results. Do not present susceptibility as estimated prevalence.
4. Replace “109 conflicting continuation targets” with “109 continuation positions receiving the opposite assignment.” The distinction is technically important.

**Stop rule:** If a competent, matched-format combination task exhibits strong route switching but negligible downstream effects, and the gradient experiment tracks conventional signal magnitude, stop pursuing the broader reasoning thesis in this submission. The resulting boundary is scientifically useful. Another collection of copying benchmarks would not resolve it.

## 6. Reproducibility, limitations and ethics

Appendices A–I provide unusually detailed exposure counts, controls, grading qualifications and uncertainty procedures. Three seeds nevertheless give limited information about optimizer variability. The exact prompts, underlying records, masks and runnable checks remain unavailable for independent inspection.

The proposed synthetic computation experiment should be reproducible without releasing generated benchmark programs. Its generator, counterfactual families, oracle evaluator and masking checks would be particularly valuable artifacts.

The production-risk qualification on p. 7 is appropriate. The new results strengthen the reason to retain it: a deliberately imposed convention is not evidence that ordinary deployment pipelines commonly induce the same vulnerability.

## 7. Scores and recommendation

| Dimension | Current score | Justification |
|---|---:|---|
| Soundness | **4.5/5** | Strong causal comparison for copying behavior; broader mechanism unresolved. |
| Excitement | **4.5/5** | Memorable intervention and unusually consequential behavioral result. |
| Overall | **4/5** | Conference acceptance on the evidence currently available. |
| Confidence | **4/5** | Central reasoning and arithmetic are checkable; implementation and updates are unaudited. |
| Reproducibility | **3/5** | Detailed procedural specification, but important artifacts unavailable. |

**Oral advocacy:** Already credible. A successful gradient-reversal experiment would strengthen it, particularly if the conventional importance measures make the wrong prediction.

**Outstanding Paper advocacy:** I would seriously consider raising the overall recommendation to **5/5** if Experiment 1 demonstrated replicated, decoder-robust, counterfactually verified downstream computation despite identical final-answer supervision, especially alongside a successful Experiment 2.

The distinction is substantive. The current paper shows that training can determine **which supplied answer a model reproduces**. The ambitious result would show that a convention governing equally correct derivations determines **which information a model uses to construct a new answer that nobody supplied**. That is the result worth putting at genuine risk of failure.