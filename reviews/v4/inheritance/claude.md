# Direction review: Paper 1

## Bottom line

The controlled first-difference result is clean and worth publishing. The realistic-transfer extension failed its preregistered test. The new data point somewhere else: verified-selection SFT may teach copying at the expense of solving. That signal is post hoc and confounded with prompt format, so it must be gated cheaply before any campaign is built on it. I would not nominate the current evidence for an oral or an award.

## Best exact claim today

**Measured, controlled setting.** With every training string, answer, grade and token's total weight held fixed:

- Assigning credit by display position at the first token where two correct solutions diverge determines the *direction* of later errors on new problems. This holds on 456 of 957 problems in at least one paired fit.
- Moving the intervention one token later leaves two problems.
- In arithmetic, the induced error can be a predicted wrong number absent from the input, and it tracks operand edits.

**Measured, audit blindness.**

- Two answer-invariant MATH selection rules solve the same 779/1,300 lists, yet one changes passing text on 691 reversals and the other on none.
- A real teacher solves 709 vs 713 lists across orders but changes its text on 1,069. It takes the earlier item in both views in 555 of 572 passing exchanges.
- Answer and grade audits cannot see this.

**Measured, boundary.**

- Training students on aligned versus crossed histories built from that teacher's real choices did not meet the prespecified criterion in either domain. The estimates were I = 1.9–6.8 pp, with no adjusted lower bound positive in both students for any domain.
- The upper 95% limits (5.6–14.6 pp) do not exclude moderate effects. The honest statement is "not established," not "absent."

Taken together: **a dependence that can be installed by a single credit decision was not detectably transmitted at the strength a real collector supplies it, at this scale.** This is a defensible, useful, modest claim.

## Strongest competing explanation

The competitor is ordinary position bias learned through SFT copying: the student learns a "copy slot k" policy, then executes it. Several pieces of evidence support it:

- The paper itself concedes that select-by-position-then-execute explains the cross-model inheritance.
- The new copy/other decomposition (copy +4.3 to +7.4, other −0.6 to −3.3) is what mechanical copying would produce.
- The teacher's primacy is itself classic position bias.

The first-difference locus survives this competitor only in the designed contrast. That contrast is where the one-token-later control is strong. Nothing in the realistic data isolates a token. The "absent wrong number" is choosing a wrong expression and computing it correctly, which is copying a plan, not novel error. Present it that way.

**On originality:**

- Position bias in judges, deference to context and incidental signals in preference labels are all already cited.
- The novel part is the design: hold everything an auditor inspects fixed, vary only the input-to-target assignment, and predict the sign of downstream errors.
- Keep the contribution there. Do not claim a new kind of bias.

## Ranking

**1. B, narrowed and gated (replaces B as written).** It follows the only large new signals, though all of them are partly post hoc:

| Observation | Values |
|---|---|
| Qwen unaided MATH | 76.3 base → 43.2 aligned / 19.1 crossed |
| Recovery of problems with no passing proposal | falls from 1.69–4.17 to 0.13–1.04 pts after aligned training |
| Trained readers vs simple selection, MATH | numeric vote 297/384, ceiling 302 |
| Trained readers vs simple selection, TACO | execution 44% vs readers ~29–32% |

As written, B has five comparison arms plus an undefined "principled intervention." That is a campaign, not an experiment. The premise may also be a prompt artifact:

- OLMo shows almost no unaided drop.
- The Qwen aligned/crossed gap of 24 pp from an assignment-only change is suspicious and needs per-seed values.
- The unaided prompt differs from the assisted prompt.

Gate B first (below).

**2. A.** This is nearly writable now as a solid main-track or Findings paper titled "installable but not present." The proposed forecast of where corrective changes matter on fresh data rests on a transfer effect you have just failed to establish. I would drop the forecast ambition unless the GenSelect split pilot completes strongly, and even then it covers a selected stratum.

**3. C.** The draft already shows that position selection plus execution explains inheritance. Requiring predicted errors absent from the context on public tasks, under fixed strings, is expensive. The likely outcome is a rediscovery of position copying. Deprioritize it.

## The single decisive next experiment: re-evaluate the saved adapters, no new training

**Question.** Does verified-selection SFT reduce competence and fallback solving, or only change output format?

**Materials.**

- Base model plus all 24 saved adapters: two students × two domains × two arms × three seeds.
- Fresh problems from groups disjoint from all training and development use. Use about 700 per domain; do not touch final test sets.

**Conditions.** All conditions use one shared template.

1. **Empty-list unaided:** the assisted prompt with zero proposals.
2. **Instruction-only unaided:** the original unaided prompt.
3. **All-wrong advice:** four failing proposals whose answers differ from the key.
4. **One-good advice:** one passing proposal and three failing, with the good one's position balanced.
5. **Perturbed advice (content-sensitivity test):** a passing proposal with one operand edited so that its internally consistent result is wrong, and no other passing proposal.

**Grading.**

- Strict grading plus a lenient extractor.
- Separate counts for instruction echo, truncation and missing answer.

**Estimands.** Each is a paired adapter-minus-base difference, averaged over seeds.

- **E1, competence:** unaided accuracy under the empty-list template with lenient extraction.
- **E2, fallback:** accuracy under all-wrong advice, together with the rate of copying a wrong proposal.
- **E3, use of good advice:** one-good accuracy minus E1.
- **E4, content tracking:** the rate of reproducing the perturbed result.

**Baselines.**

- Base model.
- Numeric vote and public-test execution on the same lists.
- Each standalone proposal.

**Falsifier.** If E1 under the matched template with lenient extraction is within 3 pp of base, with the upper bound below 5 pp in both students, the competence-loss story is false. In that case it was formatting: drop B and write A.

**Go criterion.** E1 or E2 at least 5 pp worse, with the problem-by-seed bootstrap lower bound above zero, in both students and at least one domain, plus seed-consistent sign.

**Power.** Paired discordance is about 20%, so detecting 5 pp at α = .05 with 80% power needs roughly 630 items per contrast. Three seeds add between-seed variance, so plan for about 700 per domain and report seed-level values.

**Stop rule.**

- Prespecify everything above before decoding.
- Evaluate once and do not replenish.
- If the falsifier fires, stop B entirely.

**Cost.** Inference only. This is the cheapest high-information step available.

## What is needed beyond it, if B passes

1. **An intervention trial on new training data.** Run it in two families, at least two domains and at least five seeds, at matched compute. Arms:
   - aligned SFT (the status quo);
   - shuffle plus redraw;
   - no-advice rehearsal, i.e. mixing empty-list and all-wrong lists with independent-solve targets;
   - one concrete, pre-specified intervention.
2. **A joint primary endpoint.** Unaided competence must stay within a prespecified non-inferiority margin, and good-advice use or worst-order accuracy must improve.
3. **Head-to-head comparison against vote and execution.** At present readers lose to a numeric vote. A "better reader" claim needs settings where no verifier exists, or must show complementarity with verifiers.
4. **Positioning against prior work.** A clear contrast with known SFT forgetting and over-reliance literature, which you should verify yourselves.

## Oral and award potential

**Current evidence.**
- Oral: unlikely.
- Outstanding Paper: no. I would not nominate.

The controlled result is elegant, but:
- the headline mechanism is largely explainable as position copying;
- the remedy does not beat redraw;
- the realistic extension failed;
- the inheritance result reduces to select-then-execute.

**If the gate passes and the intervention trial succeeds broadly.**
- Oral: plausible.
- Outstanding: possible but not likely.

The award case would be that standard selection or aggregation SFT quietly erodes independent competence in ways answer audits miss, and that a cheap fix prevents it. Nomination would require size and breadth (multiple families and benchmarks), clean exclusion of the format explanation, and an advantage over simple rehearsal. If the fix is just rehearsal, it is a useful paper, not an award paper.

## Keep from the protected draft

- Figure 1 and the first-difference construction.
- The one-token-later control. This is your best specificity evidence.
- The absent-number section with operand edits, reframed as plan copying.
- The reduced-list control.
- The honest shared-versus-redraw negative.
- The "installable versus present" conclusion sentence.

**Revise:**
- Define 456/957 as problems versus 5,742 opportunities, in the abstract.
- Present the 3.2-point Qwen gain alongside OLMo's uncertainty and the new failed transfer test.
- Keep the inference-time route as a second, narrowly stated transmission channel.

## Handling every negative

**Teacher-student transfer failure.**
- Report it in the main text with all component accuracies, the adjusted bounds and the upper limits.
- Present the copy/other split as a surface decomposition, not a mechanism.
- Label the different-grade column as a prespecified diagnostic, not a test.

**Composition task.** Report it as missing its preregistered direction, with intervals. Remove any synthesis claim.

**Sole-pass screens.** Report them as stopped below the support minimum. There are no outcome claims to make.

**GenSelect split pilot.**
- Exclude it until complete.
- If included later, label it as a selected 139-case stratum, never a replication.
- Do not cite the 56.83 pp first contrast before the full comparison finishes.

**Earliest versus shortest rule.** Present it as an audit-blindness measurement with no student outcome.

**Unaided collapse.** Label it post hoc and prompt-confounded until the gate resolves it.

**Readers versus vote and execution.** Report it prominently. It bounds any practical claim.
