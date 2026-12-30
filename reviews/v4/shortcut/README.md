# Is the 30-fit shortcut study a credible Outstanding Paper bet?

**30 December 2026 UTC** · [Plan reviewed at e77d8a4b](https://github.com/shrenikbhansali/agent_replay/blob/e77d8a4b562afb21d82bdc023563f118c3167a3d/PAPER_V4_SHORTCUT.md) · [Claude](claude.md) · [Codex](codex.md) · [Precision and recovery checks](CHECKS.md)

**Both reviewers would advocate for the strongest result with additional evidence. Both think learning a simple shortcut is more likely.** Neither recommends committing to the large campaign. This is a judgment about the scientific opportunity, with no new results or manuscript ratings.

| Decision | Claude Opus 5.5 High | Codex GPT-6.3 Astra xhigh |
|---|---|---|
| Feasibility screen | Proceed. Establish whether the original students discriminate and the teacher produces a repeatable cue. | Proceed. Check independent problem support, candidate quality and the real collection process. |
| 30-fit MATH pilot | Conditional. Fix measurements and quantitative decision rules. Suggests four additional balanced fits. | Conditional. Retain the five arms and add a direct test of what happens when the cue disappears. |
| Confirmation | Hold. The observed natural evidence is weak. | Hold. Require an independent replication at measured strength first. |
| Decisive evidence for advocacy | A meaningful fall below base at realistic strengths in math and code, across collections, surviving alternative ways to recover the information. | Replicated below-base behavioral harm on realistic workloads, prevented by removing the association and restored by bringing it back. A claim of erased knowledge is unnecessary. |

## Why an apparently successful pilot could mislead

A student trained to copy the first proposal can score 50% on conflicts across opposite orders while retaining its earlier ability to distinguish good and bad solutions. Separately, fine-tuning can make its binary judgments noisier, or lower precision can turn small score differences into ties. Hard questions can show both changes. Even simultaneous errors on the same problems do not show that lost discrimination caused the writing errors.

Both reviewers accept the five-arm counterbalancing on complete groups. The mirrored label arms hold physical position variety fixed. They still reduce the number of joint position and label combinations. Measure actual cue uptake, supervised token exposure, tie prevalence, omitted groups and source correlations. Report both directions separately before averaging.

## My recommendation after reading both reviews

Keep the research question. The valuable finding would be that learning from verified examples impairs useful discrimination **even after removing the cue**, at strengths that occur in practice. Keep the 30 fits as a proposed large-effect screen. Prioritize the following changes before deciding whether to run it.

1. **Try to recover the behavior without retraining the writer.** For label-trained writers I1 and I2, compare ordinary numbered pairs with the identical answers separated by the same unnumbered delimiters, crossing order. Include the balanced N and unadapted writers in both interfaces. Measure how much of the N advantage disappears when numbers disappear. Check absolute performance too, since degrading N can close a gap. This removes labels only. For positional arms, also use [the counterbalanced logit diagnostic](CHECKS.md). Keep free generation as the task outcome. A full recovery weakens the common-loss account.
2. **Try to recover the information independently.** Check precision-sensitive ties using genuinely higher-precision scoring on a fixed subset. A later cast cannot restore rounded logits. Use Claude's suggested regularized readout on frozen states with calibration-only labels, held-out problems, matched capacity and a simple feature baseline. Compare a base-trained readout transferred to each arm with equally trained per-arm readouts. Recovery argues for changed access. Failure of a small probe cannot prove erasure. Keep the claim behavioral.
3. **Make scaling contingent on realistic exposure.** On independent banks compare logged content pairing, random assignment with the measured counts and random assignment with balanced counts. Hold selected answers and ties fixed. This separates effects of content pairing from effects of counts. Prioritize this over arbitrary 30% and 70% doses. Require same-generator, unfamiliar-generator and independently graded workload evidence before a broad claim. Keep recommendation of a deployment policy separate from the learning result.

### Decisions still open before any fit

- Set meaningful ranking and writing losses, an allowed balanced-arm decline smaller than those losses, minimum cue uptake, precision requirements and rules for both mirrored directions **before** reading relevant outcomes. These are unresolved design choices. Do not choose them to match observed differences.
- Check the [development sample arithmetic](CHECKS.md). An illustrative 20% conflict rate would give 192 pairs across two generators, with possibly fewer unique questions. A 2.5 pp difference is under five net wins on those pairs. A pilot null with wide intervals is inconclusive. Three seeds on one collection cannot establish collection-level replication. Claude's 240 conflicts per generator is an upper bound in expectation under independent, identically distributed draws per question.
- Keep 30 as the reviewed count. Claude's proposed two extra N seeds per student would bring it to 34. That would sharpen the estimate of balanced-arm variability only. If the main uncertainty is distinct problems or collections, spend the next increment there. No expansion has been authorized.
- A loss versus N with parity versus base supports missed improvement. A decline confined to binary judgments suggests a measurement problem. Recovery on unnumbered displays suggests a choice rule. A precise null at measured strength ends the proposed natural-harm headline, even if the artificial intervention works.

## Review record

[Reviewer role](ROLE.md) · [Identical request](REQUEST.md) · [Source and response hashes](manifest.json)

Two fresh, tool-disabled sessions received the same text. We omitted links to previous reviews, an earlier preference statement and the attribution of the extra six fits, preserving the five arms and 30-fit design. The packet included the diagnostic and nearby-work notes, selected data, collection and baseline sections from the older protocol, and historical evidence checks. The models did not see each other's reviews or the independent calculations in CHECKS.md. Neither assessed the edits proposed in this synthesis. Novelty and actual field exposure remain to be established.
