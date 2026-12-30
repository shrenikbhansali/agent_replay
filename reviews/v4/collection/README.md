# Does the collection experiment test the claim?

**30 December 2026 UTC** · [Current design](../../../PAPER_V4_COLLECTION.md) · [Grid](../../../prereg/v4_collection.json) · [Earlier hypothetical results](../outstanding/sufficiency/README.md)

## What changed after the first two reviews?

The [earlier discussion](../outstanding/sufficiency/README.md) asked whether an ideal set of findings would be exciting. Both advisers said yes. Here they reviewed the **actual protocol**, with its available evidence, treatments, fit counts and statistical assumptions. These are methods reviews. No new manuscript scores or student outcomes were obtained.

| Review of [v1, 9a7d1252](https://github.com/shrenikbhansali/agent_replay/blob/9a7d12524e35b59b7e8f5ce86b33999ae1919ba4/PAPER_V4_COLLECTION.md) | Pilot | Freeze confirmation | If the intended results hold |
|---|---|---|---|
| [Claude Opus 5.5 High](claude.md) | D0 yes, D1 conditional | No | Strong ACL paper. Would decline Outstanding advocacy. A small gain from shuffling could reflect routine shortcut removal. |
| [Codex GPT-6.3 Astra xhigh](codex.md) | D0 yes, D1 conditional | No | Strong ACL paper. Conditional advocacy if a useful prospective choice beats fixed alternatives and the reinstatement test succeeds. |

**The two counterexamples matter more than the difference of opinion.** Claude identified a student that learns to copy Phi-4 or prefer a finished response. Codex constructed a student whose content ranking never changes. Its first-slot bonus sometimes compensates for a wrong ranking. All four original contrasts can pass in that example. Averaging orders removes random display imbalance, but the Codex counterexample already uses fair orders.

In [v2, c50267f1](https://github.com/shrenikbhansali/agent_replay/blob/c50267f1b069b706379049c796548dde648192da/PAPER_V4_COLLECTION.md) we changed what counts as evidence.

- Compare order switches and accuracy on the same conflicts. Also count prevented mistakes and new errors over the full workload. Check actual changed display counts.
- Randomize which content gets each position while controlling the position counts. Test whether restoring the measured imbalance brings the errors back. Compare equally many changes to rows where the teacher did or did not need a particular order to select the correct proposal.
- Retest with different proposers, split by which solver passed and whether both replies were complete, and make an ordinary copy-only model compete. Test isolated pass ranking in both label orders before claiming better discrimination.
- Keep the four core policies and both student families across four teachers. Concentrate the eight control policies on Mistral and Gemma. Validate the all-grade selectors in development. Forecasts remain prospective but exploratory given just 12 development collections.
- Screen all splits for overlap before allocation. Require grading fixtures, storage estimates, joint power and coverage checks before the respective stages. Extra seeds cannot compensate for too few independent problems.

## What did the reviewers say after seeing v2?

Both [Claude](recheck/claude.md) and [Codex](recheck/codex.md) support **D0 now** and **D1 after the checks**. Both decline a confirmation freeze. Claude sees a credible main-conference study and remains skeptical of an exceptional contribution. Codex would consider advocacy if the randomized result generalizes to Gemma in both domains, the sensitivity–utility disagreement survives controls and the remedy beats affordable alternatives. Codex no longer considers an adaptive predictor indispensable.

The most revealing counterexample is Codex's hypothetical set of conflict accuracies. Logged training scores 60%, independent redraw 62%, restored counts 62% and exact balance 64%. Balance beats restoration, yet restoration loses nothing relative to independent redraw. All the practical benefit could come from interrupting the original content pairing. The direct comparison of independent redraw with restored counts is essential.

Claude identifies the converse risk. A position bonus can have a first-order effect on directional preference and a much smaller effect on mean utility across opposite orders. A weak accuracy contrast therefore cannot tell us that no position cue was learned. The comparison of order-dependent and robust rows alone confounds teacher difficulty with sensitivity.

### Decisions after review

These changes in [v2.1](../../../PAPER_V4_COLLECTION.md) are our decisions after the follow-ups. Neither reviewer evaluated this final amendment.

1. Couple the display assignments. Measure a directional change separately from accuracy. Require the direct redraw versus reinstatement contrast and publish the decomposition into count and content-pairing changes. Keep artificial dose and reflected tie tests separate from the natural effect.
2. Add 104 targeted development fits across three more Mistral banks for the key controls, reusing existing fits. This brings development to 512 fits if all phases proceed. The first pilot stays at 24 math fits then 24 code fits. Five banks and three seeds would imply 2,040 confirmation fits, subject to feasibility.
3. Validate a fixed sequence of scientific claims on simulations before locking. Keep separate adjusted intervals for individual claims. Treat a noisy repeat fit as a variance check. A single failure to reject a null would offer little validation.
4. Require measured storage and computation before choosing a confirmation grid. Checkpoint retention must work with the space available. The [grid checker](../../../jobs/v4_collection_plan.py) refuses its resource check while costs are unknown. Current free space does not establish capacity for the whole campaign.

**Outstanding question.** Can we demonstrate a practically important reversal on unfamiliar solvers and a held-out collector in a pipeline people use? Verify real collection conventions before claiming novelty. An ordinary copier can still yield an important result if changing verified supervision consistently prevents consequential errors. A directional change with no utility benefit supports a different, narrower finding.

## Review record

- [Initial role](ROLE.md), [request](REQUEST.md) and [manifest](manifest.json). Both fresh sessions received identical protocol, specification, checker, manuscript text, eight rendered pages and prior evidence checks. The earlier adviser assessments were withheld.
- [Follow-up role](recheck/ROLE.md), [request](recheck/REQUEST.md) and [manifest](recheck/manifest.json). Each fresh session saw its own earlier critique plus the same revised protocol, specification and checker. These were text-only. A whitespace-only line in Claude's follow-up was normalized. Both digests are retained.
- External tools were disabled in both rounds. Reviewer judgments about novelty and resource demand remain hypotheses. No external literature check or independent experimental reproduction was performed in this review.
