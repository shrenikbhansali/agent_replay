# Would the proposed results be enough for Outstanding Paper advocacy?

[Claude’s verdict](claude.md) · [Codex’s verdict](codex.md) · [Plan evaluated](https://github.com/shrenikbhansali/agent_replay/blob/3614e6fb/PAPER_V4_OUTSTANDING.md) · [Existing evidence](../README.md)

**Yes from both advisers under the full-success scenario.** Neither would advocate for an award today on the strength of the existing results and a better presentation alone. Claude’s yes requires rebuilding the paper around the collection finding. Both would replace the one-token headline if the collection study succeeds.

The proposed discovery is that **the examples that teach a model the strongest preference for a position can differ from the examples worth changing to prevent the most errors**. Even if only one candidate passes, an order-sensitive teacher can succeed more often when that candidate appears first. Retaining successful selections can therefore leave a positional cue in the demonstrations despite a fair initial shuffle. A correct, deterministic verifier can participate in this process. The study would concern learners trained on verified choices among displayed candidates.

## How much of the plan has to work?

| Result available to the paper | Claude | Codex |
|---|---|---|
| Current results plus the restored inference exchange and symmetric control | No. Strong oral prospect. | No. Strong demonstration, prospective evidence still missing. |
| The full collection study works, with independent collections, a replicated separation, a winning forecast and meaningful net error reductions | **Yes**, with the collection discovery as the headline. | **Yes.** |
| The separation replicates and a simple fixed intervention helps, but the forecast cannot beat it | Narrow yes if selectively reshuffling single-success rows wins and improves discrimination between passing and failing proposals. | Narrow yes. Recommend the simple rule and drop the forecasting claim. |
| Forecast and practical gain hold, but the separation fails | Conditional on display-specific information beating simpler predictors and improving which policy gets chosen. | Yes. Drop the separation claim. If only ties matter, attribute the effect to choice among valid targets. |
| Only the alternative theory works, including repair and computation | Conditional on frozen quantitative predictions on unseen representations, superior to simple predictors and accurate about where the theory breaks. | Yes for that full version as a different paper. |

For the collection paper, both would accept ordinary selection followed by copying as the mechanism. Neither requires superiority per unit of token update, natural one-token localization, complementary repair or a broad claim about reasoning. Restore the inference demonstration because it distinguishes acquiring a preference from redirecting an existing copy. Keep the one-token treatment as a controlled experiment. A single-success row has no second correct target. The one-token experiment on ties cannot explain the effect of filtering those rows on its own.

## What would reverse the two votes?

1. **Claude would withdraw support if the benefit depended on handpicked sensitive teachers.** Choose teachers by capability and cost before measuring positional effects. Include insensitive teachers and reserve an entire family. Freeze predicted gains, including near-zero predictions, from the signed exposure among single successes before student training. Check them against an independent repeat of ordinary training. The effect must survive variation across collections and fits.
2. **Codex would withdraw support for the causal story if generic reshuffling produced the same gains.** At a feasible common amount of display movement, change comparable rows while preserving the signed association within relevant groups. Compare which errors this control corrects and introduces with independent reshuffling. If it reproduces the gains while retaining the cue, the evidence no longer attributes the gains to removing that cue.

## Research decision

Prioritize these controls in the pilot. Preserve all four arms, including ties alone and singles alone. On independent math and code collections, predict **both** the change in order sensitivity and the net change in accuracy per incoming problem. Report corrections and regressions separately. Include fixed policies, strong alternatives and the extra grading cost for identifying single-success rows. Preserve a test of content discrimination even if the forecast loses. That leaves the strongest simple-rule version of the paper open.

The [earlier arithmetic results](../README.md) motivate the experiment. Shuffling ties gained 0.07 percentage points, singles gained 1.34 and both lost 0.40 on selected conflicts. The instruction mattered. These observations cannot set the expected workload gain or estimate the variance of independent replications. Estimate precision from new paired pilot runs. The public one-label confidence intervals include effects in both directions.

If confirmed, a working title is **Which Verified Examples Teach Position Bias, and Which Cost Accuracy?** This is Codex’s proposal. Claude’s concern about the title *Can Verification Teach the Wrong Lesson?* is well founded. The relevant mechanism is accepting an order-sensitive teacher’s choices. Check novelty against existing selection, position-bias and post-acceptance shuffling work before making a priority claim.

## What the advisers evaluated

On 29 December 2026 (ICE), we ran separate follow-ups with Claude Opus 5.5 High and Codex GPT-6.3 Astra xhigh. We gave each system the same [role](ROLE.md), [question](REQUEST.md), [reviewed manuscript](../../extensions/training/anonymous.pdf) in full text with eight main-page images, [research plan](https://github.com/shrenikbhansali/agent_replay/blob/3614e6fb/PAPER_V4_OUTSTANDING.md) and [retrospective audit](https://github.com/shrenikbhansali/agent_replay/blob/3614e6fb/reviews/v4/outstanding/README.md). Each received its own earlier strategy memo. The common plan summarizes both earlier perspectives. Neither saw the other's answer to this question. The [manifest](manifest.json) records the file hashes, inputs and saved responses.

We asked whether each would personally advocate for an ACL Outstanding Paper **if** the collection study delivered a surprising separation between position sensitivity and utility, prospective predictions and consequential full-workload gains over strong alternatives. We explicitly left the evidence on natural one-token remedies weak and assumed no new integration result. The other scenarios remove parts of the success or substitute the alternate theory.

These are informed, hypothetical judgments from the two reviewer systems. The [blind first-read ratings](../../VERSIONS.md) remain unchanged. No new model training or confirmatory results enter this round.
