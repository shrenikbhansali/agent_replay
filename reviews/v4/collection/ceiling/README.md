# Reassessing Outstanding Paper potential before training

**30 December 2026 UTC** · [Recommended direction and pilot](../../../../PAPER_V4_SHORTCUT.md) · [v2.1 as reviewed](https://github.com/shrenikbhansali/agent_replay/blob/75043909fabfdb50a725d33956395335bda71b06/PAPER_V4_COLLECTION.md) · [Earlier reviews](../README.md)

**Claude prefers the new direction and declined to endorse the current design for Outstanding Paper.** Its willingness to advocate depends on an actual loss of previously demonstrated skill under plausible training conditions and on consequential mistakes when the writer sees both answers. No new scores, model runs or test outcomes.

| Question | Judgment |
|---|---|
| [Does v2.1 address the earlier reviews?](claude.md) | Many fixes hold. Its single testing sequence can prevent the mechanism from being tested after a deployment failure. Natural skew may be small. The direct tie intervention is deferred even though the title relies on it. |
| [Would testing recognition after the cue disappears raise the ceiling?](discussion/claude.md) | Yes, conditionally. A change in isolated ranking must carry through to separately generated, graded answers. A benefit only under perfect training cues has weak practical implications. |
| [How could we rule out ordinary shortcuts?](ALTERNATIVES.md) | Score answers from one solver in isolation and use crossed tasks where those same answers exchange correctness. Treat a best-of-two score computed from that ranking as a single measurement. |
| [Is the finding already known?](PRIOR_ART.md) | Post-training shortcuts, shuffled-context distillation and verified selection have precedents. Public pipeline behavior and novelty of the precise causal claim remain open. |

### What would change Claude's judgment?

Claude requested five results together. A predictive label should reproduce the harm while actual physical positions stay balanced. The shortcut-trained model should fall below its own base while balanced training preserves it. Verified errors should increase on unfamiliar generators outside both student families. The difference should matter at measured teacher skews. A public pipeline audit should show that post-acceptance balancing is not already routine.

The [new proposal](../../../../PAPER_V4_SHORTCUT.md) is ours. It includes a mirrored label control beyond Claude's 24 fits, for 30 proposed MATH fits. Claude has not reviewed that final change. The earlier Codex advice applies to the collection study. Codex has not independently reviewed this new proposal.

### Where our interpretation differs

- A first-versus-last difference of 1.52 points corresponds to **0.76 points above half** in the archived two-candidate sample. Mean exposure can vanish while repeatable conditional imbalances remain. Paired teacher views and independent banks are necessary before concluding that the cue is absent.
- A model can notice artificial edits using surface clues. Counterbalance which text passes and use ordinary unedited answers as the main measure. The measure is within-task paired ranking, distinct from a pooled AUC across unrelated questions.
- A no-fit screen cannot measure refit noise. Measure problem support and the unadapted student's competence there. Use independent development refits for variance before a future confirmation decision.
- The label test distinguishes explanations involving physical variety. Positive results still need evidence at natural **position** skews. An intervention on the numeric labels cannot establish natural prevalence.

### Review record

Both were new Claude Code sessions with Opus 5.5 High, a replacement reviewer system prompt, no tools and no inherited thread. The [first request](REQUEST.md) included both prior Claude memos, the evidence section of the earlier audit, the exact protocol, grid and checker at `75043909`. The [follow-up](discussion/REQUEST.md) included that assessment, our alternatives memo and the same protocol at `98cca047`. The [first manifest](manifest.json) and [second manifest](discussion/manifest.json) identify the source and response hashes. The [targeted literature check](PRIOR_ART.md) was conducted separately from Claude's assessment.
