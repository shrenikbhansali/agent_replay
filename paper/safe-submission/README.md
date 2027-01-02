# Paper 1 · Current ACL submission choice

[Paper 1 revision history and reviews behind the choice of D](../../PAPER_1_REVISION_HISTORY.md)

[**One Token of Training Credit Can Decide When a Model Copies the Wrong Program**](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/paper/extensions/training.pdf) · [Anonymous review PDF](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/reviews/v4/extensions/training/anonymous.pdf)

**Draft D remains the pinned ACL submission candidate.** The authors reaffirmed this choice on 2 January 2027 UTC after the E+ review round. The manuscript is frozen and remains unsubmitted.

[Download all Paper 1 drafts and earlier manuscripts](https://github.com/shrenikbhansali/agent_replay/raw/refs/heads/acl-v4/paper/archives/paper-1-iterations.zip) · 1 January 2027 · 68 PDFs, 27.8 MB. Extract the ZIP and open `index.html` for a linked timeline. Folder `00-Pinned-D` contains both frozen PDFs. The archive includes earlier drafts recovered from Git, review renderings and ten additional working copies.

## When to replace draft D

Keep D unless a revised manuscript achieves either of these outcomes.

- **Stronger blind reviews.** Claude rises from 3.5 to at least 4/5 overall and Codex stays at 4/5 or higher on the same anonymous PDF. Use each reviewer’s first independent assessment, before any response or discussion.
- **Outstanding Paper case.** The completed paper and its results earn an explicit recommendation for Outstanding Paper. Predictions about what a proposed experiment might establish do not qualify.

Keep experimental drafts separate. To change the submission choice, record the new PDF, its commit, the reviews and the reason here. Preserve the original `safe-submission` tag.

## Evidence behind the choice

The [blind first reads](../../reviews/v4/extensions/README.md) gave D **4/5 from Codex and 3.5/5 from Claude**. Both [ranked it first among four drafts](../../reviews/v4/comparison/README.md). In the subsequent strategy round, [Claude](../../reviews/v4/outstanding/claude.md#0-bottom-line) and [Codex](../../reviews/v4/outstanding/codex.md#what-already-makes-d-a-clear-oral) each called it a **clear oral**. Neither recommended Outstanding Paper. The [later reviews of new experiments](../../reviews/v4/inheritance/README.md) left the manuscript and its blind scores unchanged.

**1 January 2027 UTC.** [Draft E and the historical comparison](../../reviews/v4/correct/README.md) leave D in place. E received blind overall scores of 4 from Codex and 3 from Claude. Codex preferred E in the historical comparison and Claude preferred D. Neither recommended an Outstanding Paper nomination. The frozen files and tag are unchanged.

**2 January 2027 UTC.** Both reviewed E+ versions received 3.5 from Codex and 2.5 from Claude. The [16-page revision](../eplus/review.pdf) has no blind rating. Keep [E+ and its research results](../../EPLUS_HANDOFF.md) separate from D. Neither replacement criterion has been met.

## Frozen files and recovery

The annotated Git tag [`safe-submission`](https://github.com/shrenikbhansali/agent_replay/tree/safe-submission) points to `64feab97decdc3bf5b275108d692cdf30f954a25`, immediately before the new campaign. The tag includes the other drafts, evidence and reviews.

| File | SHA-256 |
|---|---|
| `paper/extensions/training.pdf` | `6e36bcf8b175cb7a3081f8bf49f663d07324acba5974c5f2fd427fff69778ba1` |
| `reviews/v4/extensions/training/anonymous.pdf` | `515c3b659915140a6cbbbc979849615dfe20c05d567a62a34d65d339d958cc05` |

Both 35-page files match the [review manifest](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/reviews/v4/extensions/training/manifest.json). Preserve them as saved. The [LaTeX entry point](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/paper/extensions/training/training.tex) imports sections from other paper directories. Restore the full tag for edits. The [build script](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/paper/extensions/make.sh) describes the search paths and ICE dependencies.

On 30 December 2026 UTC, both copies were recompiled from an isolated export using the archived tables and local TeX and ACL style dependencies. Layout-preserving text extraction matched for every page. Rebuilt PDF bytes differed. We did not rerun the empirical analyses or regenerate tables. This snapshot is a recovery point and carries no claim of venue compliance or submission.

To create a separate editing workspace without changing the campaign checkout, use the following commands from a clone.

~~~bash
git fetch origin tag safe-submission
git worktree add -b submission-edits ../submission-edits refs/tags/safe-submission
~~~
