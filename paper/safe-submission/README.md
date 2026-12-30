# Safe submission snapshot

[**One Token of Training Credit Can Decide When a Model Copies the Wrong Program**](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/paper/extensions/training.pdf) · [Anonymous review PDF](https://github.com/shrenikbhansali/agent_replay/blob/safe-submission/reviews/v4/extensions/training/anonymous.pdf)

The annotated Git tag [`safe-submission`](https://github.com/shrenikbhansali/agent_replay/tree/safe-submission) points to `64feab97decdc3bf5b275108d692cdf30f954a25`, immediately before the new campaign. The submission candidate is the expanded training manuscript, [D in the four-way comparison](../../reviews/v4/comparison/README.md). The tag includes the other drafts, evidence and reviews.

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
