
# What was actually reviewed?

**28 December 2026.** A score belongs to the exact frozen packet. Each entry below is from a fresh simulated ACL review with replacement instructions. Scores give the reader's overall recommendation on a five-point scale. They are neither votes by a committee nor estimated probabilities of an award. The linked PDF at a commit shows the contents. The review packet used anonymous numbering. [Procedures, including which supplementary materials each session saw](README.md).

| Line of work | Paper at review | Codex | Claude Opus 5.5 High | Main question |
|---|---|---:|---:|---|
| Training | [One Token of Training Credit](https://github.com/shrenikbhansali/agent_replay/blob/e376c19/paper/branch/branch.pdf) | [4](branch/codex-initial.md) | [3.5](branch/claude-initial.md) | Can training on two correct programs teach which incorrect program to copy? |
| Evaluation, first version | [Every Ranking from the Same Answers](https://github.com/shrenikbhansali/agent_replay/blob/e376c19/paper/matching/matching.pdf) | [4](matching/codex-initial.md) | [3.5](matching/claude-initial.md) | Which orderings of models are possible if we change the pairs? |
| Evaluation, rewritten | [Same Expected Scores, Different Winners](https://github.com/shrenikbhansali/agent_replay/blob/64b6a740/paper/matching/matching.pdf) | [4](matching/codex-revision.md) | [3](matching/claude-revision.md) | How often can the winner change while preserving every expected score? |
| Evaluation, alternative | [Uniform Shuffles Can Change Who Wins](https://github.com/shrenikbhansali/agent_replay/blob/971e3299/paper/shuffle/shuffle.pdf) | [4](shuffle/codex-initial.md) | [3](shuffle/claude-initial.md) | Can the dependence be created and detected without answer keys? |
| Training, new evidence | Written calculations, in progress | Unscored | Unscored | Can giving credit to different valid intermediates change which previously unshown wrong number the writer computes? |

## Reading the differences

The original evaluation paper and the rewrite share the same source directory. The rewrite changed its question from existence to probability. The option-order paper is a separate draft with a distinct theorem, selection problem, audit and benchmarks. It shares enough with the ranking work that the sensible decision for this round is which *one* evaluation story to submit. The 3 for the option-order paper gives no new rating for either previous version. A separate Claude review of the 42-page rewrite arrived at 20:39 UTC. It also gives 3 overall. This second review used the exact Codex packet and predates integration of the full-question results. Both reviewers checked the main proof and differ on significance.

The writer paper and the evaluation paper are different research projects. A [Claude strategist](branch/claude-calculation.md) and a [Codex strategist](branch/codex-calculation.md) saw the existing writer PDF and early follow-up results. Their advice on which paper to write is **not a review of a completed new paper**. Any new review should include the disappointing controls and distinguish a change in sensitivity from a change in average accuracy.

Keep the current version, frozen review, revision, follow-up and strategy discussion separate. Record the artifact manifest and the strengths and objections for each new submission. Avoid selecting a best score across sessions.
