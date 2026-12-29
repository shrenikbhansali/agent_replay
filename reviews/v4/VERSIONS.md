
# What was actually reviewed?

**29 December 2026.** A score belongs to the exact frozen packet. Each entry below is from a fresh simulated ACL review with replacement instructions. Scores give the reader's overall recommendation on a five-point scale. They are neither votes by a committee nor estimated probabilities of an award. The linked PDF at a commit shows the contents. The review packet used anonymous numbering. [Procedures, including which supplementary materials each session saw](README.md).

| Line of work | Paper at review | Codex | Claude Opus 5.5 High | Main question |
|---|---|---:|---:|---|
| Training | [One Token of Training Credit](https://github.com/shrenikbhansali/agent_replay/blob/e376c19/paper/branch/branch.pdf) | [4](branch/codex-initial.md) | [3.5](branch/claude-initial.md) | Can training on two correct programs teach which incorrect program to copy? |
| Evaluation, first version | [Every Ranking from the Same Answers](https://github.com/shrenikbhansali/agent_replay/blob/e376c19/paper/matching/matching.pdf) | [4](matching/codex-initial.md) | [3.5](matching/claude-initial.md) | Which orderings of models are possible if we change the pairs? |
| Evaluation, rewritten | [Same Expected Scores, Different Winners](https://github.com/shrenikbhansali/agent_replay/blob/64b6a740/paper/matching/matching.pdf) | [4](matching/codex-revision.md) | [3](matching/claude-revision.md) | How often can the winner change while preserving every expected score? |
| Evaluation, alternative | [Uniform Shuffles Can Change Who Wins](https://github.com/shrenikbhansali/agent_replay/blob/971e3299/paper/shuffle/shuffle.pdf) | [4](shuffle/codex-initial.md) | [3](shuffle/claude-initial.md) | Can the dependence be created and detected without answer keys? |
| Training, new evidence | [When Correct Solutions Teach Different Mistakes](../../paper/calculation/working/working.pdf), working copy of 29 December | Unscored | Unscored | Can giving credit to different valid intermediates change which previously unshown wrong number the writer computes? |
| Training, judge intervention | [How Two Letters in a Judge’s Prompt Change a Student’s Arithmetic](../../paper/calculation/letters/letters.pdf), working copy of 29 December | Unscored | Unscored | Can changing a judge's labels affect arithmetic errors even if the student never sees those labels? |
| Training, joint assignment | [How Two Letters Seen Only by a Judge Shape a Student’s Mistakes](../../paper/calculation/shuffles/shuffles.pdf), working copy of 29 December | Unscored | Unscored | Can balancing each pair of shuffles still send a judge's preference to a student? |
| Training, two generations | [A Judge’s Option Labels Shape Arithmetic Errors Two Generations Later](../../paper/calculation/generations/generations.pdf), working copy of 29 December | Unscored | Unscored | Can the effect travel without consulting the judge again and without comparing two histories at collection? |

## Reading the differences

The original evaluation paper and the rewrite share the same source directory. The rewrite changed its question from existence to probability. The option-order paper is a separate draft with a distinct theorem, selection problem, audit and benchmarks. It shares enough with the ranking work that the sensible decision for this round is which *one* evaluation story to submit. The 3 for the option-order paper gives no new rating for either previous version. A separate Claude review of the 42-page rewrite arrived at 20:39 UTC. It also gives 3 overall. This second review used the exact Codex packet and predates integration of the full-question results. Both reviewers checked the main proof and differ on significance.

The writer paper and the evaluation paper are different research projects. A [Claude strategist](branch/claude-calculation.md) and a [Codex strategist](branch/codex-calculation.md) saw the existing writer PDF and early follow-up results. Their advice on which paper to write is **not a review of a completed new paper**. Any new review should include the disappointing controls and distinguish a change in sensitivity from a change in average accuracy.

Keep the current version, frozen review, revision, follow-up and strategy discussion separate. Record the artifact manifest and the strengths and objections for each new submission. Avoid selecting a best score across sessions.

## Primary decision rule from 20:43 UTC

**Require at least 4/5 overall from each reviewer on their first blind review of the same manuscript, before any response.** Follow-ups, author replies, strategy discussions, and reassessments after an exchange never count toward the threshold. A 4 and a 3.5 do not qualify. A score on a different paper cannot compensate. Each round gets one fresh session per model, with the same frozen files, anonymous reviewer instructions, evidence, supplementary material and score scale. Neither sees the target score, prior reviews or the other reviewer. Exclude failed calls that returned no review and document any technical failure. Keep all valid reviews. Ask about discrepancies after the independent assessments. Re-review only after a substantive revision. Record any unresolved soundness issue independently of the numerical rule.

The two evaluation rewrites do not meet this condition. Freeze those drafts. Keep the older submission intact and close the outstanding empirical checks, including a bounded test of the actual scorer. Reconsider that direction if it establishes a material consequence in ordinary evaluation. Prioritize the writer paper, which has the clearest route to resolving a specific earlier objection.
