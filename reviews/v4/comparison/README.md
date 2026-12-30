# Which of the four ACL manuscripts is strongest?

**29 December 2026, ICE time** · [Claude Opus 5.5 High](claude.md) · [Codex](codex.md) · [Protocol and label key](PROTOCOL.md)

Both reviewers independently chose **the expanded training paper** to submit as written. Both gave it the highest ceiling for another research cycle. They ranked all four manuscripts in the same order, with high confidence in the within-topic choices and moderate confidence in the close decision between the top two.

| Manuscript | Label | Claude | Codex |
|---|---|---:|---:|
| [One Token of Training Credit Can Decide When a Model Copies the Wrong Program, expanded](../extensions/training/anonymous.pdf) | D | 1 | 1 |
| [Every Ranking from the Same Answers, expanded](../extensions/ranking/anonymous.pdf) | A | 2 | 2 |
| [One Token of Training Credit Can Decide When a Model Copies the Wrong Program, original](../../../paper/one-token/branch.pdf) | B | 3 | 3 |
| [Every Ranking from the Same Answers, original](../../../paper/every-ranking/matching.pdf) | C | 4 | 4 |

The original links are reading copies. The [review archive](../submissions.zip) contains the corresponding line-numbered originals. Both reviewers received the full text and first eight rendered pages of all four manuscripts in opposite orders. Neither saw the version labels or previous reviews. These comparisons leave the [independent first-read scores](../VERSIONS.md) unchanged. All four received 4 from Codex and 3.5 from Claude.

## Why the revisions won

**Training.** Both reviewers found the causal program experiment compelling. The expansion shows a controlled training change can predict which wrong number a writer computes when neither result is in the input. It also follows the preference to a new model through verified demonstrations. The writers can still choose a position and execute that expression. The controlled comparison does not establish how commonly this dependence arises in ordinary training. Both reviewers valued the evidence about the limits of the mechanism.

**Ranking.** Both reviewers valued the exact construction and the contrast with rare reversals under random pairing. The expansion connects the ranking to what happens when a lab selects a model on one set of prompts and uses it on another. On IFEval, different pairings change the selected model 25.59% of the time. On 6.91% of held-out rows only one returned response passes. Three tasks showed no observed switches. The rescoring experiment helps establish when the calculated rankings survive a change of implementation or instruction. Both reviewers considered the separate budget example less central.

**Why training edges out ranking.** The ranking paper has the stronger formal construction. The reviewers see more scientific reach in training because the controlled preference predicts concrete mistakes across programming, arithmetic and teaching. Codex would advocate oral presentations for both. Claude sees strong oral potential in training after improving the exposition and plausible oral potential in ranking. Neither gives an unqualified outstanding-paper recommendation.

## What to carry forward

1. Keep D as the lead manuscript. Both reviewers would restore the original training paper's short decoding demonstration. On 7,002 pairs with different grades, exchanging one token at the first difference swaps the grades in 6,905 cases, compared with 357 one token later. Pair this with D's symmetric control. The exchange identifies a point where a decision can be redirected. The training experiment identifies how the preference arose.
2. Keep A's held-out comparison and rescoring experiment. Restore the original's clear explanation of how to report an evaluation's sampling rule and decide when to average over possible opponents.
3. The highest-value test for D is prospective. On naturally collected data, predict specific errors from which passing answer gets credit at the first disagreement. Test a targeted repair against resampling the whole passing answer and a matched update to a difficult later token. Measure accuracy in the original test order across model families. The existing public-data comparison has an inconclusive primary result. The secondary gain after reversing entire training displays answers a different question.

Two details in the raw memos need qualification. C already considers selection utility under fresh sampling in Section 6. A adds selection and evaluation on disjoint prompts. D reports single-seed tests with writers up to 32B in Table 19, while its main replicated studies use 7–8B writers. The raw reviewer outputs are preserved as received.
