# A harness can extend the solver's reach and miss every opportunity

[Protocol](395_edits_pre.md) · [Proposals](396_select_pre.md) · [Induction](../src/mine395.py) · [Operators](../src/treeops.py) · [Selection](../src/edits396.py) · [Replay](../src/grade396.py) · [1B](../results/skills/spider/learn348/tree395/stats399_1_3731_3732_3733/perseed.csv) · [7B](../results/skills/spider/learn348/tree395/stats399_7_3731_3732_3733/perseed.csv) · [What worked](399_results.md)

December 17. The question is which agent skill can be acquired from a stream of one-bit judgments. The new skill here is producing executable revisions. The base agent has learned weights and a memory of approved programs. Giving the agent a new procedure is only part of the problem.

## From the agent's past to a library

The 7B collector receives one judgment at most on each of 4,311 requests. Among its 2,271 approvals it has 1,495 distinct within-question pairs of an executable alternative and the submitted program that yield different multisets of rows. Under the benchmark's scoring rule, the alternative must be wrong. A different order alone is insufficient to tell. Of these pairs, 366 differences are expressible by [our grammar](../src/treeops.py). The top reasons for exclusion are columns the rule would have to introduce (627), parse or eligibility failures (316), identity transformations (116), unsupported literal constants (58) and alias creation (12).

We retained 284 edits that, applied to the source error, match the ordered result of the approval. This describes 245 questions, 135 distinct rules and 32 rules that reproduced a correction on two or more databases. Checking the transformations took 1,002 local executions including source replays. The most common rule gets rid of an extra selected column when a two-column answer gives more than was asked. It has 29 supporting pairs. Many changes alter the projection together with grouping, ordering or distinctness. Both the grammar and support threshold are human decisions. The individual transformations and supporting questions are induced from the agent's own experience.

At use time, exclude the target database and exact normalized question from support. For each rule, score its eligible supporting questions by cosine similarities of word sets (40%) and question traits (60%). Take the largest plus 0.18 times the mean of up to the best three, plus 0.065 times log(1 + number of supporting databases). The structure of each executable draft limits the applicable edits. Pool identical SQL texts and exclude the original statements and their canonical renderings. Use at most four new executions. This is a constrained change to the agent's program.

## The selection failure

Each row uses the same collector and the same development questions. Train the model on the approved programs in a direct prompt (D) or a prompt with three retrieved demonstrations (M). Generate one direct and one retrieval response along with a third direct prompt with an untyped schema (G). The fourth model call X uses three random demonstrations. The selector learns from the same 1,436 separate commitments to the old agent's proposals as [before](374_select_pre.md). For edits include the operator's support and resemblance to past questions. Recoveries count new successes beyond all three original answers, before and after selection. We count correct answers on 1,244 questions.

| Pilot 3731 | D M G submitted | X adds to union | Edits add to union | Refit submitted | Refit recovers | Conservative submitted |
|---|---:|---:|---:|---:|---:|---:|
| 1B D | 507 | 24 | 28 | 505 | 0 | 507 |
| 1B M | 492 | 22 | 35 | 494 | 0 | 492 |
| 7B D | 677 | 28 | 48 | 681 | 0 | 677 |
| 7B M | 687 | 13 | 67 | 684 | 0 | 687 |

Across all twelve runs with 3731–3733, summing over repeated attempts on the same questions, edits create 543 extra opportunities. The refit recovers **zero**. At 7B it takes a novel result three times after D training and six times after M training, each time incorrectly. At 1B it never takes one. Changes in refit submission scores come from changes in which original answer wins as well. The conservative rule returns the original decision in every pilot case. These experiments measure the limits of this particular ranker. A selector with richer features or different evidence can behave differently.

One concern is that the historical log provides a comparison only under the old control policy. An old log can still be useful. For each approved program, run the new procedures on that program itself. When a procedure changes what was already right, it can teach the agent about a mistake that the procedure makes. [We tested this here](399_results.md).

