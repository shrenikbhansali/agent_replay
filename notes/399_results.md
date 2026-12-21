# New procedures can teach the agent when to use them

[Failure to exploit the new reach](396_results.md) · [Replay design](398_replay_pre.md) · [Replication design](399_replication_pre.md) · [Training](../src/quality398.py) · [Grading](../src/gategrade.py) · [Replications](../src/skills399.py) · [1B](../results/skills/spider/learn348/tree395/stats399_1_3732_3733/results.csv) · [7B](../results/skills/spider/learn348/tree395/stats399_7_3732_3733/results.csv) · [Stricter test](403_results.md)

An approval identifies a test of any current or future program on that request, up to uncertainty about row order. This lets the agent practice using a newly acquired procedure **on work it already solved**. Any different result multiset is a counterexample to trusting the edit. A score that recognizes the old failures alone is liable to prefer these new kinds of mistakes. One that only recognizes damaged approvals risks rejecting every repair.

## Learning the comparison

On the first 4,311 requests we use the 2,271 approved SQL programs as a store of tests. From real alternative drafts, obtain 1,495 failed comparisons on 1,088 questions. [Run](../src/lessons398.py) the six highest ranked edits on each approval, excluding support from the same database or an identical normalized request. With 9,166 additional SQLite executions we obtain 5,997 synthetic errors on 1,743 questions. None duplicate the actual errors by exact SQL string within a question. The sets overlap on 900 questions. For each source give total weight one to the comparisons on each contributing question.

The **prefix** score uses real and synthetic errors. The **joint** score additionally uses the 1,436-question probe. On its 745 positive judgments of an earlier system, run the new drafts and edits and find errors by disagreement with the earlier approval. Train logistic regression on differences of public question, program and execution features with unit quadratic regularization. The score has no slot ID, rule ID or database ID as input. Length, style and clause shape might still reveal the source. Select the highest-scoring valid edit whose result multiset was absent from the three drafts, only if its score exceeds the maximum score of a valid draft by log(5). Otherwise keep the original decision. This margin is a design choice without probability calibration.

## After the pilot

The prior model had three greedy proposals, D M G. X adds a fourth random-demonstration call. All results below condition on the fixed collector and the same 1,244 development questions from 28 databases. Two more training seeds reproduce the pilot experiment. They repeat development, with no claim of independently sampled questions. Table entries before the final three columns are counts out of 1,244. A repair is a correct result that none of D M G reached. Harm is an original correct submission overturned. Misses when the original was already wrong do not change accuracy.

| Model | Seed | D M G | With X | Edit opportunities | Changed | Repaired | Harm | Net joint | Net prefix | Joint accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B D | 3732 | 685 | 705 | 51 | 20 | 7 | 2 | +5 | +5 | 55.47% |
| 7B D | 3733 | 683 | 694 | 50 | 22 | 6 | 3 | +3 | +4 | 55.14% |
| 7B M | 3732 | 677 | 677 | 62 | 44 | 22 | 6 | +16 | +15 | 55.71% |
| 7B M | 3733 | 693 | 698 | 56 | 37 | 18 | 4 | +14 | +14 | 56.83% |
| 1B D | 3732 | 497 | 508 | 29 | 25 | 7 | 2 | +5 | +5 | 40.35% |
| 1B D | 3733 | 510 | 509 | 32 | 17 | 5 | 2 | +3 | +4 | 41.24% |
| 1B M | 3732 | 485 | 500 | 38 | 22 | 8 | 0 | +8 | +7 | 39.63% |
| 1B M | 3733 | 480 | 497 | 47 | 24 | 11 | 1 | +10 | +10 | 39.39% |

Average the two seeds within a request, then draw 10,000 paired bootstrap samples of the 28 databases, retaining every request on sampled databases. The pointwise percentile intervals in percentage points condition on the training histories. M–D in this table means variation of the *benefit*, e.g. the gain from edits with M training minus the gain from edits with D training.

| Size and training | Reach added | Net joint | Joint over X | Joint over probe-only comparison |
|---|---:|---:|---:|---:|
| 7B D | 4.06 [2.43, 5.69] | 0.32 [−0.13, 0.80] | −0.92 [−2.03, 0.27] | 0.24 [−0.19, 0.69] |
| 7B M | 4.74 [3.19, 6.38] | 1.21 [0.47, 2.04] | 1.00 [0.20, 1.94] | 0.44 [−0.08, 0.99] |
| 7B M–D | 0.68 [−0.20, 1.71] | 0.88 [0.27, 1.58] | 1.93 [0.54, 3.33] | 0.20 [−0.30, 0.75] |
| 1B D | 2.45 [1.62, 3.32] | 0.32 [−0.15, 0.86] | −0.08 [−0.98, 1.05] | 0.12 [−0.28, 0.57] |
| 1B M | 3.42 [2.25, 4.75] | 0.72 [0.24, 1.35] | −0.56 [−1.31, 0.18] | 0.72 [0.22, 1.36] |
| 1B M–D | 0.96 [−0.04, 2.18] | 0.40 [−0.03, 0.87] | −0.48 [−1.72, 0.55] | 0.60 [0.21, 1.07] |

[Simultaneous sign-multiplier bands](../results/skills/spider/learn348/tree395/stats399_7_3732_3733/simultaneous.csv) over both 7B training variants and both comparators give [+0.26, +2.15] for the M training gain and [−0.05, +2.06] relative to X. 7B D was the original focus. M was singled out after the 3731 pilot. These four comparisons are a small fraction of all the comparisons tried on this panel. The joint gain for M over the cheaper prefix comparison is only half a request on average. Neither gain over the probe-only score at 7B is decisive.

Across training methods, the best four-call result among these X controls is **56.23%** (7B D). The best joint three-call result here is **56.27%** (7B M). That difference amounts to half an answer per run. For the M result the agent spends 3,966.5 extra SQLite executions per 1,244 questions on average. The 1B agent does better with X under both matched training conditions. These results alone support neither a cost advantage nor a broad claim about continual improvement. See [matched and hand-written controls](401_results.md). Stronger controls include varying the generation procedures, collecting new approvals with the modified agent in the loop, and learning support on a hand-written grammar from the same failures.

