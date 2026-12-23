# Can a successful log transmit a mistake?

[All directions](../README.md) · [Drafts](drafts/README.md) · [Experiments and code](experiments/README.md) · [Results](results/README.md) · [Proposed benchmark comparison](../BENCHMARK_PLAN.md)

**Question.** If a model trains a successor using only its own successful answers, can the successor inherit a predictable pattern in what the first model gets wrong?

## Evidence to retain

* [Two teachers](../../notes/1128_pilot.md) supply the same 512 correct answers under different successful contexts. Five students exhibit an average 48.19-point excess of the mistaken teacher's error on two equally weighted disagreement groups. These particular teachers differed sharply in advance. [Geography reassignment](../../notes/1136_pilot.md) preserves 46.09 points. The resemblance chiefly concerns types of instructions.
* [Keep every success or allow one attempt](../../notes/1139_pilot.md) gives 21.93 or 27.21 points of excess error. Here coverage can change. [Common support](../../notes/1137_pilot.md) helps separate what a teacher could approve from how approvals are chosen.
* [Controlled wordings](../../notes/1138_pilot.md) train the same initial source in two ways. [Fresh attempts](../../notes/1141_pilot.md) change 336 of 1,280 approvals. The [next learner](../../notes/1142_pilot.md) favors wordings emphasized upstream by 12.15 points on average in the 20-pair comparison, with 19 positive pairs. The two directions are 1.98 and 22.33. The pairs share learners and questions.
* At the pause, [equal answer mass](../../notes/1143_pre.md) and [reordering two true sentences](../../notes/1151_pre.md) are follow-ups with no complete comparison recorded in this guide. Check all planned cells and CPU verification before drawing conclusions.

## Return if

On an unmodified external task, a randomized upstream policy causes a reproducible change in a later learner's complete task performance. Report both the one-attempt effect and the overlap where identical answers can be compared. A shift on curated disagreement cases alone is insufficient.
