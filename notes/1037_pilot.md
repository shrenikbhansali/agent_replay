# Keeping the old call while changing how the agent reads examples

[Protocol](1037_pre.md) · [Granite](../results/program/1037/gr8pair.json) · [two histories](../results/program/1037/twopair.json) · CPU 7883105 and 7883186. Exploratory follow-up. The historical interface is known and labelled here. A success in the old language can still be practiced without its aids. Nothing is removed from the paired examples used in the [literal exchange](1030_pilot.md). Remove both the menu and demonstrations from 175 unpaired approvals on OLMo 3 7B and 290 on Granite 8B.

| Fitted on the simulated one-attempt log | Conflict X | Matching C | Old D | All three |
|---|---:|---:|---:|---:|
| Block exchange, no omission | 53.42 | 65.07 | 60.14 | 36.71 |
| Omit on unpaired old records, Replay | 16.16 | 63.15 | 75.62 | 14.18 |
| Omit on unpaired old records, Block | 50.41 | 64.73 | 76.64 | 43.49 |

Adding omissions to Block changes X by −3.01 [−4.79, −1.25], C by −0.34, D by +16.51 [14.01, 18.98], simultaneous success by +6.78 [4.70, 8.89]. The D gain is +27.67 on OLMo and +5.34 on Granite. With the same omissions and otherwise matched training, Block beats Replay by 34.25 [30.87, 37.65] on X and 1.03 [0.00, 2.05] on D. The large X difference partly reflects how badly Replay performs under this new rehearsal policy. Giving that Replay learner invalid-call retry reduces the advantage to 12.60 [10.14, 15.07]. After repairing both outputs with a dictionary it is −4.93. Keep the comparison with **Block without omissions** visible. The result is strongest for a learner that must handle more than one form of input. A follow-up compares omitting the demonstrations across all records and partial rehearsal. Dialogue intervals are conditional on the learners.

## A stronger demonstration-removal control

[Controls](../results/program/1037/controls.json), CPUs 7883394 and 7883453. [No direct rehearsal](../results/program/1030/twodrop.json), CPUs 7883395 and 7883454. Solo omits both aids from the **same** unpaired old records as Anchor and removes the two demonstrations from all other practice records. At evaluation the normal X and C tests put the examples back. It receives exactly the same targets. The shorter prompts cost less. A test filter that drops the mismatched examples has the exact F input.

| Method | X | C | D | F | X with invalid-call retry | X translated | X/C/D together |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solo with direct rehearsal | 32.74 | 70.68 | 75.55 | 60.41 | 62.53 | 66.64 | 28.90 |
| Block with direct rehearsal | 50.41 | 64.73 | 76.64 | 50.07 | 53.15 | 63.01 | 43.49 |

Block gains +17.67 on X against this control [14.88, 20.51] and +14.59 on simultaneous X/C/D. Yet it loses **9.38** on X after both methods can retry and 5.96 on matching C. On its own X it is 10.00 below Solo's F. Without the direct rehearsal, ordinary Block versus removing demonstrations in training gives +24.45 on X but just −0.07 versus the other learner using retry. Removing complete examples is a serious practical alternative for this task. Keep the full control wherever the benefit of re-pairing is discussed.
