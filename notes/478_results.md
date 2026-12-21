# Rebinding an installed library of household procedures

20 December 2026. [Intervention](478_pre.md) · [simulator](477_status.md) · [cost interpretation](478_cost.md) · [first draw](../results/program/478/one/all.csv) · [source of definitions](../src/grade478.py).

## Pilot read before subsequent draws

The 667 ALFWorld development games produced one reference replay and six separate procedure interventions each. The policy sees a task and an optional set of records that establish the meaning of the keys in that installation. Calling a key dispatches a routine for up to ten commands. All deployment successes below refer to the native simulator. U sees a diversity of bindings in training with one binding per goal. P systematically varies the binding for every goal. The historical goals and the complete memory blocks have the same marginals. D uses canonical keys with no examples, M canonical keys with examples. All four share 138 supervised goals and 828 practice events.

On draw 4781 with six supplied records and a new installation, D succeeds on 38.48%, M on 57.00%, U on 69.47% and P on 70.04% of task-installation pairs. The scripted parser and binder on the same programs attain 72.56%. P minus U is +0.57 pp [0.19, 1.02] under resampling rooms, +13.04 [9.69, 17.53] versus M and +31.56 [25.49, 36.60] versus D. Of 464 tasks with goal strings absent even from the successful bootstrap, the [P minus U difference](../results/program/478/one/unseen.csv) is +0.47 [−0.03, +1.10]. The encouraging signal is the benefit of changing the bindings available in practice. Both varying arms are close to the scripted comparator with full evidence. The advantage specific to varying each individual goal appears small. Do not assume it replicates. All six keys are not trivial under the stable practice baselines, particularly with partial memory. This satisfies the first-draw gate for all three draws. Draws 4782 and 4783 were queued after the pilot. These estimates are conditional on original training successes and a fixed low-level controller. They cannot establish the value of autonomous procedure discovery.

## Three-draw result and decision

[All 667 games](../results/program/478/all/all.csv) · [464 unfamiliar strings](../results/program/478/all/unseen.csv) · [single draws](../results/program/478/all/draw.csv) · [reassignment analysis](485_results.md). Intervals are 10,000 paired room resamples, conditional on these three adapters, vocabulary, demonstration bank and environments.

| Six records at deployment | Native success (%) | Success on unfamiliar strings (%) |
|---|---:|---:|
| Base model | 31.26 | 28.12 |
| D, same mapping and no records at practice | 40.01 | 37.13 |
| M, same mapping with records | 56.24 | 53.77 |
| U, one random mapping per historical goal | 69.00 | 67.60 |
| P, every mapping per historical goal | 69.21 | 67.68 |
| M on a stable library with the final key translated | 69.07 | 68.46 |
| Reference parser with a dictionary | 72.56 | 71.55 |

The predeclared contrast P minus U shrinks to **+0.21 pp [−0.14, +0.54]**. With one or three records at deployment it is −1.57 [−2.20, −0.84] and −0.32 [−0.63, −0.05]. With six on unfamiliar strings it is +0.08 [−0.33, +0.51]. Do not promote the paired practice mechanism. U minus M is +12.76 [9.25, 17.43], with gains also on unfamiliar strings. Yet a deterministic interface with the full mapping and a strong stable actor is competitive. It assumes roles are available from a known stable library and pays for binding. This is a consequential baseline for every subsequent task with identifiable roles. The result does not show that a learner can induce those roles under organic changes in an environment. Avoid scaling this particular permutation design.

