# Four earlier tasks, two arrivals and two interpretations of memory

20 December 2026 • [Access rules](624_pre.md) · [Curator](../src/split624.py) · [Receipt](../results/program/624/verified.json) · [Cohort audit](../results/program/624/cohorts.json) · [Cold training](../src/cold625.py) · [Primitive deployment](../src/play626.py)

[The Evolving-RL split](https://github.com/Fanzy27/Evolving-RL/blob/7ed3d5867b19dbf21a5ddccfea7b77dccfb5346f/src/data/alfworld/split.py#L9-L35) assigns four families to the earlier stream. Our agent starts from OLMo 2 Instruct on 80 of those training games followed by six blocks of 64. Of the 464 assignments, 459 trajectories succeeded. There are 5,162 supervised action positions including 29 attempts outside the admissible menu. The translator can bind 449 of the successes to four supported procedures. Its action-derived labels have no conflict with the diagnostic triples on these examples. The grammar, interpreter and selection criterion supply structure. Arbitrary source code discovery remains outside this experiment.

Both arriving queues have 116 assignments. Alternate one from each queue. The first queue brings the repeated take-and-place sequence. The second introduces the use action. Both clear the minimum support rule at the third game. The learner starts with only the four earlier procedures, no new worked examples, a primitive menu containing whatever is currently possible and the public object vocabulary. The 120 recurrent probes include 80 early, 20 repeat and 20 light requests. Three early requests match a normalized training goal. No request on an incoming task matches early demonstrations. Across all subsequent games there are two matches on light tasks and none on repeated placement. Previous experiments on these rooms make this a development panel even with fresh weights.

| Branch | Earlier demonstrations used | Slots, before two passes | Older slots | Training inputs before padding |
|---|---:|---:|---:|---:|
| Direct | 459 | 6,632 | 1,469 | 9,588,872 |
| Translator | 449 | 896 | 192 | 791,846 |

[1B budgets](../results/program/625/olmo1/audit.json) · [7B budgets](../results/program/625/olmo7/audit.json). Initial rounding fills one additional new slot in the direct fit. Inputs count both passes. These are reference systems at different resource points. The direct actor is the fallback when a suggested procedure is unavailable. Charge the cost of both branches when both are used.

## New procedures with the old weights

[Plan](628_pre.md) · [Inference](../src/arrive628.py) · [Simulator](../src/navigate629.py) · [Scoring](../src/score630.py). Use every displayed routine, constrain only the syntax, freeze the early object-location memory in the interpreter and update the in-context examples only. The same stored messages have the same digest through arrivals 1 and 2 because neither new routine yet qualifies. At each checkpoint we measure whole-task reward on the same panel. These are forced proposals. At zero the old inventory structurally cannot express a complete later solution.

| New records per family and intervention | 1B earlier /80 | 1B repeat /20 | 1B light /20 | 7B earlier /80 | 7B repeat /20 | 7B light /20 |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 65 | 0 | 0 | 66 | 0 | 0 |
| Three, inventory only | 57 | 6 | 0 | 66 | 5 | 0 |
| Three, three nearby examples | 55 | 6 | 10 | 59 | 9 | 4 |
| Eight, three nearby examples | 55 | 8 | 12 | 58 | 9 | 7 |
| Eight, three different procedures | 53 | 10 | 13 | 57 | 10 | 4 |
| Thirty-two, three nearby examples | 50 | 9 | 16 | 59 | 11 | 12 |

[1B successes](../results/program/630/olmo1/7849767/syntax/fixed/summary.csv) · [7B successes](../results/program/630/olmo7/7849765/syntax/fixed/summary.csv) · [7B paired effects](../results/program/630/olmo7/7849765/syntax/fixed/effects.csv)

At eight paired arrivals on 7B, retrieval improves new success by 27.50 points [11.43, 42.86] but the cost on old requests is −10.00 [−18.97, −2.38]. On all games it changes success by +2.50 [−6.87, 12.50]. The weights are identical. The 1B model is also sensitive to expanding the inventory alone, while 7B preserves its total old score in that comparison. The result is consistent with competition during retrieval or interpretation. It does not show that the model changed internally.

The [selection experiment](634_pre.md) tests whether a deployable criterion can recognize requests likely to benefit. The [practice experiment](631_pre.md) tests whether the choice should influence the next update. Report both alongside the earlier direct baseline on the same acquisition split.

## The memory used during navigation changes cost

Swap the location history used by the interpreter from fixed to current without changing any proposal. Pair the [1B results](../results/program/630/olmo1/7849767/syntax/current/cases.csv) and [7B results](../results/program/630/olmo7/7849765/syntax/current/cases.csv) with their fixed counterparts by case and tag. Each size has 53 configurations times 120 games. **No changes in success at 50 steps** occur in any of the 6,360 pairs at either size. At 1B the current history takes more steps on 988 pairs and fewer on 756, a total increase of 4,106 steps. It gains 76 successes by step 15 and loses 178. At 7B it takes more steps on 949 and fewer on 850, increasing steps by 3,422 and gaining 89 early wins while losing 199. The configurations reuse games, including duplicate conditions before support is reached. These totals describe the exposure to cost, without independence assumptions or a claim of a new sample of 6,360 games.

The main diagnostic interventions keep that navigation history fixed. A cost-sensitive system needs to treat the two retrieval decisions separately. It can gain success from retrieving a program example while paying for a worse search order when it retrieves location evidence.
