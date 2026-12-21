# What happens when an edit library grows faster than its selector?

[Plan](410_refresh_pre.md) · [Replay](../src/judge410.py) · [Analysis](../src/repeat410stats.py) · [7B](../results/skills/spider/learn348/tree395/summary410_7/means.csv) · [1B](../results/skills/spider/learn348/tree395/summary410_1/means.csv)

We gave the agent the same three learned versions, approvals, memory and choice of drafts as the unrestricted [384 agent](384_loop_pre.md). At each checkpoint it discovers transformations between competing drafts and the ones it successfully submitted. A learned gate may apply a transformation to the current result. Keep each of the transformation library and gate at version one or refresh it. Score only after replay. The intervention affects development calls and cannot influence subsequent reward collection in these trajectories.

**Updating only the library loses about one point. Updating both removes most of that loss. The combination still fails to beat the unchanged agent.** Entries give percentage-point gains over the same three-call agent without edits. The last row is the interaction in the four refresh conditions. Three paired seeds per request and the standard conditional 95% bootstrap over the 28 databases.

| After three rounds | 7B | 1B |
|---|---:|---:|
| Keep library and gate | −0.24 [−0.57, 0.03] | 0.00 [0.00, 0.00] |
| Refresh gate only | −0.24 [−0.71, 0.14] | −0.03 [−0.09, 0.00] |
| Refresh library only | −1.07 [−1.73, −0.53] | −1.10 [−1.88, −0.38] |
| Refresh both | −0.29 [−0.75, 0.14] | 0.00 [−0.29, 0.28] |
| Both + neither − two partial updates | +0.78 [0.18, 1.46] | +1.13 [0.43, 1.90] |

At 7B, the refreshed system improves on keeping both fixed by −0.05 [−0.38, 0.27] at round three and 0.00 [−0.15, 0.16] on average over the three rounds. Compared to no edits, its mean gain over rounds is −0.17 [−0.55, 0.20]. At 1B these contrasts are 0.00 [−0.29, 0.28], +0.03 [−0.15, 0.19] and +0.03 [−0.15, 0.19]. The interaction is partly built into how a larger library can affect performance. A gate that takes few of its new suggestions avoids most of the damage. This is a caution about evaluating co-adaptation only by a contrast of contrasts.

### Failure analysis

Each count is the total over 1,244 questions at the final checkpoint. Opportunities are cases where none of the first three drafts succeeds but an executable edit would work. Extra executions count proposals marked for local testing. The archived per-stage tables give the rest of the generation and training work.

| Size | Order | Approvals | Rules | Opportunities | Fixes | Damage | Extra executions | Net with old gate, new library |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7B | 3841 | 2,305 | 68 | 49 | 4 | 6 | 4,229 | −11 |
| 7B | 3842 | 2,310 | 65 | 42 | 2 | 9 | 4,211 | −17 |
| 7B | 3843 | 2,307 | 62 | 38 | 1 | 3 | 4,201 | −12 |
| 1B | 3841 | 1,103 | 36 | 31 | 1 | 1 | 2,721 | −9 |
| 1B | 3842 | 1,090 | 32 | 24 | 3 | 1 | 2,368 | −23 |
| 1B | 3843 | 1,122 | 37 | 38 | 2 | 4 | 2,873 | −9 |

[7B costs and stages](../results/skills/spider/learn348/tree395/summary410_7/stages.csv) · [1B](../results/skills/spider/learn348/tree395/summary410_1/stages.csv). Across the three 7B seeds refreshing both corrects 7 cases and breaks 18. The earlier projection and sort family has net −4 of the −11. At 1B refreshing both yields 6 fixes and 6 losses. Both results are compatible with a failure to recognize promising edits. They rule out a large gain from this particular update under this development protocol.
