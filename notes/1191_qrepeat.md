# 1191 · Shopping replication across three training orders

[Initial comparison](1191_first.md) · [Verified paired data](../results/program/1191/qrepeat.json) · [Protocol](1191_pre.md)

The OLMo collectors are held fixed. Their advice-assisted rollouts solved 138 of the same orders. A fresh Qwen3-8B student was trained separately on 1,380 actions of each log with and without listing recommendations. It was then run twice on the same 384 new WebShop requests. Each entry gives full purchases **alone / helped**. All 12 fits were replayed on the CPU using the complete generated transactions.

| Seed | I log, hide | A log, hide | I log, show | A log, show | Extra effect of hiding on A, alone (pp) |
|---|---:|---:|---:|---:|---:|
| 119101 | 143 / 153 | 147 / 165 | 116 / 164 | 78 / 159 | 10.94 |
| 119102 | 146 / 167 | 143 / 165 | 138 / 171 | 111 / 165 | 6.25 |
| 119103 | 142 / 148 | 144 / 159 | 111 / 159 | 113 / 167 | 0.00 |

**The display matters on both logs.** For A, the previously advised buyer, withholding the recommendation in replay changes unaided success by +11.46 pp [5.83, 18.41] and assisted success by −0.17 [−2.57, 2.17]. The difference across deployments is +11.63 [6.42, 17.32]. For I the corresponding estimates are +5.73 [1.65, 9.64] and −2.26 [−4.43, −0.18], a difference of +7.99 [2.82, 13.02]. Practice without recommendations can cost performance when help returns.

**The identity of the collector is a weaker result.** The extra effect of withholding on A declines across the three paired fit seeds. On average this difference is +5.73 pp [−0.27, 11.97] alone, +2.08 [−0.72, 5.16] with help, and +3.65 [−1.59, 9.01] for the three-way interaction. Both added seeds average +3.13 pp alone. Report the uncertainty even though the analogous interaction for native partial reward is positive, +.1021 [.0291, .1747] alone and +.0364 [.0016, .0764] with help. The evidence for a display effect at fixed logs is stronger than that for a change in the display effect between logs. This distinction also matters for the [same-agent experiment](1198_pre.md).

The intervals jointly resample the 151 query groups and paired fits 10,000 times. They condition on the collectors and the shared requests. Initial optimizer kernels also allow [numerical variation](1197_qnative.md). Analysis job 7931576 combined bx065, bx066, bx067, bx068, bx070, bx071, bx072, bx073, bx074, bx075, bx090, bx097, bx092 and bx098. These are development comparisons.
