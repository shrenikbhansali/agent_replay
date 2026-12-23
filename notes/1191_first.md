# 1191 · The shopper that produced the teaching record matters

[Plan](1191_pre.md) · [Matched purchases](1191_bank.md) · [Advised buyer only](1191_advised.md) · [All paired results](../results/program/1191/first.json)

An OLMo 3 7B buyer that practiced without a recommendation (I) made 145 exact purchases on the first 384 training-source requests with recommendations available. Its counterpart trained with recommendations (A) made 147. The two have 138 successes in common and 91 identical command sequences among those orders. We teach each bank of 138 sessions to fresh Qwen3-8B and OLMo 3 7B shoppers. The new shoppers have no access to the identity of their teacher.

Each entry is the number of purchases earning full reward **alone / with a recommendation**, in 384 later sessions. All four columns for a learner share the same training requests and order. Holding the log fixed also holds every demonstration target fixed. Each student was fitted once with seed 119101.

| New shopper | I log, hide | A log, hide | I log, show | A log, show |
|---|---:|---:|---:|---:|
| Qwen3-8B | 143 / 153 | 147 / 165 | 116 / 164 | 78 / 159 |
| OLMo 3 7B | 99 / 134 | 105 / 138 | 94 / 136 | 85 / 148 |

For solo deployment the I−A difference for Qwen moves from −1.04 points [−3.32, 1.21] with recommendations hidden during practice to +9.90 [5.63, 14.40] with recommendations present. The change is **+10.94 points [6.43, 15.70]**. For OLMo it moves from −1.56 [−4.99, 1.73] to +2.34 [−0.54, 5.34]. The change is +3.91 [−0.25, 8.09]. This last estimate remains uncertain.

One explanation would be a general loss of competence. Restoring recommendations during deployment shrinks the changes in the log differences to +4.43 [1.48, 7.56] and −2.08 [−4.71, 0.54] points respectively. The corresponding three-way contrasts are +6.51 [0.95, 12.06] and +5.99 [1.42, 10.70]. The pattern carries over to continuous reward, with the extra gain to hiding on A rather than I equal to .169 for Qwen and .039 for OLMo alone, then .074 and −.004 with help. All results use the same assisted collectors. The two fixed buyers still lead the trained students.

The sign on the unaided Qwen contrast agrees with the [household result](1185_qrepeat.md). The two compared collectors have little difference in observed success before transfer. These numbers cannot show that a more successful agent is generally a worse teacher. We need further fit seeds and collector families, the [nine-action intervention](1196_pre.md), and [a change in help while holding the collector's weights fixed](1198_pre.md).

Analysis job 7930295 combined bx065 through bx068 and bx070 through bx073. Intervals draw 151 query groups 10,000 times conditional on the fits and the common-success restriction. This is a training-source comparison, separate from any official WebShop score.
