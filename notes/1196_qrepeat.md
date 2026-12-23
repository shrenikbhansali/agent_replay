# 1196 · Changing nine WebShop action targets

The [prospective comparison](1196_pre.md) repeats the [ALFWorld experiment](1189_primary.md) in a second simulator. We took 138 WebShop orders solved by both OLMo 3 buyers, selected ten slots per order, and swapped nine actions at identical histories where exactly one buyer followed the recommendation. We used both original and edited logs to train new Qwen3-8B buyers with visible advice. Each edited buyer sees the same inputs as its unedited counterpart. Each original choice led to a full-reward purchase by its collector. Later examples still use their original histories, so the edited sequences are individual lessons, with no claim of successful stitched trajectories.

The entries are full-reward purchases among 384 **other** development orders, alone / with recommendations. I learned without advice and A learned with advice before collecting. Both received recommendations during this collection.

| Seed | I original | A original | I with A actions | A with I actions | Symmetric solo effect in pp |
|---|---:|---:|---:|---:|---:|
| 119101 | 116 / 164 | 78 / 159 | 110 / 166 | 85 / 160 | 1.69 |
| 119102 | 138 / 171 | 111 / 165 | 135 / 169 | 125 / 169 | 2.21 |
| 119103 | 111 / 159 | 113 / 167 | 96 / 156 | 124 / 167 | 3.39 |

The average of the gain on A histories and the loss on I histories is **+2.43 pp** [0.48, 4.58] without recommendations, +0.35 [−0.58, 1.16] with them, a difference of +2.08 [0.09, 4.31]. Native solo reward changes by +.0364 [.0090, .0688]. The individual effects on unaided purchases are +2.78 [0.09, 5.45] on A and +2.08 [−0.50, 5.07] on I, oriented toward the I actions. The original I minus A gap is +5.47 [−0.26, 11.14], the edited gap +0.61 [−6.81, 7.38]. There is no reliable reversal or guaranteed ordering of the original logs.

The paired intervals use 10,000 joint draws of 151 query groups and three fit seeds, conditional on the training histories and these collectors. They do not account for [numerical variation](1197_qnative.md) in the original fits or multiple development analyses. The action intervention is smaller than in ALFWorld. Its interpretation depends on comparisons to matched action edits without recommendations, changes in the replay display, and [advice toggled on a single collector](1199_pre.md).

[Aggregate results](../results/program/1196/qrepeat.json) from analysis 7931647 after the twelve independently checked fits. Rebuild with `python src/report1196.py qrepeat bx066 bx071 bx075 bx090 bx092 bx076 bx077 bx078 bx079 bx099` in the study environment.
