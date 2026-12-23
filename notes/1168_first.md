# 1168 · A successful teacher is compatible with an independent successor

[Original plan](1168_pre.md) · [Verified report](../results/program/1168/first.json) · [Qwen result](1168_qwen.md) · [Interaction observed in discovery](../results/program/1185/discovery.json)

The central forecast was that the OLMo 3 7B agent solving 100 assisted collection games would teach a better independent successor than the one solving 113. This prediction did not hold consistently. Both collectors used identical support at collection. The histories cover the 95 goals they both solved. The first agent practiced independently (I) and the second always saw suggestions during its own imitation training (A).

### What transferred to fresh models?

In the original comparison, no suggestion was displayed in imitation. For an OLMo successor, I minus A was +2.67 percentage points of unaided success on 212 later goals [−5.23, +11.64] over three fits. The seed-specific counts were 117 versus 95, 102 versus 102 and 96 versus 101. Deployed with help, those same learners did worse on I, with a mean difference of −12.58 [−18.15, −7.83]. At the first seed, I minus A for unaided performance was −4.72 [−9.52, 0.50] on Phi-4 and −3.77 [−9.85, 2.59] on Qwen3-8B.

The more consistent result was a change in what each learner could do on its own when trained on the **same actions**. The table uses the first seed, 116801. Each cell is the number of successes in 212 games, first alone and then with help. The final columns are the effect of omitting suggestions during replay in percentage points, averaged over the two logs.

| Recipient | I log, omit | A log, omit | I log, show | A log, show | Omit gain alone | Omit gain with help |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 117 / 112 | 95 / 136 | 79 / 133 | 48 / 142 | +20.05 | −6.37 |
| Phi-4 14B | 147 / 112 | 157 / 131 | 88 / 154 | 54 / 165 | +38.21 | −17.92 |
| Qwen3-8B | 184 / 162 | 192 / 185 | 120 / 185 | 56 / 192 | +47.17 | −7.08 |

The larger omission gain on A than I is +4.25 [−7.32, 15.42] for OLMo, +20.75 [11.17, 29.49] for Phi and +33.96 [23.46, 45.31] for Qwen. These are *discovery* contrasts motivated by the observed table. The [replication plan](1185_pre.md) separates additional fits. The teacher whose experience appears to teach less independence when replayed with its hints can become useful when replayed without them.

### What happened to the original collectors when they kept learning?

Each starting OLMo adapter got a new optimizer and the same 95 updates. In each updated row, hints were hidden during replay. The initial 120 probes are an old development population for tracking retention. The learners never practiced on those goals as part of this update.

| Starting weights | New history | Later alone / 212 | Later helped / 212 | Old probes alone / 120 |
|---|---|---:|---:|---:|
| I | No update | 181 | 176 | 107 |
| I | I | 193 | 160 | 105 |
| I | A | 199 | 192 | 111 |
| A | No update | 107 | 200 | 68 |
| A | I | 170 | 175 | 96 |
| A | A | 163 | 187 | 104 |

Both updates of A improved its unaided competence on the two populations at a cost in assisted success. On the later goals the unaided effect of I minus A histories averaged across the two starts was +0.24 points [−3.17, 3.64]. The starting weights made a larger difference, +13.92 [8.82, 18.80] for I minus A, even after updating on the same data. The assisted effect of I minus A histories was −10.38 [−13.76, −6.35]. A weaker claim than “success harms learning” fits these outcomes. Support can change how a successful agent acts, how its records transfer, and which part of the behavior remains available to a future learner.

These are training-source games disjoint by scenario and room from the 120 collection starts, with prior exposure to many room layouts elsewhere in development. Paired 95% intervals resample 36 rooms, jointly with fit seeds where multiple fits exist. The inferences condition on a particular pair of collectors and on common success. All-success collections, the reverse donor transfers and alternative display rules are separate checks.

22 fits or frozen starting conditions, each verified by separate simulation replay. Analysis job 7927494 ran `src/report1168.py first bx001 bx002 bx020 bx021 bx025 bx026`. Job 7927499 ran `src/report1185.py discovery` on the same manifests.
