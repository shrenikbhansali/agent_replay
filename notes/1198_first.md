# 1198 · The collector wins more and its student can learn less

The same OLMo 3 7B model used its earlier successes as a memory aid in one deployment and worked without recommendations in another. We collected two sets of actual executions from the **same weights**. This tests the role of receiving advice during collection. Earlier studies [1185](1185_qo.md) and [1191](1191_qrepeat.md) had changed the collector's prior training instead.

[Design](1198_pre.md) · [Paired collections](../results/program/1198/acquire.json) · [Eight fresh fits](../results/program/1198/first.json) · [Analysis](../src/report1198.py) · [Alternative actions](1199_pre.md)

### Immediate and later success are different outcomes

With recommendations the collector solved **113 of 120** ALFWorld goals versus **68** alone, a gain of 37.50 pp [27.96, 47.11]. It gained 47 wins and lost two. On WebShop it solved **147 of 384** orders versus **105** alone, a gain of 10.94 pp [7.20, 14.78]. It gained 54 and lost 12. Use all requests for these estimates.

Next we kept the intersection of successes, 66 games and 93 orders. Each Qwen3-8B student received 528 household commands or 930 shopping actions and made 66 or 117 updates. Each row with assistance during collection has a matching row without assistance on the **same successful tasks**. The same pair of logs appears twice, once per replay condition. A replayed recommendation can be reconstructed from the public interaction even if the collector did not see it. Students had no access to the collector's weights. Every fitted student acted twice on each later task.

| Environment | Collection | Replay | Solo wins | Helped wins | Solo / helped secondary score |
|---|---|---|---:|---:|---:|
| ALFWorld, 212 games | Assisted | Visible | 60 | 179 | 50 / 127 |
| | Solo | Visible | 95 | 123 | 54 / 57 |
| | Assisted | Hidden | 159 | 156 | 112 / 89 |
| | Solo | Hidden | 111 | 192 | 55 / 111 |
| WebShop, 384 orders | Assisted | Visible | 58 | 95 | .287 / .419 |
| | Solo | Visible | 131 | 135 | .620 / .622 |
| | Assisted | Hidden | 97 | 108 | .416 / .463 |
| | Solo | Hidden | 112 | 116 | .513 / .516 |

The secondary score is the number of wins in ten commands for ALFWorld and mean native reward for WebShop. Failures stay in the denominators. A deterministic buyer in the [earlier comparison](1191_qrepeat.md) solves more orders than any student here.

### What changes if advice is omitted from the record?

The table gives assisted minus solo collection on later students' success in percentage points. The final column subtracts the visible contrast from the hidden contrast. A positive number means the student benefits more from removing recommendations on an assisted log than on the same agent's solo log.

| Deployment | Visible replay | Hidden replay | Change |
|---|---:|---:|---:|
| ALFWorld alone | −16.51 [−24.89, −8.61] | +22.64 [14.67, 31.22] | +39.15 [28.10, 50.24] |
| ALFWorld helped | +26.42 [17.89, 34.48] | −16.98 [−23.04, −11.44] | −43.40 [−53.61, −33.19] |
| WebShop alone | −19.01 [−23.87, −14.36] | −3.91 [−7.57, −0.51] | +15.10 [10.54, 19.85] |
| WebShop helped | −10.42 [−14.54, −5.99] | −2.08 [−5.64, 1.42] | +8.33 [2.70, 13.83] |

ALFWorld reverses the ranking. On WebShop the assisted log remains worse alone. Removing the replayed recommendation raises solo reward by .128 on the assisted log and reduces it by .107 on the solo log, a difference of .235 [.185, .285]. The observed machine agreement is striking. Of 331 recommendations offered on assisted shopping records the collector followed all 331. On solo records it happened to choose 89 of 370. In ALFWorld the [inventory](../results/program/1198/inventory.json) records 209 matching choices out of 525 offers versus 30 of 528. These counts describe the exposure, with no claim that matching actions fully explain the subsequent differences.

### Interpretation

* The first forecast holds on both datasets at the first seed. A student seeing visible recommendations performs worse alone when it imitates the assisted collector. Compare the two records as the agents experienced them and the solo differences are −24.06 pp on ALFWorld and −14.06 pp on WebShop.
* The comparison at fixed successes isolates differences in the experience, without estimating the value of the many additional wins. The logs differ in action choices, states reached, repeated positions and input lengths. In particular there are 22 versus 143 repeated shopping positions in the assisted and solo records. Estimating the overall value of collecting with help requires the unequal-volume logs as well.
* Within each individual history the targets, training order, starting weights and schedule are identical across replay displays. No WebShop lesson required shortening. The two collections and eight fits passed independent CPU verification. Fits use [deterministic training](1197_strict.md). The 95% intervals use 10,000 paired draws of 36 later rooms or 151 query groups and are conditional on one training order, one OLMo collector and first-fit Qwen students. No official test was used.

Analysis 7932747 combines bx106, bx107, bx111, bx112, bx109, bx110, bx113 and bx114. The prespecified repetitions, alternative-action exchanges and [continuing learners](1203_pre.md) should be reported separately.
