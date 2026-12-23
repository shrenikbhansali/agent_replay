# 1199 · A small exchange leaves most of the fixed-collector gap in place

[Protocol](1199_pre.md) · [Eligible decisions](1199_inventory.md) · [Original histories](1198_first.md) · [Paired outcomes](../results/program/1199/first.json)

Using the very same OLMo 3 A collector in both deployments yields more opportunities to exchange commands than comparing agents with different earlier training. We exchanged commands where the helped collector took the suggestion and the solo collector chose differently at the same history, with legal actions and a successful continuation observed for each. Qwen3-8B sees the suggestions during practice in all four conditions. Every prompt stays fixed, as does the total number of response tokens across the two fits. Later lessons retain their original histories. The edited lessons do not constitute a newly verified trajectory.

| Environment | Slots exchanged | Distinct decisions | Solo record before | Helped record before | Solo record after | Helped record after |
|---|---:|---:|---:|---:|---:|---:|
| ALFWorld, 212 later goals | 53 / 528 | 48 | 95 / 123 | 60 / 179 | 96 / 151 | 67 / 178 |
| WebShop, 384 later orders | 56 / 930 | 56 | 131 / 135 | 58 / 95 | 119 / 140 | 59 / 95 |

Each performance entry gives **alone / helped**. We average the gain from using solo actions in the helped record and the loss from taking those actions out of the solo record. For ALFWorld the symmetric solo change is +1.42 points [−3.28, 5.92], versus −6.84 [−10.94, −2.49] with help. For WebShop it is +1.69 [−0.36, 3.68] alone and −0.65 [−2.71, 1.40] with help. The deployment differences are +8.25 [2.62, 13.23] and +2.34 [0.14, 4.57]. Secondary outcomes change differently. In ALFWorld the analogous ten-step solo change is −5.42 pp, while WebShop solo reward changes by +.027.

**The original solo gap is still present.** It changes from 16.51 to 13.68 points on ALFWorld and from 19.01 to 15.62 on WebShop. This matters for how we read the [earlier household study](1189_primary.md). The surprise there was that exchanging 21 actions between two different collectors had a large effect. A much larger set of edits between deployments of one agent does not reproduce that result here. These contrasts change which opportunities are eligible. In ALFWorld every edited slot is at the first decision. The exchange does not neutralize all remaining differences in advice use, state visitation or trajectory length.

The 95% intervals resample 36 later rooms or 151 query groups at the first seed. Small observed changes are inconclusive with respect to a zero effect. Three-seed comparisons and a direct test of repeated positions are necessary before interpretation. Analysis 7932840 combines bx106, bx107, bx109, bx110 and bx117–120.
