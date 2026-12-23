# 1207 · A large behavioral effect can leave the win rate almost intact

[Plan](1207_pre.md) · [Exact decisions](1199_inventory.md) · [Paired results](../results/program/1207/first.json) · [Independent program test](1208_first.md). Qwen3-8B at one seed per environment, using successful OLMo 3 7B trajectories. These task sets come from training partitions. Both logs are in the same fit here.

At 48 distinct household starts the same collector had succeeded twice, going to the recommended location in one rollout and taking another valid action in the other. We changed which action the next agent was asked to produce when shown the recommendation. Five extra presentations of these starts give 53 changed slot pairs among 528. In WebShop 56 of 930 pairs changed, each at a distinct decision after the first search. All other training examples and their histories are intact.

Every optimization step has exactly the same ordered input tokens and the same multiset of target tokens within each pair of presentations. ALFWorld has 1,056 actions in 132 steps, 540,313 prompt and 8,257 response tokens. WebShop has 1,860 actions in 233 steps, 1,311,721 prompt and 17,775 response tokens. Padded training tokens differ by 22 and one respectively. The permissive action histories establish that both choices occurred in a successful rollout. No guarantee about an edited trajectory follows from this observation.

| Result | Original association | Reversed | Difference in points [95% interval] |
|---|---:|---:|---:|
| ALFWorld follows both arbitrary suggestions | 212/212 | 92/212 | −56.60 [−66.82, −47.28] |
| ALFWorld independent success | 101/212 | 108/212 | +3.30 [−2.36, 8.85] |
| ALFWorld assisted success | 201/212 | 197/212 | −1.89 [−4.95, 0.54] |
| WebShop follows both arbitrary suggestions | 380/383 | 273/383 | −27.94 [−32.66, −23.44] |
| WebShop independent success | 138/384 | 137/384 | −0.26 [−2.31, 1.69] |
| WebShop assisted success | 171/384 | 164/384 | −1.82 [−3.44, −0.47] |

A single student sees the same public observation under each of two different, feasible alternatives to the normal suggestion. It counts as following both only if it chooses each when separately recommended. For shopping we supply a standardized search and one order has no suggestion at this decision. In the two success measurements the student issues its own search, all 384 requests count and the helper gives its original advice when activated.

**The first behavioral prediction passes at this seed.** Agreement with genuine advice goes from 100% to 65.09% on ALFWorld but stays high in WebShop, from 100% to 97.65%. The difference between independent and assisted success shifts by +5.19 [−0.52, 10.80] and +1.56 [−0.85, 4.14] points. Those intervals include zero. At equal deployment weights the net effects are +0.71 and −1.04 points. Neither estimate supports a practical win from replacing supervised actions. Some costs do move. For example, household success within ten commands rises by 9.91 [5.35, 14.95] points for independent deployment and falls 3.77 [0.44, 7.73] with assistance.

A change in willingness to follow arbitrary advice may have a larger effect when advice changes at deployment. [Study 1210](1210_pre.md) tests precisely that possibility by substituting one suggestion and restoring normal help through termination. The unmodified [base model](../results/program/1206/base.json) already follows both alternatives on 179/212 and 320/383. The original association raises an existing tendency and a reversal can suppress it.

Analysis 7936353 used jobs 7934197, 7934251, 7934253 and 7934255 in bx182 and bx184, each with a separate CPU check. Job 7934207 in bx183 failed at initialization and produced no rollout evidence. Intervals come from 10,000 paired draws of later rooms or query groups and are conditional on training. Repeats and other controls remain essential.
