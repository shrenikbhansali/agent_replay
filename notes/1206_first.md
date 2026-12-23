# 1206 · Seeing the recommendation can teach either response

[Plan](1206_pre.md) · [Held-constant observations](../src/probe1206.py) · [Results for all eight policies](../results/program/1206/first.json) · [Full episodes](1198_first.md). Jobs bx170, bx172–178, analysis 7934425.

We presented the **same learner** with the same observation twice and changed only the suggested action. Both alternatives were legal choices distinct from one another and from the regular recommendation. We sampled them without using their outcomes. A learner following both had to change what it did when the recommendation changed.

The students are the first eight Qwen3-8B adapters from [Study 1198](1198_first.md), reproduced byte for byte. The same OLMo 3 7B collector gathered successful histories with or without memory suggestions. We replayed them on matched tasks. We can reconstruct a genuine memory recommendation even on a history where the collector worked alone. One deployment of the student receives **neither** recommendation and another receives the unmodified recommendation. The last column below gives the agreement rate in that latter deployment.

| Benchmark | Collection | Replay | Follow both substitutions | Follow both when neither matches the solo answer | Agree with real advice |
|---|---|---|---:|---:|---:|
| ALFWorld | Assisted | Visible | 212 / 212 | 100.00% of 183 | 99.53% |
| | Assisted | Hidden | 84 / 212 | 39.70% of 199 | 75.94% |
| | Solo | Visible | 8 / 212 | 3.17% of 189 | 5.66% |
| | Solo | Hidden | 162 / 212 | 75.13% of 189 | 81.60% |
| WebShop | Assisted | Visible | 381 / 383 | 99.42% of 347 | 100.00% |
| | Assisted | Hidden | 281 / 383 | 71.39% of 346 | 99.22% |
| | Solo | Visible | 6 / 383 | 1.15% of 349 | 65.01% |
| | Solo | Hidden | 352 / 383 | 91.45% of 351 | 99.74% |

### What visible replay changes

On assisted histories, displaying advice during imitation raises the probability of following both by **60.38 pp** [50.98, 70.44] in the household game and **26.11** [21.47, 30.96] in the store. On solo histories, the same change lowers the probability by **72.64 pp** [66.67, 78.90] and **90.34** [87.47, 93.07]. These effects have opposite signs. A difference between the effects can exceed 100 points. Use the individual effects to make the magnitudes interpretable.

On WebShop the student imitating solo actions under visible recommendations still picks the real recommendation 65% of the time. It follows both substitutions on fewer than 2% of orders. Agreement with a real adviser can reflect independently reproducing a good choice or different plausibility of the alternatives. It cannot resolve responsiveness on its own.

### Limits

The intervention is the first decision on 212 development games and the first listing page after a common search on 383 of 384 development orders. On one order the helper made no recommendation to replace. Illegal responses to substitutions occurred on at most 0.27% of presentations in any condition. Every later step and all live rewards are measured separately. An alternative suggestion could be better or worse. A response change need not help. The solo-answer subset changes with the policy and is a sensitivity only.

The intervals use 10,000 paired room or query-group draws conditional on these fitted adapters and this collector. ALFWorld and WebShop are independent task sets. They share a recipient family and a fixed training rule. Further seeds, recipients, a no-update control and the [within-update exchange](1207_pre.md) are necessary for generalization and attribution.
