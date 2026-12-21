# External source selection on the first split

16 December 10:54 UTC. CPU 7789476 and 7789477. [Protocol](206_ground_pre.md) · [initial findings and limits](206_pipeline.md). Full budgets unchanged. Only seed 301. Score is selecting one of the target sessions on the 600 external DolphinBench questions. Source must be in the top four, limiting absolute success to 50.67%. All request permutations are paired. Natural uses the upstream order. Pooled sums scores across the four rotations. Every requires a hit for each of the four separately. Values in %.

| 7B | Mean single display | Natural | Pooled | Every |
|---|---:|---:|---:|---:|
| Position-balanced training |31.87|30.00|35.17|19.50|
| Then random order |30.75|34.67|33.67|17.83|
| Then always first |15.08|28.33|27.17|0.33|
| Practice from guessed labels |13.25|12.83|13.83|0|
| Practice from votes |18.92|22.67|19.67|7.17|
| Practice from pooled scores |25.12|24.33|26.17|14.00|
| Consistent choice loss |28.46|28.33|28.50|18.83|
| Supervised replay |34.00|33.83|36.33|23.50|
| Always first in both stages |13.21|27.83|12.67|0|
| Then consistent choice |13.12|15.83|11.67|0|

A 7B model that had learned to rerank recovered 13.38 points averaged over positions after unlabeled consistency practice. However, it was also correct on 27.17% just by pooling before the practice and the natural display showed no improvement. Using the first item mechanically gets 27.83% there. Replay with labels is strong. In the absence of acquisition the practice did not lead to successful reranking. Neither did it improve performance materially at 1B, which stayed near 13.2% averaged over displays. Original inputs come from real public benchmark tasks, with separate training and test sources. All new interventions on their ordering are experimental.

[7B all conditions and subsets](../results/cl/ground_olmo7_first/scores_mean.csv) · [1B](../results/cl/ground_olmo1_first/scores_mean.csv).
