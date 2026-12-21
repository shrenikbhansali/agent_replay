# Same scores, different self-supervision

[Forecast and grouping rule](190_balance_pre.md), [verification code](../src/cl_balance_probe.py), [OLMo 2 1B](../results/cl/balance_probe_olmo1/pooled.csv), [7B](../results/cl/balance_probe_olmo7/pooled.csv). CPU 7786203 verified the generator and gradients. CPU 7786208 evaluated all 360 ordered choices of four of the six permutations, together with their shifts by one modulo three, using the current model on held-out prompts. Equal weight per request and history. Every assignment was evaluated in each grouping. The 360 designs are repeated measurements on the same models. There are three splits (11, 23 and 47), four histories within each and 256 requests per split.

|OLMo 2|Grouping|Right entry|Mass on truth|Max mass|Positive local step|Strict right|
|---|---|---:|---:|---:|---:|---:|
|1B|Balanced|62.69|54.04|66.84|99.25|67.08|
|1B|Crossed|36.68|35.61|87.62|73.70|34.02|
|1B|Centered|64.89|55.05|67.18|99.24|69.93|
|7B|Balanced|72.01|61.54|69.48|98.62|75.19|
|7B|Crossed|41.88|40.44|87.78|73.43|35.95|
|7B|Centered|73.09|62.07|69.84|98.62|77.15|

All numbers in percent. Right entry is MAP identification under the model's conditional distribution over consistent responses. Positive local step is the fraction of incorrect greedily predicted output positions whose true vs chosen margin would improve under an independent gradient step on the logits. An uncertain target can suffice for such a step merely by reducing the current top probability. This diagnostic alone cannot show that a LoRA update will change the decoded choice. Strict uses only requests acquired and subsequently always answered with the default in all four histories (231 requests at 1B, 306 at 7B).

The initial posterior contrasts Balanced minus Crossed are +30.25, +14.24, +33.53 at 1B and +28.65, +33.79, +27.93 at 7B. Balanced beats Crossed in each split. The effect also holds for predictions using the subpopulation in which one model, by itself, only gives the usual answer (60.28 vs 32.46 at 1B and 70.53 vs 35.89 at 7B). Crossed is overconfident on average. Subtracting the mean action logits nearly eliminates these differences. The comparison shows that conditioning on a different constraint over fixed prompts can make model-imputed targets much better or much worse. Report training separately.
