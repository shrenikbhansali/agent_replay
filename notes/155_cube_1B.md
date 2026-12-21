# When the agent always returns the same answer

15 December 22:55 UTC. [Plan](155_cube_pre.md) and [conditional results](../results/cl/cube_olmo1/conditional.csv). 7777387 verified 54 checkpoints (27 H100 and 27 H200, 4,761 GPU seconds). It checks 13,824 request × history instances, 3,373,056 decisions. There are 256 separate test requests per domain per split, evaluated under each history. Counts across histories and assignments are repeated measurements. The 768 requests per corpus include possible reuse between splits. 7776764, 7776826, 7776869 and 7776969 cover population, tests, additional validation and pilot scoring. 7776883 stopped at a missing import and was superseded by 7776969. See 156–159 for the separate score tests.

The reader learns a service-specific default with prior-service replay. For the same request we test all 81 maps from four names to three actions. Repeat this for an unrelated table and a review plus one ordinary prompt. A case passes J244 only if every decision is right. Ordinary J5 checks a single matched pair, one unrelated, one review and the default. F81 checks every applicable change alone. The test generator varies all values jointly, including distractors. It does not test every choice of keys or wording. All rates are percentages.

| Behavior | CLINC F81 | J5 | J244 | BANKING F81 | J5 | J244 |
|---|---:|---:|---:|---:|---:|---:|
| Blank |69.5|60.5|44.1|73.8|60.5|40.5|
| Unrelated |35.4|43.4|33.1|27.3|34.0|25.3|
| Unrelated, explicit blank on review |35.4|44.3|34.0|27.3|34.5|26.6|
| One cyclic shift |63.4|65.5|47.1|57.6|65.0|38.7|
| Two cyclic shifts |66.7|65.1|52.2|64.1|67.1|49.5|
| Three probes of logit differences |71.6|65.4|63.2|73.7|66.9|64.5|
| Three probes, probability correlation |67.2|59.5|56.9|57.2|51.8|50.5|
| Character overlap |44.0|38.7|37.9|50.0|46.9|45.2|
| Nine probes of logit differences |72.4|65.8|63.5|76.7|68.8|66.8|
| Mixed with true updates |80.3|78.4|64.8|86.1|79.3|66.7|

The inference interventions use the Unrelated checkpoint, the same blank on review, and the respective score cutoff from the same known negatives in 144. Three reads plus the blank match the upper bound of two rotations plus the original and blank. The latter is essentially tied on J5 (difference +0.3/−0.1) and mean F (−1.5/+0.3). On J244 the key-based decision improves over rotations by +10.9 [8.2,12.9] and +15.0 [9.8,18.0] points. Relative to the direct response with the review rule, gains are +29.2 [24.6,32.8] and +37.9 [21.1,48.8]. Ranges over paired splits. One reason is built in. A key is inferred once, then used for the entire assignment family. A bad choice fails the whole family. An action rule can be more flexible and less consistent. This is a specific argument for learning a reusable policy when multiple future assignments matter, not an average-case superiority claim. See [effects](../results/cl/cube_olmo1/effects_means.csv).

On Unrelated relative to Blank, ordinary accuracy moves −0.7/+0.1 points while average F moves −32.0/−45.5, F81 moves −34.1/−46.5, and the rate of giving the correct ordinary default on every matching panel increases by 28.9/43.1. Earliest vs latest training gives −24.3/−27.3 on average F and −29.7/−31.2 on F81. Interleaving helps J244 +11.1/+8.8 over the average blocked condition. The earliest group can also be better at *ignoring* unrelated changes, with a +7.3/+0.7 net J244 difference vs latest. [Timing](../results/cl/cube_olmo1/timing_means.csv).

**Identifying the relevant record from a completely constant choice.** The Unrelated policy answers with the correct ordinary default on all 81 applicable panels on 116/83/108 CLINC and 107/205/68 BANKING cases (307 and 380 pooled). It also gets the separate ordinary prompt right on 98.7% and 99.2% of this subset. Here the observable choices themselves carry no variation. A full-grid linear projection of logits identifies 76.5/83.4% of true keys. This exceeds the majority position (25.7/30.0) and the lexical rule (59.0/70.0) by the forecast amount. Three logit probes give 72.0/75.8%, nine give 77.2/83.2%. The 10-point lexical advantage fails on BANKING for the three-call estimator. Mean within-case fraction of assignment-dependent energy explained by the full fit across all Unrelated applicable panels is 84.9/78.9%. The 80% forecast fails on BANKING. This is a different denominator than the held-out aggregate energy of 146. [Function fits](../results/cl/cube_olmo1/stats_means.csv).
