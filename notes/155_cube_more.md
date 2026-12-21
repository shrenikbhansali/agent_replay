# All joint menu assignments beyond the original 1B

CPU 7778282 and 7778308 for SmolLM2 1.7B. CPU 7778350 and 7778351 for OLMo 2 7B. Each covers 18 histories and 1,124,352 decisions divided into 4,608 request-by-history instances. Use the six Unrelated histories within each for the primary comparison. At each model nine H100 and nine H200 jobs. GPU seconds 1,964 and 5,663 respectively. All reader weights are inherited from the original studies. [Design](155_cube_pre.md), [7B outcomes](../results/cl/cube_olmo7/rates_means.csv), [1.7B outcomes](../results/cl/cube_smol17/rates_means.csv), [7B score shifts](../results/cl/shift_olmo7/support.csv), [1.7B score shifts](../results/cl/shift_smol17/support.csv).

Each entry below is J244 for all combinations of 81 matched live, 81 unrelated, 81 review and ordinary, except the final columns giving J5 and matched key identification. Terms and interpretations follow [1B results](155_cube_1B.md). Percent, 256 requests per corpus per split. Direct includes the review shortcut. Two rotations includes original. S uses the three inverse probes. Correlation uses the balanced sum without matrix inversion. Both use the corresponding calibrated score gaps.

| Model, corpus | Raw | Direct | Rotations | S | Correlation | Nine probes | Rot. J5 | S J5 | Stale keys with S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.7B CLINC |28.5|30.9|55.3|62.9|63.5|63.4|65.6|65.5|68.2% of 242|
| 1.7B BANKING |32.6|34.9|48.0|59.5|58.5|60.2|62.1|61.6|61.0% of 251|
| 7B CLINC |39.2|41.0|50.3|67.4|67.4|69.0|69.8|69.7|77.0% of 274|
| 7B BANKING |24.2|25.3|42.2|65.0|65.9|66.0|67.5|66.7|71.3% of 411|

The consistency advantage over decoding actions holds in all four settings here. In the restricted setting each successful choice of a single field yields the correct live result on all 81 assignments automatically. The contrast is between accuracy per action and consistency of one rule for future actions. There is no evidence from this table that inversion is necessary. The balanced sum is simpler and competitive. On stale prompts the lexical method is tied with inversion on 7B BANKING (71.3) and even ahead on 1.7B BANKING (61.8). These are not demonstrations that the recovered information was learned in the old training session. Study 165 changes that with randomized conventions and shared text.

