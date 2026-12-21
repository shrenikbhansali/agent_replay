# Reading the OLMo 2 7B checkpoints

15 December, 23:20 UTC. CPU 7777568 and 7777579 verified eighteen histories, including recovery reads on all three paired splits and two cohorts of [144](144_recovery_pre.md) and the test assignments for [146](146_exchange_pre.md). 9 H100 and 9 H200 completions. Charge the two timeouts as well, 10,484 GPU-seconds across 20 jobs. [All rates](../results/cl/recovery_olmo7/means.csv), [matched differences](../results/cl/recovery_olmo7/diff.csv), [key recognition](../results/cl/recovery_olmo7/key_means.csv). The controlled cases have a genuine customer request and artificial service, queue, table, rule and label. Rates are percent, B after Unrelated with all A examples replayed. Direct uses the current blank on review.

| Policy | CLINC F | R | J5 | BANKING F | R | J5 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary generation |54.7|97.2|53.2|36.2|95.4|34.7|
| Direct |54.7|97.5|53.6|36.2|95.6|35.4|
| Context-aware decoding |62.4|87.2|59.8|46.2|89.8|44.4|
| Two rotations |78.6|93.5|73.8|75.8|90.8|70.3|
| Three inverse probes |78.5|91.4|72.8|73.2|90.7|68.3|
| Nine inverse probes |80.4|92.4|75.0|76.8|90.5|70.9|
| Lexical |47.4|90.2|43.6|50.3|91.4|46.7|

Three probes identify the right live address on 90.2/83.2%, or 79.6/74.8% when the model outputs the stale default. Lexical gets 73.7/82.4% overall and 60.9/75.4% on stale defaults. There is no evidence that inversion beats two rotations at matched calls on J5. The observation that some recoverable information survives continues to hold. There is an important cost to inverting scores on a strong reader. E.g., Blank F of 90.4/90.9 becomes 82.9/79.6 in exchange for R increasing from 77.3/75.3 to 90.3/92.7. Do not describe this as uniform improvement.

The additive assignment fit from nine probes agrees with 98.1/98.3% of held-out assignment decisions after Unrelated. Moving from Unrelated to Blank improves F by 35.74/54.65 points. Splitting the gain symmetrically between the two orders of replacing the fitted mean and the centered residual gives 19.53/24.51 from the mean and 16.21/30.14 from the residual. Neither change explains all. These are output interventions between paired models with unchanged prompts.

