# Does changing presentation only at the decisions explain the public-list effect?

31 December 2026 UTC. Exploratory fork from [the independent design reviews](../reviews/v4/branches/). The protected paper and recognition-2 stay frozen. This is a distinct test of the existing GenSelect training pipeline. All original and reflection endpoints are known. No new student outcomes have been collected. This does not depend on the same-step inference result. It tests whether any split, including the first, can account for a real-list association.

## Estimand before fits

Use the [2,048 training lists](v4_wild.md), the original [reflection within passing slots](v4_pass_order.md), and the 139 previously evaluated multiway questions among the 640 old questions with a single passing proposal. The multiway stratum was selected after seeing earlier results and has a large baseline shift. Restrict the pilot to this stratum. Never present it as a fresh replication, an estimate on incoming traffic, or a beneficial change.

For each solution token including termination, track the passing indices consistent with the logged prefix. Mark a split if those indices offer multiple next tokens. A mark is defined by the analyst, never shown to the writer. The earlier audit gave 1,068 marks, of which 315 are later splits. Earlier display changes move the chosen text on only 690 ties. Movement is not required for inclusion here. Keep all examples, target sequences, step ordering, optimizer settings, token denominators and loss weights unchanged. Verify the archive, original enrollment, prompt digests, reflection and masks. Make the rendering that contributes a loss the only treatment.

| Arm | Source at split | Source elsewhere |
|---|---|---|
| logged | recorded | recorded |
| split | reflected | recorded |
| rest | recorded | reflected |
| full | reflected | reflected |

Recompute both endpoints in the same runner. A prompt identical between renderings may share its computation. Apply one summed cross-entropy per token, with the common divisor over the same four training rows. Check that the sum of split and rest objectives reproduces logged plus full at fixed weights and that later-only marks are empty on all 509 single-split lists. Require synthetic gradient checks and a real paired forward/backward check before the pilot. Freeze code, rerun the original training input checks and compare initialization hashes across arms. Use the original paired seeds 162101–162103, Qwen3-8B and OLMo 3 7B. Use H200 GPUs, one epoch of rank-16 adapters. Every arm uses the same order and fitting code. Evaluate the two extreme placements with unconstrained greedy decoding, cap 1,536, no filtering. Use the original boxed-number matching rule, record missing answers and truncation, and report absolute accuracy in each order.

Let G be the accuracy gap with the one passing proposal first minus last. D = G(rest) − G(split) measures whether exchanging only split contexts moves the gap more than exchanging only their complement. Also report W = G(logged) − G(full) and all four changes holding one factor fixed. Report the full table even if W is weak or reversed. No effect ratio or mediation claim. Resample evaluation stems and paired seed indices independently in 10,000 crossed bootstrap replicates per family, seed 257102. Report descriptive 95% intervals and the three paired estimates. No inference over training banks, only three fits per condition.

## Stop rules

Before training, use the archived per-question, per-seed gap differences for logged versus reflection on these 139 questions. Center the paired differences and resample seeds and questions as above. Simulate the one-sided detection probability of a positive 95% lower bound under shifts of zero, 3 pp, half the earlier shift and the whole earlier shift. Use centered bootstrap errors for future point estimates and the fixed lower quantile of that same error distribution for interval width. Check the sensitivity to 1.5 times the noise. These are planning scenarios assuming the same variation for a new contrast. They cannot estimate new-arm variability directly. Require at least 80% under the whole earlier shift in each family at nominal noise to release this limited pilot. A three-point pilot is not the goal. Revisit the design if it cannot detect even a large contribution.

A strong development signal requires W and D both positive with positive lower bounds in each family, positive D in every seed, and the split effect positive holding the other factor fixed at each level. If D reverses with upper bounds below zero, prioritize conditioning histories outside the split. If neither comparison is decisive, report uncertainty. A difference between split and rest is a comparison of two interventions. It cannot identify a unique explanation for the change in a nonlinear trained system. No permission for a scale-up, later-only trial, native replay or confirmation follows from this pilot.
