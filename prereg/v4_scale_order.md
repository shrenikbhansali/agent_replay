# Does the hidden order replicate beyond the two original instruction readers?

27 December 2026. The archived Zephyr results and the first paired Qwen3-8B and OLMo 3 7B outcomes are known, including the aggregate cancellation and shifts on external answers. Those results motivate this additional test. No outcome from the new DPO fits is known. Some of these models have generated proposals, acted as readers or been used as controls in other studies.

## Fixed experiment

Use the [exact natural comparison design](v4_hidden_order.md), including the original 16,384 H4 training rows, their prompts and physical order within each optimizer update. Use the original 512 updates, batch size 32 pairs, rank-16 LoRA, alpha 32, no adapter dropout, maximum learning rate 0.00005 with the original schedule, clipping and DPO beta 0.05. The only contrast within a reader and seed is the direction of the tied training comparisons. Keep all strict labels. Start with paired seeds 143101 across **all** feasible readers. Follow with seeds 143102 and 143103 and a common symmetric half-label arm where possible. Do not select a reader because its effect appears favorable. A single training pair supports a conditional statement about the two checkpoints. The original historical fits and the first two modern readers retain their separate evidence status.

| Name | Initial weights | Reason to include |
| --- | --- | --- |
| q314 | Qwen3-14B | A larger relative of Qwen3-8B |
| o332 | OLMo 3.1 32B Instruct | A larger relative of OLMo 3 7B with additional changes |
| gr8 | Granite 3.3 8B Instruct | Separate model and tokenizer, scaled output logits |
| ms24 | Mistral Small 24B Instruct 2501 | Larger independently trained instruction system |
| phi14 | Phi-4 | Separate fused attention and feed-forward projections |

Use the installed instruction templates, no source metadata, and disable optional reasoning on Qwen. Match the previous boundary of up to 512 tokens of prompt and 1,024 total tokens, reporting clipping and exact equality of tokenizations between the two models within each related family where available. Some systems can have different templates even with the same vocabulary. Apply the adapter to attention and feed-forward projections. For Phi-4 use the fused QKV and gate/up modules at rank 16 in place of the corresponding split projections. Account for Granite's scale in every forward operation, including gradients. Compare the scoring procedure to an unpadded native forward on 24 fixed reference and 24 post-fit answers of varying length, with a strict maximum difference of 0.05 nats per token on those example means. Flag failures and report any revised implementation separately. Keep the training sign, order, initialization, numerical checks, model and file identities for each reader.

## Outcomes

Reuse the exact H4 and [external](v4_hidden_external.md) panels and winner definitions. For each response use the total conditional log likelihood difference relative to that reader's own starting weights. Hold the assignment of authors, aliases and predicted exposure direction fixed across readers. Give all four panels, including ties, aggregate strict accuracy, the 881 and 806 uniquely resolved strict strata, the training-predicted side on both external banks and agreement with decisive Arena votes. Report ordinary raw likelihood and length-normalized comparisons as controls, including failures. Use the same paired prompt and training seed resampling as the original natural replication. Report seeds separately. Do not pool the readers as independent samples from a population.

* Primary direction per reader is that the higher-credit source gains on **both** external panels and that the earlier answer gains on exact H4 strict pairs, all original minus reversed. A directional replication requires positive signs across all three measurements on all three paired fits. A resolved three-endpoint result for a reader additionally needs strictly positive lower 97.5% bounds on both external panels and a positive lower 95% bound on H4 strict. Interpret these as per-reader decisions. For a simultaneous claim across five extra readers use additional bounds at 99.667% for all fifteen outcomes and require complete coverage.
* Cancellation is a separate descriptive question. Give the individual earlier-correct and later-correct strict accuracy changes and their weighted mean. Show the change after balancing the two groups. Do not equate a small estimate or a nonsignificant difference with proof of equivalence. Show the distance between the conditionals and the aggregate.
* Report the vote difference without assuming the earlier side is intrinsically worse. Do not change a priority rule on the basis of held-out votes. Interpret task accuracy, human choice and source preference separately.

No claim of scaling in isolation follows. Generations, optimizer paths and instruction formats may differ. Any model with missing, failed or resource-limited runs remains in the inventory with that status.
