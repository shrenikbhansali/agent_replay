# Replay can revisit a plan before it samples memory

20 December 2026 • [Question before the counts](654_pre.md) · [Counter](../src/manifest654.py) · [Counts and file digests](../results/program/654/summary.json) · [Projection onto the text games](662_results.md)

[Online Continual Learning for Interactive Instruction Following Agents, ICLR 2024](https://arxiv.org/pdf/2403.07548) is an important precedent for this project. In Behavior-IL the agent encounters seven types of ALFRED behavior, one after the other. In Environment-IL the shift is between four kinds of environment. The paper reports success and progress on goal conditions, with both seen and unseen scenes. Its preferred method is CAMA. Its baselines include experience replay, dark replay and MIR. It uses a memory of 500 expert demonstrations, about 2.38% of the ALFRED training population. [A subsequent ACL 2025 paper](https://aclanthology.org/2025.acl-long.1379/) uses ALFRED with a multimodal language model, separate levels of instruction, changes of behavior and environment, a hybrid setting and multiple orderings. State what unit is incremental before comparing an accuracy or a memory percentage.

## The released stream

We checked all 75 individually named training manifests in the [ICLR source release](https://github.com/snumprlab/cl-alfred/tree/7477ad3b72a6fcdf7789d68695db5b4b519c07d8/embodied_split). The [training loop](https://github.com/snumprlab/cl-alfred/blob/7477ad3b72a6fcdf7789d68695db5b4b519c07d8/models/model/seq2seq.py#L72-L81) iterates through the serialized list with one call to the learner per record. We distinguish the trajectory path from the combination of path and instruction index. This check uses no held-out manifests, image features or plans. A repeated path under another instruction remains meaningful language supervision.

| Stream and seeds | Instruction records | Unique trajectory IDs | Adjacent pairs with the same trajectory | Extra references inside 16-row current batches |
|---|---:|---:|---:|---:|
| Behavior, 1–3 | 21,023 | 6,574 | 14,449 each | 13,534 / 13,530 / 13,550 |
| Behavior, 4–5 | 21,023 | 6,574 | 12 / 21 | 124 / 130 |
| Balanced environment, 1–5 | 12,564 | 5,361–5,379 | 4–8 | 52–59 |
| Unbalanced environment files, 1–5 | 21,023 | 6,574 | 5–20 | 56–87 |

Appendix B.2 of the paper lists **five** behavior sequences. Section 5.1 reports three seeds without identifying the individual seeds in that sentence. We can reconstruct each public manifest and make no assumption about which logs underlie the main scores. All 21,023 path-index pairs are distinct and present in every behavior file set. Of 6,574 trajectory IDs, 5,990 have three descriptions. The remaining counts by multiplicity are one with a single record, 145 with four, 156 with five and 282 with six. Since 21,023 minus 6,574 is 14,449, every trajectory in each of the first three orders appears as one consecutive group. In orders 4 and 5 the records are dispersed. A seed comparison across all five would change the grouping of language descriptions as well as the curriculum.

The balanced environment variant also changes the sample. For example, seed 2 shares 9,829 of 12,564 path-index pairs with seed 1, and 4,576 distinct trajectories. Report the population intersection if attributing an effect to order.

## The released ER baseline

The [argument defaults](https://github.com/snumprlab/cl-alfred/blob/7477ad3b72a6fcdf7789d68695db5b4b519c07d8/models/train/train_seq2seq.py#L64-L94) and [ER step](https://github.com/snumprlab/cl-alfred/blob/7477ad3b72a6fcdf7789d68695db5b4b519c07d8/methods/er_baseline.py#L22-L66) allocate half the 32-slot batch to 16 current records, subtracting those 16 from the nominal 500. Older storage is a [reservoir](https://github.com/snumprlab/cl-alfred/blob/7477ad3b72a6fcdf7789d68695db5b4b519c07d8/methods/er_baseline.py#L156-L165) of 484 records. Each current batch triggers 16 updates at the default online iteration factor of one, and its records enter memory afterward. Each update [presents the current set](https://github.com/snumprlab/cl-alfred/blob/7477ad3b72a6fcdf7789d68695db5b4b519c07d8/utils/data_loader.py#L11-L30) with sampled color augmentation. We count a current trajectory once within each full batch, summing all additional references in that batch for the last column above.

Over the flattened behavior stream, under these defaults and counting complete batches only, this gives 21,008 incoming records in 1,313 batches, 336,128 current presentations and 335,872 past presentations. The first batch encounters an empty reservoir. The expected number of distinct base trajectories in the final older reservoir is about 471.13 at seeds 1–3. For a path with multiplicity m among N eligible records and a reservoir of h, the probability of absence is the product of (N − h − j) / (N − j) over j from zero to m − 1. Sum the complement over paths. This is an expectation under uniform reservoir sampling, conditional on the order and assumptions. The authors' realized reservoir and the behavior of CAMA require separate evidence.

## Implication for a language agent

Equal memory capacities do not equalize the number of tasks seen, source demonstrations, presentations or optimizer steps. For our training report those denominators and group requests by both trial and meaning. In particular, a randomly dispersed instruction stream offers many replay opportunities before any memory mechanism is active. First attempts on disjoint trajectories, paraphrase robustness and deliberate revisits answer different questions. Use the same actor and action interface to compare them.
