# What remains after matching retrieval during practice and deployment?

20 December 2026 • [Selection register](../BENCHMARK_AUDIT.md) · [Loader audit](643_results.md) · [New task order](647_pre.md)

## A close precedent for the most conspicuous result

[Retrieval-Augmented LLM Agents](https://arxiv.org/pdf/2603.18272), §§4.1–4.5 and Table 4, trains a LoRA policy with retrieved trajectories. It compares ordinary LoRA, adding retrieval at deployment and training with it. It also considers empty, weak, mismatched and self-generated experience. ALFWorld and ScienceWorld are evaluated with both the familiar task types and a custom difficulty separation. In ALFWorld, simple placement, cleaning and lamp use are the earlier families, with 73 evaluation examples. Cooling, heating and repeated placement are the harder families, with 61 examples. This differs from the [Evolving-RL split](606_results.md) we used in the first arrival study. A paper about aligning the training and inference contexts would face a direct novelty objection.

The revised test uses both partitions, fresh initial fits, identical update positions and explicit first arrivals. The output in our study is an executable call and the earlier demonstrations are reinterpreted after a library change. The [first assignment study](631_results.md) asks a different question. Before investing in an update, can the agent predict whether it will have an opportunity to use the resulting behavior? Include the trained-with-retrieval baseline even where it underperforms, and give the ordinary model the option to run with retrieval off. An intervention only deserves a method claim if it improves on plausible matched alternatives under the same information and cost limits.

## Other close comparators

| Work | Data and intervention | Consequence |
|---|---|---|
| [X-Tree](https://arxiv.org/pdf/2609.32993), §4 and Appendix F | Hierarchical action patterns used for SFT, reward shaping and privileged teacher context. WebArena, ScienceWorld and WebShop. ScienceWorld includes G0 familiar tasks, G1 novel variations and G2 task types excluded from policy training. A separate sensitivity removes held-out types from mining. | Disclose which demonstrations the skill miner saw even if they were excluded from weight updates. Mining and reusing action patterns alone is insufficient. |
| [Just-in-Time Memory](https://arxiv.org/pdf/2609.27334), §§3–4 | Trained curator acting at read time with a frozen executor. Reports 140 ALFWorld tests, 500 WebShop cases and the airline, retail and telecom domains in τ²-bench. | A frozen executor with learned retrieval is a direct baseline. The count of household games alone does not identify a split. |
| [SkillBrew](https://arxiv.org/pdf/2605.29440), §§3–4 | ALFWorld and WebShop with leave-one-out replay for selected skills. | Cost all reruns and separate a diagnostic counterfactual from the feedback given to the agent. |
| [Selective Memory Retention](https://arxiv.org/pdf/2606.29178) | Short ALFWorld streams, including noisy writes and an in-distribution transfer after 100 training episodes. | Match FIFO capacity, complete retrieval operations and stream seeds. Include a noise sensitivity if retention is central. |
| [ERSkill](https://arxiv.org/pdf/2608.12720), §4, and [HyperSkill](https://arxiv.org/pdf/2608.16114), §4.1 | The first uses LoCoMo, LongMemEval and PerLTQA for adaptive memory access. The second evaluates xBench, GAIA and WebWalkerQA. | Reserve conversational memory and web research for corresponding claims. Neither substitutes for the ability to execute a newly added operation. |
| [TSRL](https://arxiv.org/pdf/2610.17726), Table 3 | WebShop to ALFWorld and the reverse order with conditional expert supervision. | Report both directions and each end score separately. |

## A further denominator check on WebShop

The [X-Tree repository](https://github.com/sitaocheng/X-Tree/blob/068d6409638fe9b40e384cee44e2d8931334fbf7/webshop/README.md#L1-L23) mines 1,824 ETO trajectories from the [corpus builder](https://github.com/sitaocheng/X-Tree/blob/068d6409638fe9b40e384cee44e2d8931334fbf7/webshop/data/build_corpus.py#L90-L122). The [evaluation launcher](https://github.com/sitaocheng/X-Tree/blob/068d6409638fe9b40e384cee44e2d8931334fbf7/webshop/scripts/run_eval.sh#L16-L72) describes 512 episodes per seed in four groups of 128, with 123, 456 and 789 as environment seeds. It calls [this entry point](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/verl/trainer/main_ppo.py#L28-L33). The pinned [defaults](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/verl/trainer/config/ppo_trainer.yaml#L314-L317) and [environment constructor](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/agent_system/environments/env_manager.py#L664-L682) imply small synthetic WebShop even when the larger files have been downloaded. The [patch](https://github.com/sitaocheng/X-Tree/blob/068d6409638fe9b40e384cee44e2d8931334fbf7/webshop/patches/verl_agent.patch) supplies additional metadata. The checked launcher and patch do not override those two defaults.

We reconstructed four consecutive [draws](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/agent_system/environments/env_package/webshop/envs.py#L122-L178) of 128 slots for each seed with the [worker-specific permutation](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/agent_system/environments/env_package/webshop/webshop/web_agent_site/envs/web_agent_text_env.py#L302-L324). A second implementation verified every assignment. We used only the anonymous product and option positions of [study 643](643_results.md), before sampling a price threshold.

| Base environment seed | Slots | Unique numeric indices | Unique worker and index pairs | Unique product and option positions | Unique products |
|---:|---:|---:|---:|---:|---:|
| 123 | 512 | 346 | 510 | 483 | 125 |
| 456 | 512 | 347 | 508 | 490 | 130 |
| 789 | 512 | 355 | 510 | 494 | 144 |

[Code](../src/slots646.py) · [Receipt](../results/program/646/checked.json). The combined 1,536 slots span 1,366 product and option positions on 218 products under these settings. A nominal list of 500 validation indices here cannot be interpreted as 500 unique human shopping instructions. These calculations describe one reconstruction of the public defaults. We did not inspect any actual evaluation episodes or estimate any published system’s score. In particular, the ETO source stream and this simulated evaluation use different conventions. Their numeric IDs cannot establish overlap.
