# Which agent experiments are actually comparable?

20 December 2026 • [Benchmark register](../BENCHMARK_AUDIT.md) · [Training-source cohort](547_results.md) · [Earlier comparisons](520_literature.md)

## New checks against papers and source

**Do not pool WebShop results across versions.** In particular, a fixed menu of goals from the 1,000-product build and human requests over the full catalogue differ along two axes. Even the same cap can hide a different number of policy calls and a different cost for retrieving skills. The following checks read source files and public paper protocols. No third-party training code was executed. Published numbers may come from different scripts or runtime overrides.

### D2Skill

[Dynamic Dual-Granularity Skill Bank for Agentic RL](https://aclanthology.org/2026.emnlp-main.491/), Appendix C, reports a group of eight with paired skill and baseline rollouts, monitoring a validation group of 128 every five updates. The authors specify a short trajectory window, horizons 50 and 15, and small WebShop with non-human goals. We checked the [released source](https://github.com/TU2021/D2Skill-AgenticRL/tree/404ae893ef873f24ce7655fed336fcb4a03ff329) as follows.

- The [training entry](https://github.com/TU2021/D2Skill-AgenticRL/blob/404ae893ef873f24ce7655fed336fcb4a03ff329/verl/trainer/main_ppo.py#L29) loads [these defaults](https://github.com/TU2021/D2Skill-AgenticRL/blob/404ae893ef873f24ce7655fed336fcb4a03ff329/verl/trainer/config/ppo_trainer.yaml#L302-L316). The [ALFWorld launcher](https://github.com/TU2021/D2Skill-AgenticRL/blob/404ae893ef873f24ce7655fed336fcb4a03ff329/examples_d2skill/run_alfworld_d2skill.sh#L39-L92) requests 128 validation items and 50 steps, with in-distribution validation by default. The [WebShop launcher](https://github.com/TU2021/D2Skill-AgenticRL/blob/404ae893ef873f24ce7655fed336fcb4a03ff329/examples_d2skill/run_webshop_d2skill.sh#L47-L99) requests 128 and 15. Its default configuration has use_small enabled and human_goals disabled.
- The [environment builder](https://github.com/TU2021/D2Skill-AgenticRL/blob/404ae893ef873f24ce7655fed336fcb4a03ff329/agent_system/environments/env_manager.py#L1332-L1349) selects the 1,000-item product and attribute files. It constructs a separately seeded validation vector with one trajectory per sampled goal. The [WebShop worker](https://github.com/TU2021/D2Skill-AgenticRL/blob/404ae893ef873f24ce7655fed336fcb4a03ff329/agent_system/environments/env_package/webshop/envs.py#L153-L196) reserves indices 0–499 and samples without replacement **within a reset**. A default batch of 128 does not exhaust this pool. The [reward wrapper](https://github.com/TU2021/D2Skill-AgenticRL/blob/404ae893ef873f24ce7655fed336fcb4a03ff329/agent_system/environments/env_package/webshop/envs.py#L51-L73) saves the task score and also returns a binary training reward scaled to ten.
- For an exact comparison record the realized IDs, version, number of repeated attempts, retrieval exposure, skill generation and external teacher. Use representative training requests for monitoring. For the main shopping result commit to the full 500 human test requests with exact success and task score separately. A small synthetic replication would be its own table.

### B-Mem

[B-Mem](https://arxiv.org/pdf/2612.16400), Appendix A, uses a fixed procedural bank with 174 ALFWorld and 85 WebShop skills from training trajectories. It retrieves three skills, adapts them using the agent's beliefs, and gives competing approaches 200 source games each for teacher collection with 100 updates in the fine-tuning comparison. The paper compares methods on 140 in-distribution ALFWorld games. Its tool-adaptation calls and recent context matter for cost.

- The [released evaluation script](https://github.com/kms0805/B-Mem/blob/93b8d1ab6c0f6f130e46901183232332e108575f/scripts/eval_alfworld.sh#L23-L31) pins 140 in-distribution games, 134 out-of-distribution and 200 for training. [Inference settings](https://github.com/kms0805/B-Mem/blob/93b8d1ab6c0f6f130e46901183232332e108575f/scripts/eval_alfworld.sh#L86-L92) use 50 steps and do not bill querying the bank as a step. The [training script](https://github.com/kms0805/B-Mem/blob/93b8d1ab6c0f6f130e46901183232332e108575f/scripts/train_sft.sh#L12-L28) defaults to 100 updates with batch size 16. Equal teacher requests leave unequal numbers of successes.
- [Identity check](../src/bmem593.py) · [Receipt](../results/program/593/bmem.json) · [Authors' training list](https://github.com/kms0805/B-Mem/blob/93b8d1ab6c0f6f130e46901183232332e108575f/bmem/games/alfworld_train200.txt). We checked only the paths of the 200 training games. They are distinct, span 82 rooms and resolve in our 3,553-game training population. The six family counts range from 18 to 42. The original and held-out benchmark games remained sealed.

| Group in our training-source register | Exact matches |
|---|---:|
| Warm bank | 9 |
| Earlier pilot probes | 3 |
| Learning stream | 42 |
| Current probes | 4 |
| Other development candidates | 47 |
| Reserved transfer rooms | 23 |
| Earlier room exclusion | 67 |
| Fixtures excluded at enrollment | 5 |
| Total | 200 |

The overlap is expected when studies choose their own development partitions from the same training data. It creates no evidence of contamination in the authors' evaluation. Keep reproduction on the published 200 games isolated. For comparisons here fit all competitors on an identical allowed history. Importing their bank would require checking every contributing trajectory too.

## Other design constraints

| Source | What was evaluated | Consequence |
|---|---|---|
| [ReHarness](https://arxiv.org/pdf/2610.12668), §4.1 | Six CL-Bench streams, five English writing tasks from MemoryBench, and five MemoryArena domains. Persistent state within each stream, reset across streams and three paired initializations. | Raw history and top-k history are strong controls. Preserve paired requests and report raw reward and headroom, especially near the ceiling. A shopping substream of MemoryArena is a distinct test. |
| [Memory-Centric Continual Learning for AI Agents](https://arxiv.org/pdf/2610.29357), Table 2 | Separates static factual recall from dynamic updates and from cumulative behavioral learning on LifelongAgentBench, CL-Bench and AgentCL. | Use a reset on identical requests and carry an actual resource constraint. Conversational recall would test a different skill. |
| [Self-Evolving Agents Can Repair Failures but Struggle to Generalize from Them](https://arxiv.org/pdf/2610.22984), Appendices B–C | ALFWorld adaptation pool of 3,553 training plus 140 seen games, with all 134 unseen held out. WebShop uses a split of 420 and 80 within 500. Failure-rich streams select persistently hard examples. | Measuring second visits versus held-out success is established. Distinguish adaptation on seen validation, failure selection and deployment on unfiltered requests. |
| [Self-Upgrading Embodied Agents](https://arxiv.org/pdf/2611.31117), §4 and Fig. 23 | 3,553 ALFWorld training games including 300 reserved for confirmation. A change is tested on 256 of those. Both validation room types are held out, with 48 fresh seeds for each test task. | Compare state changes on paired games before adopting them. Separate training, confirmation and test. A seed within a game is repeated measurement. |
| [SPACE](https://aclanthology.org/2026.findings-emnlp.2051/), Appendix A | All six ALFWorld families and both official validation splits. Fifteen ScienceWorld task types with oracle solutions longer than 100 steps excluded. | List task types, exclusions, token and turn caps explicitly. Action compression should be charged in physical moves as well as model decisions. |
| [SkillForge](https://aclanthology.org/2026.findings-emnlp.499/), implementation details | ALFWorld and WebShop truncated at 15 environment steps, AppWorld at 30. The skill bank evolves during RL. | Include the 15-step point on our 50-command curve. Mark it as a prefix because telling an agent it has 15 steps might change behavior. |
| [SIRI](https://aclanthology.org/2026.emnlp-main.192/), training settings and [SkillRubricsRL](https://aclanthology.org/2026.findings-emnlp.471/), Table 2 | SIRI uses a 128-task validation subset, 16 tasks per batch and eight trajectories per task. SkillRubricsRL trains with and without explicit skill prompts and evaluates internalization. Its [repository](https://github.com/gminiheimdallr-a11y/SkillRubricsRL/tree/92f2c3df4e2950838571e3cb70909b9339f0756c) at the inspected revision has only a placeholder README. | Paired skill removal, inducing skills, or reducing reliance on skills is insufficient for a novelty claim. Evaluate whether the next **choice of what to learn** depends on the current runtime behavior. |
| [FILM](https://arxiv.org/pdf/2110.07342), §3 and Appendix A.1 | Classifies instruction type and arguments and fills an executable template using supervised labels from ALFRED. | An instruction parser plus a fixed plan has clear precedent. The [command-based decoder](589_results.md) can be a control or source of labels, with the human alignment budget reported. |

## Decision

Match [ASCENT](https://arxiv.org/pdf/2610.05303) on the one-pass question before making a self-improvement claim. ASCENT already documents unstable direct imitation of successful attempts. It uses 50 turns on both environments, a 0.9 shopping acceptance threshold and an initial teacher with hindsight. Our [observed first-pass loss](570_results.md) uses a different update cadence, rehearsal, runtime procedures, model, success filter and 15 shopping actions. It motivates diagnosis. A defensible new result would identify which executed actions to convert to supervised targets after behavior changes, show the reversal on **fresh requests**, and beat freezing, ordinary replay and a matched strong online alternative after counting all training and deployment costs.
