# What is left after work on skill withdrawal and bidirectional learning?

21 December 2026 · [Previous review](791_literature.md) · [Within-step intervention](802_pre.md) · [Memory quality](801_results.md)

## Two very close studies

**[SKILL0](https://arxiv.org/abs/2604.02268)** evaluates autonomous behavior after a training curriculum that progressively removes skill files. It covers ALFWorld, WebShop and Search-QA. We inspected the [curriculum implementation](https://github.com/ZJU-REAL/SkillZero/blob/1980cd589036ec9f04c64749bbd317a8dd0eef7a/agent_system/environments/curriculum_skill_manager.py#L104-L174). It schedules a cap and ranks task skills using changes in success. It also handles general instructions separately. A decreasing amount of help during learning and testing without help are established contributions.

**[UCOB](https://arxiv.org/abs/2606.29502)** uses two on-policy views with and without skill guidance. It compares return from shared anchor states to direct distillation. Its memory and retrieval evolve from feedback. The released trainer tracks [both teacher directions and return gaps](https://github.com/TU2021/UCOB/blob/b16e4adef2293952a76a6e1fb09c58d313afc73a/verl/trainer/ppo/ucob_ray_trainer.py#L259-L285) and [passes teacher scores into training](https://github.com/TU2021/UCOB/blob/b16e4adef2293952a76a6e1fb09c58d313afc73a/verl/trainer/ppo/ucob_ray_trainer.py#L1295-L1315). These are serious prior results on which view should teach at a given state. Counting two views, selective credit, self-reflection or memory updates as our novelty would be misleading.

Both sources are checked out sparsely at their linked commits for inspection. We did not use their models, releases of evaluation cases or training code at runtime. These approaches require online interaction and rewards. In our supervised case, a fair comparison uses the same released history, supervision budget and observations. If we study interaction-driven self-improvement we will need those additional baselines.

## Earlier retrieval evidence

[RAFT](https://arxiv.org/abs/2403.10131) varies the mixture of relevant and distracting documents when teaching a model to answer with retrieved evidence. [Making Retrieval-Augmented Language Models Robust to Irrelevant Context](https://arxiv.org/abs/2310.01558) studies robustness to irrelevant retrieval through training. These precedents limit any claim based only on mixing high and low quality demonstrations. Our [E5 test](801_results.md) uses the [recommended input convention](https://huggingface.co/intfloat/e5-base-v2) for a frozen dual encoder.

## The remaining question

Two agents can answer equally well when shown correct experience. Do they know the same part of the skill, and which one can use a newly upgraded memory when it arrives? Compare histories in which the **only** perturbation is the statistical link between a request, a component of its answer and the help given during rehearsal. Score the exact same deployment changes across policies. Check whether we can forecast the sign or concentration of a change on new skills before observing any scores. Separate internalization of arguments from procedure choice. Keep the tool-list assignment, reassignment, token-weight and natural retrieval experiments distinct because they identify different effects.

The [revised manuscript](../paper/replay/versions/scale.zip) now cites the two closest skill-training approaches and includes the 13B replication. The bar for an algorithm is still an advantage over mixed practice, decreasing assistance, direct learning, a reliable fixed memory and simple routing on new tasks. The bar for an empirical paper is a nontrivial prediction under a locked change in the learning environment.
