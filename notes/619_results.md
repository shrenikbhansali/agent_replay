# The same index can identify a different WebShop request

20 December 2026 • [Plan and prior observations](619_pre.md) · [Read-only checks](../src/release619.py) · [Job 7849642](../results/program/619/verified.json)

## Direct compatibility with ETO

[Trial and Error, ACL 2024](https://aclanthology.org/2024.acl-long.409/), Table 1, reports 1,938 training tasks and 200 evaluation tasks for WebShop. In the release at commit a2fc5da the [evaluation loader's train branch](https://github.com/Yifan-Song793/ETO/blob/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904/eval_agent/tasks/webshop.py#L22-L42) uses a [list of 1,824 entries](https://github.com/Yifan-Song793/ETO/blob/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904/eval_agent/data/webshop/train_indices.json). That file does not establish all training data used in the paper. The [main runner](https://github.com/Yifan-Song793/ETO/blob/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904/eval_agent/main.py#L96-L102) selects human goals. Each integer reaches the [reset call](https://github.com/Yifan-Song793/ETO/blob/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904/eval_agent/envs/webshop_env.py#L85-L92). The simulator uses a [seed of 233](https://github.com/Yifan-Song793/ETO/blob/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904/envs/webshop/src/webshop/web_agent_site/envs/web_agent_text_env.py#L317-L334) and [direct integer indexing](https://github.com/Yifan-Song793/ETO/blob/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904/envs/webshop/src/webshop/web_agent_site/envs/web_agent_text_env.py#L532-L538).

| Public ETO train file | Original test positions 0–499 | Development 500–1,499 | Training 1,500 and later | Total |
|---|---:|---:|---:|---:|
| Rows | 274 | 102 | 1,448 | 1,824 |
| Distinct integers | 274 | 102 | 1,447 | 1,823 |

The [original split](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/baseline_models/env.py#L23-L33) and [shuffle](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/web_agent_site/envs/web_agent_text_env.py#L301-L312) give the comparison above. Our code checks that the product loader and two human goal functions have the same parsed function bodies between the original repository and ETO after excluding two progress prints in the ETO goal function. The first check 7849629 detected those print statements. That does not establish that raw archives are identical, prices match or reward implementations are interchangeable. This is a strong reason to discard 376 positions **if** adopting these IDs with the original order. We have excluded all borrowed IDs from this experiment. This is not evidence of within-study contamination in ETO.

For ScienceWorld, the [ETO train file](https://github.com/Yifan-Song793/ETO/blob/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904/eval_agent/data/sciworld/train_indices.json) matches the SkillNet training file byte for byte. Thus the [357 development and 65 protected training assignments](614_results.md) also matter here. ETO Table 1 reports 194 seen and 241 unseen. [AtomSD](https://arxiv.org/pdf/2610.26926), evaluation subsets appendix, reports 194 and 211 using an ETO manifest and 200 WebShop requests. Record and verify the exact source and size before comparing. No held-out manifests or examples were used in any of these calculations.

## Sensitivity to a different permutation

The [Skill0.5 preprocessing code](https://github.com/JasonZhujp/Skill0_5/blob/703e635619901c9c84f76caff0907a37d1a262a8/data_preprocess/preprocess_webshop_ood.py#L65-L105) shuffles with default seed 0. Its [launch script](https://github.com/JasonZhujp/Skill0_5/blob/703e635619901c9c84f76caff0907a37d1a262a8/scripts/train_webshop_ood.sh#L113-L115) also sets 0. Compare two permutations of the integers 0 to 12,086, using our observed full goal count. Assume for this calculation only that the same human instructions were produced in the same initial order.

| Seed 0 position | Seed 233 test | Seed 233 development | Seed 233 train |
|---|---:|---:|---:|
| 0–499 | 22 | 37 | 441 |
| 500–1,499 | 37 | 90 | 873 |
| 1,500 onward | 441 | 873 | 9,273 |

Even before category filtering, the candidate training band would include 441 of 500 original test positions. This is a property of two permutations. Skill0.5 uses further category exclusion and subsampling. Its actual training overlap is unknown. Never merge these candidate bands into our own stream. Apply eligibility against a common source identity **before** making a replay bank, indexing examples, creating skills or tuning the policy.

## Other comparisons that affect the study

- [Self-Evolving Agents through Privileged Retrospective Distillation](https://arxiv.org/pdf/2610.27495), training and evaluation appendices, uses 10 rounds of 200 instances, a persistent bank and training-only privileged context for the main evaluation. It uses ALFWorld seen and unseen evaluations, 449 ScienceWorld development variations and SearchQA. This supports an explicit unaided test at the end of a stream.
- [Learning by Doing](https://arxiv.org/pdf/2611.01386), §§6–7, compiles skills from ALFWorld training attempts and tests all 134 valid-unseen games three times per arm. Its comparison to retrospective distillation is cross-paper and it reports effects of changing the demonstration. Keep the examples and interface fixed across our controlled arms.
- [MDSkill](https://arxiv.org/pdf/2611.05313), §§4–5, uses successful unassisted behavior to correct harmful skill-conditioned behavior as well as transfers in the other direction. Its WebShop result uses 128 tasks. [SIRI](https://arxiv.org/pdf/2606.02355) also tests internalization using ALFWorld and WebShop with a 128-task validation subset. Any claim that an agent can use a skill to teach itself or that advice can hurt has close precedents. For the [next comparison](620_pre.md), hold the exact message fixed across previously trained readers and test whether ordinary exposure to advice during practice explains the effect.
