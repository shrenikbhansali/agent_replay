# Can practice restore a rule it cannot teach?

Private development study, 16 December 2026. Work in progress. [Experiment status](QUEUE.md) · [literature boundary](notes/174_overlap.md) · [continued learning results through study 151](RESEARCH_151.md). [Manuscript](paper/continual.pdf) and [source](paper/continual.tex). New results appear first in the dated notes. All compute is local to the authorized project.

## The question

Imagine a travel assistant that learned which clients prioritize price and which care most about ratings. A constrained period follows. Only one option is available, so the assistant can do its job perfectly without using the distinction. After incorporating the new logs, can it still personalize an unconstrained decision? If it cannot, can it reconstruct the rule without recovering its logs or consulting its users? An explicit store is often the right default if recording the rule was possible in the first place.

The experiment isolates four quantities.

1. **Acquisition and retention.** Did the model learn the original rule? Does it retain the ability to act on it after the next stage of training?
2. **Information accessible in the current model.** With identical later inputs and supervision, how well can the right earlier convention be identified using the model's actions or scores?
3. **Transfer to a new request.** Can a small executable rule induced from new calibration requests handle requests the compiler never saw?
4. **Additional learning required.** How many future mistakes does an inferred rule avoid against a policy that learns from scratch with the same feedback?

## The most useful results and their limits

**An intervention that cannot reveal a private rule.** A self-updating assistant can simulate circumstances where all four candidate rules agree, yet its usual action would be a mistake. The simulated answers are identical in four alternative worlds. Only the current adapter differs. We test whether practicing the same thing restores *different* old behavior. Success on all 81 assignments requires an exact response function on a fresh request. Each decision is independent at deployment. Rehearsal, when used, covers the other services A. No repair updates use prior demonstrations from affected services B or any hidden evaluation targets.

|Practice|1B exact B|7B exact B|1B exact A|7B exact A|
|---|---:|---:|---:|---:|
|After interference|1.40|3.35|91.99|94.66|
|Practice that confirms the default|0.00|0.03|55.90|81.48|
|Practice that requires any other action|45.77|39.78|82.55|83.95|
|Same, plus A rehearsal|52.47|56.93|92.61|93.10|
|Then practice each menu independently|57.91|60.29|92.45|93.55|
|Then require consistent choices over three menus|73.01|56.54|90.59|91.63|

[Single-answer tests](notes/182_results.md) · [Training duration and another model](notes/184_results.md) · [Multi-answer tests and a routed system](notes/186_results.md). Fixed endpoints in development. The last two rows switch the second half of the updates. Consistency only wins in the smaller model and both models can get worse on an individual choice. At 1B the exact score also falls to 57.36% when the assistant must ignore unrelated menus as well as succeed on all live menus. Routing inactive cases to the unchanged adapter restores 72.33% in this test. It requires a public way to identify these cases.

**Different customers, same traveler decisions.** The agent must generate a complete hotel or restaurant name from a local copy of the TravelPlanner inventory. It sees rank badges. The names, preference profiles and training stream for simulated users are controlled. Opposite priorities make it possible to score a correct *change* in behavior across two histories, even if both histories produced the same valid name after interference. At 7B the original 71.88% per-order success falls to 51.86%. Practicing on entirely different clients in 52 new cities recovers 69.53%. Permuting just the new identities within each minibatch leaves 50.72%. At 1B the agent barely acquired the behavior, and the matched difference is only 3.47 points. [Task](notes/173_results.md) · [Damage](notes/181_results.md) · [Restoration](notes/185_results.md).

**What can the harness change?** An exercise can admit four legal answers. We can group the same prompts so every legal path uses each action once. Conditioning on consistency then cancels a common action bias in the model's distribution over legal paths. Regrouping changes the targets despite identical prompts and allowable single answers. At 7B the right entry wins 72.01% vs 41.88%, verified over all 360 exercise designs. [Initial scores](notes/190_diagnostic.md). A separate [frozen procedure](notes/176_7B.md) that knows the public intent at practice and deployment can write a short policy and revise it with feedback. At 7B its starting table identifies 95.83% of the entries. The policy has access to grouped unlabeled examples and model scores. A stored private table, if permitted and available from the outset, is cheaper and perfect in this setting.

## From a changed model to a working agent

A separate [generated-call experiment](notes/197_calls_pre.md) adapts four public APOLLO schemas and 20 simulated profiles. After learning new customers, can the assistant rebuild its handling of the original ones? Score all legal calls on public exercises with no old linked record. One [policy](src/profile_memory.py) can be used directly with the registered users and allowed settings. A second [policy](src/roster_policy.py) is given a stronger resource, the exact multiset of seven-field profiles with all names removed. It uses repeated assignment to recover the missing links. Each later response provides one bit. [One-seed demonstration](demo/first.html) and [scope of earlier work](notes/201_contacts.md). Check the [projection audit](notes/207_projection_pre.md) before reading results.

The [anonymous reference](notes/208_prior.md) can use the entire joint list, future public requests and all observations from previous customers. When customers visit in uniformly random order, this strongest anonymous policy makes 1.680 mistakes per 64 calls. The corresponding independent-service policy makes 5.954. The distinction matters. A repaired agent can beat the weaker optimum while still doing worse than the stronger one. [The draft](paper/continual.pdf) derives the exact benchmark. An intact record of the correct customer assignments wins trivially on this static problem.

A separate [memory-selection study](notes/206_ground_pre.md) shifts from one longitudinal conversation dataset to a second, using no DolphinBench content during training. Read the [initial retrieval measurements](notes/205_dense_results.md) and the [pilot](notes/206_pipeline.md) with the coverage limit in mind. These numbers are about opening one of the right sessions. A retrieved session may still fail to answer the request.

## What the behavioral experiment measures

**Four agents, the same present, different private pasts.** We assign four different conventions for selecting a service entry, teach them by demonstration, then provide identical later supervision. The [MASSIVE](https://aclanthology.org/2023.acl-long.235/) English utterances are public. Conventions, training schedules and menu changes are experimental. No real accounts are involved. On OLMo 2 1B after realistic *irrelevance* is simulated by boards for other services, the results are as follows.

| Test | Before | After |
|---|---:|---:|
| Current ordinary answer |97.4%|97.8%|
| Acting correctly on every one of 81 mappings |75.9%|1.4%|
| Upper limit for identifying the right entry from all 81 actions |99.4%|38.6%|
| Entry identification using three action score vectors |90.1%|61.6%|
| Four simpler probes that change one entry each |90.4%|64.0%|
| Acting on every mapping on the rehearsed control services |77.7%|92.0%|

A *fixed request and order* can elicit only d distinct transcripts across four equally likely histories. An evaluator can supply even an optimal lookup. At most one history in each indistinguishable group can be identified on average, so the bound is d/4. For 231 request–split cases every one of the four models initially followed all 81 mappings and later produced the new default on every mapping. Greedy transcripts give at most 25%. Three score reads recover 606/924 = 65.6% of those private choices (pooled, with split rates of 38.7–77.1%). The 81 actions are a controlled finite menu, not independent samples. Other prompts and observations across requests are outside this bound. Old checkpoints and a stored table are strong baselines. When continuations show relevant but uninformative boards, the collapse can be much smaller.

[Setup](notes/165_alias_pre.md) · [counting argument](notes/166_signatures_pre.md) · [main results](notes/165_initial_results.md) · [all five conditions](notes/165_full_results.md) · [raw decisions and estimates](results/cl/alias_olmo1/agent.csv)

**A free generation test of preserving the ability to take a later correction.** Independent of the inference method, changing the *pairing* of old reports with current questions can affect future flexibility even when all the target answers, their order and training token histograms match. [KairosQA](https://proceedings.mlr.press/v306/fabre26a.html) provides natural questions and dated answers. We introduce the chronological training interventions and held-out reports. Ordinary and replayed knowledge stays high.

| Accuracy using a newly supplied 2025 correction | OLMo 2 1B | OLMo 2 7B |
|---|---:|---:|
| Match the training report to its own question |95.7%|99.2%|
| Shuffle the reports across unrelated questions |9.9%|56.25%|
| Preserve the answer, assign it to another subject |30.6%|15.6%|

Each cell averages three histories on a fixed set of 256 subjects. The shuffled result for the larger model ranges from 16.4% to 84.0%. Evidence for the value-only intervention changes sign at scale. The reports have a clear format. When the right entry is directly given by a literal subject name a parser is a strong practical solution. [1B results](notes/160_roles_results.md) · [7B results](notes/167_results.md) · [per-answer strings](results/cl/roles_olmo7/outputs.csv)

## What would weaken the case

* Evidence-dependent forgetting and impaired access are well established. [Three-interface diagnosis](https://arxiv.org/abs/2611.30151), [conditional unlearning tests](https://arxiv.org/abs/2611.40372), [behavioral self-awareness](https://arxiv.org/abs/2501.11120) and [existing harness work](notes/161_agent_overlap.md) constrain the claim. This study asks how to reconstruct history-specific behavior and measure its use on other inputs. The simple counting and feedback bounds are useful controls.
* Context changes can also *improve* rejection of irrelevant information. The wrapper knows which service applies. It uses the updated ordinary answer on all inapplicable or review requests. [A proposed relevance test failed](notes/156_159_theory_results.md). [A separate task with literal entity names](notes/162_hits_results.md) stayed close to ceiling.
* The readout need not be unique or novel. In several settings a simple baseline is competitive. A strong claim requires an independently functioning harness, causal controls on training and a meaningful benefit over hard querying and future feedback. See [CLINC and BANKING extensions](notes/155_cube_more.md), [earlier limits](notes/163_compile_results.md) and [queue](QUEUE.md).

## How to inspect and reproduce

The experiment records keep [plans and decisions](notes), standalone scripts under [src](src), local [run artifacts](runs), [command and scheduler logs](logs), [derived CSVs](results/cl), [model hashes](env), a closed [earlier ledger](results/allocations_121.csv) and [all allocations](results/allocations.csv). A complete model directory includes its environment, code snapshot, input digests, adapter hash, outputs and final metadata. CPU verification reconstructs populations and labels from source and checks unreduced outputs before reporting means. Repeated uses of development data are disclosed. See [the prior project index](RESEARCH_151.md) for family-specific paths. The original handoff, evaluation controller and source manuscripts remain separate. No evidence of submission, review or external validation is implied.
