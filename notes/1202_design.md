# 1202 · Can the same helper improve today's results and impair learning from recorded successes?

Internal prospective evaluation plan, 23 December 2026 UTC. [Clients](1202_pre.md) · [Rehearsal](1202_rehearsal.md) · [Schedule](../src/declare1202.py) · [Training and evaluation](../src/eval1202.py) · [Paired analysis](../src/report1202.py).

## What we know before enrollment

On development tasks, memory advice increased an OLMo 3 7B collector's success by 37.50 points in ALFWorld and 10.94 in WebShop. Among tasks it completed both ways, a Qwen3-8B student imitating its helped actions with recommendations displayed did worse alone on subsequent development tasks. Omitting the advice at replay changed the comparison. [This pilot](1198_first.md) motivates the hypotheses. Further development fits and interactive probes run in parallel. No consequence of those experiments will change this declaration after it is sealed.

The prospective claim concerns new **downstream evaluation tasks** under a specified interface. It is conditional on the two training logs per benchmark. The logs, the development evidence about collection, earlier software rehearsals and previously public benchmark splits are not new independent observations. We make no assertion about a pretrained model's exposure or about every previous project having avoided public metadata.

## Outcomes and populations

1. ALFWorld valid_unseen, all 134 tasks. Count terminal wins within 50 commands. Also retain wins in ten, commands charged to the cap on failure, actual commands and illegal outputs. Use the admissible commands, task and public trajectory, and either include or omit memory advice. Independently verify every rollout with the native Gym client. Group by room. List the six task families.
2. WebShop human goals at positions 0 through 499 in the full-catalog ordering, using the [fixed price and shuffle seeds](1202_pre.md). Count exact purchases (reward one) by 15 commands. Include mean native reward, checkout, actions, illegal actions and advice offers. Group by normalized query. Rebuild the task list twice. Confirm the earlier training memberships, inspect product and instruction overlap and rerun both fixed buyers on this identical population.
3. ALFWorld valid_seen, all 140 tasks. This separate transfer check uses the same controls and outcomes as valid_unseen. It can diagnose a room distribution shift. It is neither an extra benchmark nor a replacement for valid_unseen.

Every enrolled task stays in the denominator, including timeouts at the action cap, malformed commands, unsuccessful searches and early failures. Hardware or client failures require rerunning the identical condition. No action repair using evaluation labels, model selection, demonstrations or tuning on these sessions. No inspection of task-specific outcomes to revise an arm. Fail the affected check visibly if membership, replay or fitting cannot be recovered reproducibly.

## Fits and deployments

The [exact inventory](1198_first.md) comes from a frozen OLMo 3 7B Instruct collector trained with recommendations (A). Hold weights fixed when collecting with and without that help. Imitate the matched successes on the same 66 household games or 93 orders. Use eight or ten positions per task respectively with the original repeated-position rule. This is the matched estimand. All-wins, different-size and no-duplication estimates belong to [1204](1204_pre.md).

Each panel and each of OLMo 3 7B Instruct and Qwen3-8B receives the same 24 conditions.

* Eighteen primary and mixture fits cross assisted and solo collection with visible, hidden and random-half advice at replay, at three paired seeds (116801–3 for households and 119101–3 for purchases). Reconstruct advice even on solo histories when assigned. Omit it even on assisted histories when assigned. Fit once through the selected lessons with rank eight, peak 0.0001, batch eight and the [deterministic configuration](1197_strict.md).
* Four reference policies include the untrained student and one pass through the earlier expert logs with visible, hidden and random-half advice, using the first expert seed (115401 or 117101). The expert logs have a different size and source.
* Two first-seed readings of the [target exchange](1199_inventory.md) change the answers on 53 household or 56 shopping slots, one condition per log. Each exchanged action succeeded under the exact history in the other record. The subsequent observed histories remain unchanged. Only the supervised decisions themselves are validated.

Evaluate every policy twice on the entire panel, with and without advice. Keep the weights unchanged across deployments. Require the same trained adapter digest across the two ALFWorld panels. Across replay displays keep supervised labels, histories and order fixed within the same collector deployment and seed. Match task coverage and batch counts across collector deployments. Require CPU reconstruction of prompts, labels, actions and outcomes, hashes of the measured and analyzed programs and receipts for all 144 runs. Record any technical replacement by job ID and its reason. Training and inference remain text-only. No public release of private transcripts, answers or weights.

## Evidence rules

Use percentage points of success. For each benchmark and recipient define the collection effect as assisted minus solo collection at a fixed replay display and deployment. Define D as this effect under hidden replay minus this effect under visible replay. Equivalently D is the benefit of omitting advice on assisted records less the benefit of omitting it on solo records. For the cross-model estimate average outcomes equally within task and seed before resampling. Never pool ALFWorld with WebShop.

**Two co-primary predictions for solo downstream use** apply separately to valid_unseen and WebShop.

1. With visible replay the collection effect is negative.
2. D is positive. The advantage of hiding recommendations is greater on assisted records.

Use a conjunction for the broad claim across tasks and both inequalities. Require all four directional 95% two-sided intervals on the equal-model results to exclude zero, and show every recipient and seed. This is a joint criterion. Do not count each fit as a distinct task population or use one successful benchmark to support a universal statement. Describe the evidence as limited to one family if the other family's point estimate has the opposite sign on either benchmark. A result about visible replay alone cannot identify the value of actual deployed logging. Separately report the contrast between keeping each collector's factual view (assisted and visible versus solo and hidden).

For each contrast use 10,000 paired bootstrap draws over rooms or query groups, retaining all tasks within the sampled groups, and independently resample the three paired training seeds. Fix the models, collectors and training data. Report fixed-seed intervals and the individual seed values. Intervals from three seeds can miss optimization variability and intervals over few rooms are fragile. Show leave-one-group-out ranges for the co-primary point estimates.

Secondary estimates include D under assisted deployment and the interaction of D with deployment. Calculate expected success for an equal chance of deploying with and without advice. Compare the random-half practice rule to each pure practice rule and to no update. Report the contrasts to fixed buyers, the expert policies and the target exchanges, including nulls. No method claim from the best post hoc mixture. Disclose both previously observed and independent tests in the paper. The remaining estimates and intervals are descriptive.

## Lock and amendments

Build the fixture-trained inventories first. Seal the protocol and arm list under `results/program/1202/declaration.json` before constructing the benchmark memberships. The schedule is exhaustive. Data-independent technical repairs require a dated amendment, the original evidence and rechecks of affected claims. An unrecoverable incomplete design cannot be presented as passing the joint criterion. This is an internal prospective plan, without external preregistration or independent experimenters.
