# What changes when agents replay their own successes?

**For Antigravity, start with [the launch handoff](AGY_CHECKIN1.md) and [the expanded campaign](#expanded-experimental-campaign-for-antigravity).** The initial Slurm batch is prepared. No jobs were submitted in writing this plan.

**Check-in 1 · Research decision memo · 21 December 2026 · Internal, exploratory**

[First review](../feedback/checkin1/agent1.md) · [Second review](../feedback/checkin1/agent2.md) · [12-page companion plan](../feedback/checkin1/Replay_Research_Plan.pdf) · [Current draft](paper/replay/replay.pdf) · [Experiment register](CAMPAIGN.md)

## Decision

**Run two investigations in parallel and give them one deployment decision.** An agent has learned from successful calls under a generous retrieval budget. Tomorrow it will lose its examples or encounter a larger menu. Should we replay its successes as recorded, change how we present them, repair the frozen model, or spend the same resources on more attempts? Which gains survive the change?

1. **Learning from success.** Measure how ordinary learning creates, preserves or weakens dependence on an interface. Cross the old and new tool selectors with the old and new argument generators. This is the most promising lead today. In a 7B development analysis, calibrated uniform self-training gains 5.11 pp unaided, with 4.69 pp from the executor swap. The balanced-start dependence estimate is only +0.43 pp [−0.33, 1.30].
2. **Transfer across interfaces.** Test a small panel of released agents and their parents, then manipulate training history in one reproducible family. Measure whether a changed first decision costs verified wins, tokens or damaging actions when recovery is possible. This can carry the paper independently if success filtering rarely creates dependence.
3. **Shared work.** Keep the matched replay experiment as the causal reference. Use it to predict where the two investigations should agree. Test one practical prevention rule and one repair for incomplete archives. Expand only the result that changes a real policy decision or yields a precise boundary.

The strongest potential contribution is a **prospective decision about training**. Predict, before the next update, which tools will become harder to use under a specified deployment change. Change only the presentation of the same accepted work. Show what improves in tool selection, what improves in execution, and whether the user gets more completed tasks. A replicated policy reversal would be memorable. A tight bound showing that retries absorb the problem at known cost would also change practice.

**Start here** · [Pilot results](#two-exploratory-results-from-the-existing-runs) · [Experiment designs](#experiments-to-run) · [Claim corrections](#evidence-and-reporting-rules) · [Compute and first jobs](#compute-and-launch-sequence) · [Paper options](#how-the-paper-should-change-with-the-evidence)

This memo proposes work. The two calculations below reuse development artifacts. No new training, public release, protocol registration or confirmation has occurred.

## How the reviews fit together

The PDF develops the second review. I treated them as one argument. I weighted proposals by the objection they resolve, the evidence already available, and the failure that would change our decision.

| Question | First review | Second review and plan | Decision |
|---|---|---|---|
| Why would this happen outside the intervention? | Memory, withdrawal, reinforcement learning and multi-round feedback | Start balanced, observe selection and change only the joint exposure | Start with the common-history experiment and a genuine one-attempt stream. Add one reward-based update once the verifier works. |
| What would make it a broad ML result? | Explain dependence on the training harness in released agents | Separate better access from better conditional execution | Run both. A frozen audit estimates susceptibility. A randomized update identifies an effect of history. |
| How strong is the theory? | General law, scheduling guarantees, calibration consistency | Conditional odds identity and prospective dose predictions | Prove the limited identities. Test the optimizer, the prediction and the decision separately. |
| Where should we scale? | Many checkpoints, benchmark families, ranks and model sizes | One capable model, one executable stream and controlled recovery | Begin with two parent–descendant pairs, ALFWorld and an enterprise feasibility test. Buy breadth only after the metric works. |
| What method could matter? | Monitoring, prevention, amortization | Paired relative drift on changing candidate sets | Try a cheap replay rule first. Make the graph estimator earn its complexity on missing coverage and unseen menus. |
| What belongs in eight pages? | One thesis and one central figure | Show a deployable decision and its failure cases | Separate history sensitivity, policy value and conditional execution throughout. Preserve full evidence in an indexed supplement. |

The reviews' ratings, proposed timelines and predictions of amplification are judgments. The target venue remains open. The plan below uses experiments and decision points to choose the story.

## Two exploratory results from the existing runs

### 1. Calibration changes what the self-training gain appears to be

First compare like with like. From the rounded [Study 919 results](notes/919_confirmatory_results.md), these are 7B gains over the corresponding starting checkpoint in percentage points (pp). T2 replays recorded successes for two waves. U2 spreads each accepted target's credit equally over the four displays. Both include the six histories with imposed associations. The uneven mix weights requests by their frequency in this corpus.

| Deployment | T2, free greedy | T2, Arch-PMD | U2, free greedy | U2, Arch-PMD |
|---|---:|---:|---:|---:|
| All displays, equal tool weight | +3.38 | +3.08 | +5.93 | +4.67 |
| Unaided, equal tool weight | +3.49 | +2.36 | +8.15 | +3.58 |
| All displays, uneven mix | +3.90 | +3.19 | +6.42 | +4.89 |

A calibrated starting model beating ordinary uncalibrated self-training unaided (55.10% versus 50.93%) is a useful purchasing decision. Ordinary training **still adds 2.36 pp** when both sides are calibrated. The difference in gains measures overlap with a decoding intervention. It cannot allocate that improvement to particular components. Free generation and prefix scoring also differ.

**New analysis.** I implemented the PDF's four-way comparison in memory on the separate [460-request development cohort](notes/878_pre.md), using the [saved selector predictions](results/program/916/plans/selftrain/), [oracle-prefix continuations](results/program/916/decode/selftrain/) and [original grades](results/program/884/). No new model calls are needed for this estimand. Each request has one accepted name. A wrong selected name necessarily fails exact match. A correct name invokes the same stored canonical prefix for the executor. Thus for request and display $x$ with target $y$,

$$
V(i,j)=\operatorname{mean}_x \big[1\{S_i(x)=y\}\,1\{E_j(x,y)\ \text{passes the exact-call verifier}\}\big].
$$

Here $i,j$ are starting (0) or updated (1) checkpoints within the same history. The selector passes only the canonical name to the executor. Keep the request, display, action set and decoding rule fixed. Average the two orders of replacing components. The selector contribution is $[(V_{10}-V_{00})+(V_{11}-V_{01})]/2$. The executor contribution exchanges 10 and 01. They sum to the diagonal gain, each taking half the interaction $V_{11}-V_{10}-V_{01}+V_{00}$. The interaction is reported separately.

**Unaided exact calls across six assigned histories.** The first four columns are percentages, the rest are pp. “Prefix” uses the unadjusted 50-name scorer. “Calibrated” adds the checkpoint's own archive offset to that scorer. The table above used free greedy decoding as its first condition and a different cohort.

| Size, update, selector | 00 | 10 | 01 | 11 | Gain | Selection | Execution | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B T2 prefix | 46.59 | 49.02 | 48.51 | 51.52 | +4.93 | +2.72 | +2.21 | +0.58 |
| 7B T2 calibrated | 53.12 | 53.33 | 56.23 | 56.23 | +3.12 | +0.11 | +3.01 | −0.22 |
| 7B U2 prefix | 46.59 | 51.99 | 49.38 | 56.12 | +9.53 | +6.07 | +3.46 | +1.34 |
| **7B U2 calibrated** | **53.12** | **53.95** | **58.22** | **58.22** | **+5.11** | **+0.42** | **+4.69** | **−0.83** |
| 1B T2 prefix | 41.99 | 44.35 | 42.86 | 45.58 | +3.59 | +2.54 | +1.05 | +0.36 |
| 1B T2 calibrated | 49.64 | 49.53 | 50.29 | 50.36 | +0.72 | −0.02 | +0.74 | +0.18 |
| 1B U2 prefix | 41.99 | 49.28 | 42.86 | 51.59 | +9.60 | +8.01 | +1.59 | +1.45 |
| 1B U2 calibrated | 49.64 | 51.63 | 51.96 | 54.24 | +4.60 | +2.14 | +2.46 | +0.29 |

**What changes the plan.** With the calibrated 7B starting selector held fixed, replacing only the executor reaches the same rounded 58.22% as replacing both. Equality of means can hide different winners. Under U2 the selector contribution contracts by **5.65 pp [1.67, 9.82] at 7B and 5.87 [1.00, 11.03] at 1B** after calibration. The remaining 7B execution contribution is +4.69 [1.65, 7.92], compared with selection +0.42 [−0.51, 1.45]. Over all four displays the corresponding 7B U2 split is +1.58 selection and +3.23 execution. A better selector can expose improvements in argument generation on more requests. This makes the measured components depend on the deployment policy.

These are post hoc estimates of explicit module replacements. They neither locate internal knowledge nor prove new capabilities. Only [57 requests](notes/910_results.md) have nonempty calls absent from both original teaching and the two practice pools. Repetition, formatting and generalization remain competing explanations. Prioritize **novel payloads and verified new transformations** before advertising skill acquisition. This shortcut fails when several actions can succeed or the selector also passes reasoning or hidden state. Those require real crossed rollouts.

### 2. The existing balanced start gives a small, uncertain signal

[Study 910](notes/910_results.md) already tested re-pairing accepted calls. At 7B with assigned histories, the original 9.51 pp gap fell to 6.38 under ordinary replay T and 1.69 under independent re-pairing I. The common first update gives T minus I of +4.69 [2.45, 7.32]. The ordinary branch itself improved under conflict. Calling this amplification would reverse the observed direction.

I also checked the **balanced parent B** using [first-wave acceptances](results/program/881/) and 884 grades. Use D for neither aid, F for list, R for examples and L for both. For a practice record let these letters also denote its four success bits and $n$ their sum. For $n>0$, I gives the product of its observed row and column totals divided by $n$. The [exact difference](notes/903_pre.md) in credits is

$$
T-I=d_i(1,-1,-1,1),\qquad d_i=(DL-FR)/n.
$$

Take $d_i=0$ without successes. Assign each tool the sign of its summed $d_i$ from practice alone. On the separate assessment requests let $h=(Y_D-Y_F-Y_R+Y_L)/2$ for exact accuracy $Y$. The aligned contrast is the equal-tool mean of sign times $(h_T-h_I)$. Keep ties at zero. Positive values indicate a shift toward the selected pairing. The policy value column asks the independent question of which complete policy scores higher.

| Balanced parent | Records with movable credit | Tools with nonzero sign | Credit moved by I | I minus T value, all displays (pp) | Aligned T minus I (pp) |
|---|---:|---:|---:|---:|---:|
| 7B | 24 / 368 | 19 / 46 | 1.96% | +0.65 [0.16, 1.20] | +0.43 [−0.33, 1.30] |
| 1B | 45 / 368 | 22 / 46 | 4.10% | +1.03 [0.00, 2.28] | +1.30 [−0.22, 3.15] |

Credit shares come from [904 at 7B](results/program/904/olmo7/summary.csv) and [1B](results/program/904/olmo1/summary.csv). The signed test is inconclusive at both scales. A small average benefit need not be driven by the predicted interaction. **A log with only one observed display per request gives I identical to T.** An ordinary one-attempt stream can test policy value. Identifying the within-record interaction requires an additional experiment with repeated attempts.

Both new analyses use 10,000 paired bootstrap draws of 46 APIs within release, keeping requests, views and histories together. Intervals condition on fitted models and practice data, with one initialization per size. They omit training-seed uncertainty and multiplicity. The reproduction block at the end checks the diagonal summaries to numerical precision. No 919 predictions were rescored.

## Experiments to run

The numbers below are proposed study IDs. They do not represent completed studies or registrations. Freeze a development protocol before training and keep a separate confirmation protocol for the selected question.

### 920 · Establish support and validate the measurements

**First CPU work.** Reproduce both calculations independently from the saved calls. For a small GPU spot check, actually route canonical prefixes from one checkpoint to the other, decoding all cross-cells on a fixed sample. Check exact scores, parser validity, formatting failures and numerical disagreement against repeated identical runs. Save individual wins, newly broken cases and the four crossed outcomes. A disagreement beyond same-checkpoint noise requires resolving the decoder before interpreting components.

**Data are the first constraint.** The [original census](src/new878.py) and [919 lock](notes/919_confirmatory_pre.md) account for all 6,672 eligible STE groups. Use STE to develop and replicate under new training randomness. There is no fresh within-source STE remainder. Keep 878 assessment, 919 and old sealed splits out of fitting, retrieval and new method selection. Use the 800-question development panel for diagnostics. New seeds alone cannot make old tasks independent.

The local [xLAM/APIGen training partition](results/skills/api/train265_tasks.json) has 2,764 single-call examples across 55 tools. I counted 37 tools with at least 40 records, 20 with at least 56. A feasible **development target** is 32 tools × (8 introductions + 4 waves × 6 practice + 8 evaluation) = 1,280 requests before further exclusions. For the audit subset allocate the four displays of each record equally and verify all attempts. Use the [extraction rules](src/api_extract.py), remove the target-name metadata from requests, deduplicate across templates, entities and canonical payloads, and split by group before scoring. Recount usable tools and report any shortfall. The previous [265 study](notes/265_calls_pre.md) used this source. Keep its held-out data sealed. Label this an adapted development task.

**Fresh evidence.** Before choosing the method, inventory a separate set of unused tool families and a separate executable task split. Check overlap with *all* previous projects by IDs, normalized requests and template families. Set aside a blind scoring population with a manifest, split hashes and no retrieval crossover. If support is insufficient, use new generated transformations with hidden unit tests for mechanism checks and reserve a separate real environment for external validity. Report the populations separately. A fresh simulator reset of a familiar task does not create a new task.

### 921 · Does ordinary feedback produce learned dependence?

**One data collection design, two distinct comparisons.** Start from an independently trained balanced learner and a separate off-the-shelf instruction model. Measure their initial interface sensitivity. Hold the verifier, menu, memory snapshot, retriever and prompt renderer fixed within an update. Begin with four waves, three genuinely independent adapter initializations and stream orders, blocking each comparison by history. Add waves five through eight only under a predeclared support or precision rule.

| Experiment | Collection | Update and comparison |
|---|---|---|
| Ordinary stream | One random independent draw of each aid per request. A second stream uses a fixed retrieval budget and a growing menu. Log propensities, failures and zero-success tools. | Frozen weights with evolving interface, recorded successes T, fresh legal rendering, and uniform U. Follow each policy's own later data. Compare eventual task value and cost. |
| Factorial collection | A separately budgeted cohort gets all four views from identical states. Verify each, canonicalize accepted model proposals, drop no failed attempts from accounting. | Clone the same parent on the same accepted targets. Compare T, I, C (also preserves per-step display totals), U, and a repeat T for noise. Reuse [weights879](src/weights879.py), [reweight882](src/reweight882.py) and [carry883](src/carry883.py) as templates. |
| Independent diagnostic | Separate reset tasks run under all displays, excluded from every update and the retrieval bank. | Forecast the next change using only the earlier practice log. Score fixed forecast signs, unweighted and dose-weighted effects, pre/post gains and complete policy value. |

Use matched target credit, batches, optimizer state, supervision and step count for the cloned update. Charge extra rendering, zero-weight computations and padding. Re-render only if the proposed action remains legal and adequate. If an example supplies a missing fact, keep that case in an informative-context stratum. For one-shot successes, U and fresh rendering change marginal exposure. Their policy effect cannot isolate the joint term. For cumulative trajectories with different archives, report both fixed-interaction and fixed-total-token comparisons, including failures and a frozen learner allowed to spend savings on inference.

**Primary scientific test.** Before each update, predict the sign from its common practice log. For the first wave test the aligned T-minus-I contrast above on fresh queries. Report the analogous C contrast and the signed change in T from its own parent with the same sign. Repeat as a secondary analysis on cloned updates along the recorded policy's path. A T–I difference without T growing from the parent is evidence of differential recovery. To claim emergence require selection beyond attempted exposure, a predicted move from the starting state, and attenuation after removing the selected association. To claim amplification additionally fix orientation on an independent initial cohort and show growth across waves on comparable evaluation distributions. Never reorient signs each round to manufacture growth.

**Proposed deployment endpoint.** Select the policy under list plus examples, then evaluate with the list retained and examples withdrawn, on the same requests. For the primary choice between T and fresh replay, report both levels, the difference of their changes, and regret from choosing by the assisted ranking. Define ties, cost and the shift before seeing outcomes. Use D and menu expansion as secondary shifts. A reversal needs opposite policy orderings. A contrast conditioned on the true tool is unavailable to a deployed router.

**Decision.** First tabulate movable mass, stable signs across disjoint collections, proposal validity and projected precision. If most credit is immovable, preserve the ordinary stream as measured and run a separately labeled high-support repeated-attempt diagnostic. If the aligned effect is weak but U improves value, study marginal exposure and coverage. If even that gain is small, give the second investigation equal priority and report the upper bound. No need to force a positive feedback loop.

### 922 · What did the update improve?

Repeat the four crossed interventions with independently trained histories and new tasks. Include frozen, matched supervised replay, T, I and U. Compare native generation, canonical prefix, archive-adjusted prefix and oracle name with the same intervention on both checkpoints. Record cost of scoring every name. Run the cleanest contrast at 7B and on one stronger family. Keep the 1B model for cheap failures and one matched LoRA versus full-update comparison.

- **Separate generalization from repetition.** Stratify repeated calls, new phrasings, genuinely new nonempty payloads absent from introduction, retrieval and all attempted practice, and new combinations of familiar actions. Use held-back input–output transformations with executable tests as a positive control for execution gains. A selector-only intervention should fail on the new transformation when the correct name is supplied. Use randomized name preferences as the complementary selection control.
- **Test the policy boundary.** At equal verifier and token budgets compare one attempt to 4 and 16, independently varying allowed steps. Record pass within budget, solved-set overlap, losses, gains and verification cost. On tasks with multiple valid plans, branch from identical saved states and compare realized downstream value. Never treat an arbitrary reference first action as uniquely necessary.
- **Spend on a different learning regime.** After the verifier can reliably produce both successes and failures, add a small outcome-reward policy update on the same stream, with fixed rollout accounting and a no-replay control. Compare to success-filtered imitation at both budgets. Add [on-policy self-distillation](https://arxiv.org/abs/2601.19897) if the claim is about learning without help. Reserve full memory-augmented RL, prioritized buffers and withdrawal curricula for a replicated effect. A single reward update supports only a transfer test.

A compelling result would be a replicated change in *which component pays* across deployments or regimes, with a verified gain on novel payloads. If the execution contribution disappears there, tell a story about reliable reuse and access to existing actions. Avoid drawing conclusions about the entire set of solvable tasks from a finite sampling budget.

### 923 · Does the failure matter in released agents?

Start with two lineage checks. Candidate pairs are [Olmo 3 7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) and its documented predecessor, plus [Llama-xLAM-2 8B](https://huggingface.co/Salesforce/Llama-xLAM-2-8b-fc-r) and its exact documented parent if accessible and compliant. Pin revisions, inspect lineage and terms, verify chat and tool templates and run a basic competence check. Replace untraceable pairs or label them descriptive. Use a disjoint workload for xLAM checkpoints because APIGen overlap could invalidate a transfer claim. Include failed eligibility and low-competence cases in the audit denominator.

1. Cross **checkpoint × interface** on paired tasks. First perturb order, mapped aliases, formatting and descriptions with unchanged semantics, legal actions and retrieved content. Separately remove examples or change the inventory. Report native free generation and equivalent canonical scoring. Include no-call, clarification, deliberately informative descriptors and degraded near-duplicates.
2. Let $V_{c,h}$ be fixed-policy success for checkpoint $c$ on interface $h$. Measure $(V_{1,old}-V_{1,new})-(V_{0,old}-V_{0,new})$. This controls for the parent's immediate difficulty. Additional training differences confound attribution in public lineages. Establish history causality in a replica with randomized replay and matched evaluation prompts.
3. Fit offsets on historical inputs only. Compare test-time winner changes predicted by the offsets, errors repaired and introduced, complete calls and verified outcomes. If a matched public archive does not exist, say exactly what calibration data were supplied. Never infer how the released agent was trained from a recoverable preference alone.

**Expansion gate.** First require reproducible extra sensitivity under equivalent interfaces beyond formatting failures, with uncertainty narrow enough to assess a practical loss. If both initial families support it, sample a fixed roster of about six eligible pairs across training styles, then consider 15–25 checkpoints under a predeclared sampling frame. Distinguish model count from independent lineages. A broad null or effects confined to parser mismatches constrain the claim. Defer SWE-bench and open-ended code actions until a meaningful shared action space and a safe local executor exist. The large collapse quoted secondhand in review 1 is excluded from the evidence.

### 924 · When can interaction recover?

**Start with the same agent on the same tasks.** The [single-plan experiment](notes/859_results.md) and [multi-turn study](notes/889_results.md) differ in training, controller, tasks and aids. The 7B +20.81 pp versus +2.85 pp household gap cannot identify the effect of feedback. Across the three interactive domains the 7B gap is +1.16 pp while randomized versus fixed replay gives only +0.02 [−0.85, +0.94]. The original interactive study already observes 1.34 extra household steps under conflict. Preserve the BabyAI null and the weak WebShop effect.

Use [interactive888](src/interactive888.py) and [effects889](src/effects889.py) on identical ALFWorld development games, weights and initial states. Vary feedback specificity and retry allowance independently, keeping information sufficient to act and varying the step cap separately. Start at standard versus reduced feedback and zero versus two retries after invalid actions. Keep the overall action budget equal in this comparison. Replay a common prefix to the first disagreement, branch on the two proposed actions, then resume the same continuation policy from each resulting state. Validate state checksums. Report first divergence, invalid actions, downstream loss from the branch, recovery, extra calls and tokens, win by budget and cost per win. Keep losses and timeouts in the cost denominator. Report recovery among errors as descriptive because errors are selected by the policy.

**Enterprise transfer.** The campaign has already [audited all eight EvoHarnessBench enterprise adaptation domains](notes/699_results.md). All 120 later requests combine old and new tools. [Study 705](notes/705_primary.md) found only +1.66 pp earlier Recall@10 at 7B from refreshed lists. [Expanded negative labels](notes/705_controls.md) are a serious baseline. Twenty-one of 194 requests need more than ten reference tools. Count recall, complete set at 10 and 16, and completion separately.

Treat [EvoHarnessBench](https://arxiv.org/abs/2609.04280) and the [EnterpriseOps-Gym](https://proceedings.mlr.press/v306/malay26a.html) tasks it draws on as one family. Pilot two development domains, such as calendar and customer service. First test a permitted, isolated runtime for the [MCP services and seeded databases](https://github.com/ServiceNow/EnterpriseOps-Gym#readme), reset reproducibility, a known good and invalid trajectory, SQL scoring, and model context fit. Then try approximately 24–40 paired development tasks, preserving old-task and new-task cohorts. Compare a fixed runtime, retriever-only update, weight-only update and both changed. Measure verified final state, unintended writes, missing permissions, refusals, cost and failures. No external business systems. If execution is infeasible or near floor, retain the retrieval diagnostic and use the controlled ALFWorld recovery experiment for live claims. Do not present a truncated menu or reduced horizon as the official benchmark.


### 925 · Can we predict the next failure before training?

Bridge the two investigations with a quantitative prediction. Under uniform displays at introduction, code the aids $a,b\in\{-1,1\}$, $z=ab$, and assign a sign $s_k$ to each tool. Reweight replay by $1+r s_kz$ for $0\le r<1$. Each marginal stays fixed. For a common request and display where both labels have positive support, the population log-odds change for $k$ versus $j$ is

$$
\log\frac{1+r s_kz}{1+r s_jz}=z(s_k-s_j)\operatorname{atanh}(r).
$$

This predicts zero for equal signs and magnitude $2\operatorname{atanh}(r)$ for opposite signs, doubled between complementary histories. Check the identity in a stochastic ambiguous-choice task. Deterministic STE labels lack competing posterior support. There the target is an *empirical model-score slope*. The persistent endpoint $r=1$ is a separate stress test. The [matched-gradient identity](notes/849_identity.md) holds at a common state. A zero total sign count cannot cancel arbitrary record-specific interactions, and it gives no general AdamW guarantee.

- Start with $r=0,.25,.50,.75,.90$ plus the endpoint, complementary draws shared within a pair, identical introductions, supervision and display totals. Report realized exposure by record and tool. At one intermediate dose reverse the sign halfway through and include a matched no-reversal arm. Vary duration separately. Check whether examples increase starting margins enough to mask a score shift, or change the shift itself.
- Use [833](src/couple833.py) and [852](src/repeat852.py) as references. On 1B estimate a single slope on development releases. Lock it before predicting an unseen training intervention and 7B or a held-out family. Compare absolute error, sign, high-risk recall and achieved value when only the highest-risk 20% of tools can receive balanced replay. Include random allocation, starting margins, retrieval hits, tool frequency, length, [signed gradient cosine](notes/899_results.md) and uniform fresh replay at matched cost. If the cheap predictor wins, use it.
- Test additivity at decisions. Fit a per-tool offset plus request constant on one fold, evaluate centered score error, log loss, changed winners and top-two margins on another. Compare temperature, family offsets and validated low-rank residuals. A residual range smaller than the predicted winning margin certifies the predicted winner. Count these cases. Test confusable earlier tools chosen by the starting model, siblings and a planted discrimination impairment. Cross arbitrary names, semantic mapping and output position, and use an unseen alias with an explicit map. Reserve activation patching for a reproducible residual with a specific layer prediction.

### 926 · Which repair survives missing coverage?

If updating is possible, begin with fresh randomized rendering. [Study 853](notes/853_results.md) already shows +4.86 pp over fixed tool pairing at 7B and only +0.11 [−0.60, +0.76] for alternation over fresh draws. Compare U, matched rerendering, same-shuffle masked Arch-Head versus unmasked archive SFT, a refitted classifier and a separate router with frozen executors. Match updates and count storage, labels, retraining and serving tokens. Compare cross-interface KL regularization on true equivalents. Include informative demonstrations to catch harmful invariance.

For frozen models, separate free greedy, unadjusted prefixes, blank, archive mean, Arch-PMD, true batch centering, Batch-PMD, streaming updates and prior-aware label-shift baselines. Fit source calibration or confusion estimates on a disjoint labeled source where required. Mark unavailable labels explicitly. Vary the archive and test demand independently, including balanced, reservoir, stale and success-only archives, with 0, 1, 2 and 8 examples per tool where available. Stress both pure prevalence changes and changed requests within tool. Add an oracle-demand reference. Traffic-independent offsets alone say nothing about accuracy under those shifts.

**Candidate method.** For an old and a new model score the same historical request, the same permitted shortlist, and two equivalent renderings. Write $\ell_{c,h}(k,j)$ for their candidate log odds. Fit the across-checkpoint change in interface contrast

$$
[\ell_{1,v}(k,j)-\ell_{1,ref}(k,j)]-[\ell_{0,v}(k,j)-\ell_{0,ref}(k,j)]\approx b_k-b_j.
$$

Solve support-weighted regularized least squares with a zero mean per connected component. Hold out requests, edges and entire menus. Check cycle residuals, thin bridges and unsupported candidates. Subtract only supported relative drift and shrink to no correction when the comparison is unidentified. Keep legal new tools, abstention and clarification available. Compare to the current-model-only estimate, no correction, and full-archive calibration with its information advantage disclosed.

Neither common bias nor the correct reference interface is identifiable from these differences. [Study 731](notes/731_results.md) is a direct warning. Subtracting a well-predicted list effect cost 24.13 pp on a 7B STE fit. Start with order and aliases, hold evidence fixed and report damage to tasks with informative context. Add amortized prediction on unseen displays or masked distillation only if the paired method improves verified utility at competitive latency.

## What would be new relative to prior work?

| Existing result or idea | Consequence for this project |
|---|---|
| [Gu et al., PIPE](https://proceedings.mlr.press/v306/gu26g.html) measures reliance with equivalent interfaces and aliases. [CIPR](https://arxiv.org/abs/2610.20576) regularizes agreement across mapped actions. | Interface sensitivity alone is crowded. Cross those rewrites with controlled training histories and compare to consistency training and simple fresh rendering. |
| [Qiu et al., Factorized Skill Memory](https://arxiv.org/abs/2610.15492) separates failure to address from failure to execute. | Correct-name rescue alone is insufficient. Quantify the two crossed replacements, change the common archive and predict the consequences. A TaskBench head-to-head needs their actual task construction, distinct from our [older graph task](notes/420_graph_pre.md). |
| [Multiplicative adjustment](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/former-websites/2019/downloads/paper/479.pdf#page=7) and [prior matching](https://aclanthology.org/2023.findings-ijcnlp.29/) predate Arch-PMD. | For fixed scores, intercept-only cross-entropy has gradient mean predicted probability minus observed label share. With a balanced archive and no penalty it gives the same stationarity equation. Our [archive CE comparator](src/calibrate916.py) adds an L2 penalty. Explain this and vary that penalty. A correct inverse offset additionally needs an appropriate reference distribution and score model. |
| [Batch Calibration, Table 1](https://arxiv.org/pdf/2309.17249#page=4) subtracts average scores. [Calibrated EM](https://arxiv.org/abs/1901.06852) and [BBSE](https://proceedings.mlr.press/v80/lipton18a.html) address label shift. | Keep the Batch-PMD name. It fits offsets to match probability marginals. Add actual batch mean centering on the same candidate scores. Report conditioning of the confusion matrix and when label shift fails. |
| [EvoHarnessBench](https://arxiv.org/abs/2609.04280) studies expanding tools and skills. [Internalization studies](notes/791_literature.md) already vary training assistance. | Use frozen-policy interface changes and controlled updates on the same tasks. Showing when a simple change to replay preserves new learning would be more distinctive than another benchmark score. |

Verify other review leads before citing numerical results or making priority claims. Broad scaling curves, full 9B tuning, mixture-of-experts, open-text contrastive decoding, many new benchmarks, a frontier API sweep and a large coding-agent audit are conditional extensions. Their value depends on the result they might overturn.

## Evidence and reporting rules

**Repair the current claims regardless of the new results.** These are targeted edits for the next manuscript pass. The existing locked hypotheses and certificates keep their original definitions.

| Draft claim | Defensible account and action |
|---|---|
| Hidden gap | [835](notes/835_results.md) gives 50.00% versus 50.00% with both aids, 53.99% versus 27.08% unaided. The 49.94% value belongs to list only. These rows pool tool assignments. Report fixed-policy utility beside them. Separate two-display assignment panels from four-display matched-marginal histories. |
| Strict locality | [7B](results/program/847/olmo7/effects.csv) and [1B](results/program/847/olmo1/effects.csv) own effects are +7.35/+7.64 pp. Signed off-target means are −0.04/−0.10, mean absolute effects 0.50/0.71, RMS 1.12/1.42 and mean per-source maxima 4.14/5.15. Publish matrices, intervals and shams. Each [7B sham](results/program/847/olmo7/shams.csv) changed 69/3,200 generations, including 54 replay and 15 incoming. The paired subset overlaps replay. Say predominantly local and drop the near-zero-denominator ratio. |
| Pure semantic prior and intact discrimination | [915](notes/915_results.md) reports row-plus-column shares of interaction energy of 87.1/88.5% for list and 55.1/58.8% for order. The arrival comparison is near ceiling and margins move. Same-sign controls already exist. Add hard negatives and name remapping. Report [retrieval hits and gradient forecasts](notes/899_results.md) together, respectively 0.661/0.581 and 0.554/0.435. |
| Complete repair | Keep original signed endpoints. Add absolute residuals, worst display, newly broken cases and per-cohort results. [916](notes/916_results.md) leaves +5.32 pp unaided at 7B list and +1.75 pp even with an oracle prefix on average. Smaller signed gaps can arise from offsetting errors. Order-only absolute reductions are about 84.4/86.9%. [919](notes/919_confirmatory_results.md) gives 85.4–96.8% for eight cross-family panels. Fourteen STE panels enter the traffic comparison. |
| Zero data or labels | Say “no new examples” for the bounded archive. [Arch-Head](src/calweight918.py) uses stored labels and changes adapter weights with a masked loss. Run identical shuffles across masks. [ALFWorld calibration](src/alf917.py) uses actual class counts. The A7 B probe manifests for orders [1](runs/alf917_probe_A7_1_B_7862425/sealed.json), [2](runs/alf917_probe_A7_2_B_7862579/sealed.json) and [3](runs/alf917_probe_A7_3_B_7862582/sealed.json) show 64 then 94–96 records. Reconcile the draft's 40–60 and distinguish stored, retrieved and scored records. |
| General live transfer | The locked 352-game result is for a planner followed by a bounded controller. Fixed-policy wins rose 60.40→67.49%, with balanced training at 69.14% before repair. Keep full multi-turn evidence and the null controls on the same page. Describe offline STE as typed exact match and its uneven demand as corpus frequencies. |

**Inference plan.** Treat the two new results here as hypothesis generation. Preserve every history, assignment, run failure, attempt and exclusion. For future primary endpoints, use paired interventions within history, independently vary initialization and stream, and retain the original tool pairs or room/task families as clusters. Resample independent training histories and task clusters in a crossed design if the same tasks appear in multiple histories. Show per-seed and per-domain effects. Three histories screen for instability. Expand toward five or more based on variance estimates before claiming generality. Do not count views, retries or bootstrap replicates as independent runs.

For design, a rough independent paired-binary calculation is $7.84q/\delta^2$ pairs at two-sided 5% and 80% power. At discordance $q=.20$, 5 pp needs about 628 pairs, 3 pp about 1,743. Both exceed the 460-request pilot. Simulate actual clustered power, including training variance, after measuring discordance. Report detectable effects when data are limited. Use paired equivalence tests with a deployment-justified margin, or state residuals and intervals. A confidence interval containing zero does not prove recovery.

**Lock after exploration.** Choose one primary causal contrast and one verified utility endpoint, one model, shift, cost accounting, comparison set, sample-size rule and analysis before the fresh evaluation. Lock code, manifests, checkpoints and exclusions. If either endpoint can independently support the headline, control multiplicity, for example with Holm. Keep a dated deviation log, including infrastructure fixes and reruns. Distinguish a local lock from public preregistration. Study 919 remains the original confirmation only. Never retrofit new criteria onto its hypotheses.

## Expanded experimental campaign for Antigravity

**22 December update.** [Execution handoff](AGY_CHECKIN1.md) · [Initial parent protocol](notes/921_parents_pre.md). The December 21 resource snapshot below is historical. The user wants a broad campaign managed by Antigravity on ICE. Run **parallel screens across the whole portfolio**, replicate signals and informative nulls, then concentrate the expensive extensions. A weak result on one question need not slow down the others. The larger program should answer more questions than the final paper can contain.

### First three waves

1. **Establish reliable measurements while fitting parents.** Launch six balanced parents with three independent initializations at each of 1B and 7B. Run the CPU-only 920 reconstruction and the 915/847 residual analyses alongside them. Develop the new stream census, reset harness, audit eligibility list and dose scheduler immediately. Start external feasibility and a live pilot without waiting for the self-training curves.
2. **Run several independent tests in parallel.** Compare balanced and deliberately biased starts on the same practice requests, launch both the one-attempt and four-attempt streams, cross selectors and executors, screen the dose curve, test changes of interface in frozen agents and vary recovery opportunities in a live agent. Split by model, history and task shard where possible. Keep retries, branches and views linked in analysis. No result from this wave selects the tasks used to score its own policy.
3. **Extend beyond the original setting.** Start the larger-model, transfer, learning-regime and method screens while early analyses are being verified. Escalate on evidence quality, reach beyond STE, and potential to change a deployment decision. Deliberately include challenging counterexamples. Preserve complete records of arms stopped for cost, ineligibility or low support. Independently confirm only after a new lock.

### First matrix and expected scale

These are working sizes for development. A **fit** means one trained model history, a **branch** one intervention from a particular state, and a **shard** one partition of inference work. One Slurm allocation can run several short units, and a long trajectory may need several checkpoints and allocations. CPU verification, simulator work and repeat controls are additional. Don't add these rows as though they were independent replications.

| Study | First informative comparison | Breadth once technically sound | Output required before interpretation |
|---|---|---|---|
| 920 · Measurement | Two sizes × three checkpoints × three selectors on cached development predictions. Independently regenerate crossed calls on a presampled subset. | 4 crossed cells × 2 selector rules × 2 updates × 2 sizes = 32 diagnostic cells, plus oracle and native endpoints. Include both agreement and disagreement cases with sampling weights. | Diagonal reconstruction, cross-cell numerical error, matching ID/label hashes, cohort exclusions and score differences. |
| 921 · Learning from success | Six B parents, fixed STE introductions. Cross three initializations with two independent practice orders per size. Freeze one neutral practice collection per block. | 12 blocks × 5 cloned rules (T, I, C, U, fresh) = 60 first-update branches. Add 12 T repeats. Separately run 12 blocks × 3 one-attempt policies × 4 waves = 144 policy updates. Add 12 X1/Y1 parent fits crossing the same seeds as persistence controls. | Attempted versus accepted exposure, movable mass and signed dose, next-step prediction, common-history contrasts, own-stream policy value and costs. |
| 922 · Acquisition | Reuse every relevant 921 trajectory. Save pre/post selector decisions and forced-prefix generations once per item. | At waves 1, 2 and 4 compare native, prefix, calibrated and oracle across the payload strata. Cross two budgets and hold one seed set for replication. | Crossed values, both attribution orders, interaction, execution with a fixed selector, and gains/losses on verified new payloads. |
| 923 · Public checkpoints | Two eligible parent–descendant pairs × original and three equivalent interfaces = 16 model/interface panels. | Six lineages × 2 checkpoints × 4 interfaces × 2 task families = 96 panels. Expand to a fixed roster of 15–25 checkpoints where comparable. Add information-changing shifts separately. | Parent-adjusted effects, native parse failures, candidate recall, corrected versus harmed tasks, latency, training-data overlap and complete eligibility register. |
| 924 · Live agents | Same-state ALFWorld replay. Start with one order and two support policies. In parallel test enterprise database resets and a useful agent success rate. | 2 sizes × 3 orders × 3 policies × 2 feedback levels × 2 retry levels = 72 ALFWorld panels before task sharding. Carry the decisive comparison to WebShop and BabyAI and a stronger model. | Branch outcomes from the first divergent action, wins by budget, errors detected/recovered, extra calls, harmful state changes and verifier reproducibility. |
| 925 · Dose and forecast | Six exposure strengths from zero to persistent. Use nested random draws, paired complements and one common-state negative control. | 2 sizes × 6 doses × 2 orientations × 3 histories = 72 scheduled cells. Add a sign reversal at mid-dose, list order, new retrieval quality and release timing. Deduplicate identical schedules by hash. | Realized tool and record exposures, score slopes, margin shifts, held-out forecasts and utility of acting on those forecasts. |
| 926 · Robust repair | First evaluate methods on stored scores. Decode unique method disagreements and a random check sample. | Cross 4 archive types × 4 coverage levels × 4 demand patterns × 2 conditional-shift states = 128 analytic scenarios per fit. Deduplicate empty or identical cells. Repeat on retrieved menus. | Accuracy and loss by coverage, oracle-demand bound, unsupported candidates, useful evidence destroyed, cost per repair and masked versus full SFT. |

All seven studies are in scope. Only the initial parent fits have a ready new GPU entry point. The other cells require implementation, validation or adaptation of existing code. For 921, do not split 368 or 736 old practice items into four waves while claiming four equally sized 368-item fresh waves. Use the existing two-wave practice sets only for reproduction or clearly labeled smaller disjoint cohorts. Make longer runs on sufficiently supported new streams. Shuffle within a fixed pool for order effects and use disjoint pools for task generalization. Keep matched shifts outside the archive and retriever.

### Further investigations to start in parallel

The following are separate falsifiable tests. **Screen each track that is feasible**, even if the favored thesis looks strong. Build small development examples first, then expand along the strongest informative dimension. Declare all comparisons and stopping rules in the experiment log. The numbers are reserved planning IDs, with suffixes for substudies.

| Study | Intervention and first screen | Extend when useful or retain this boundary |
|---|---|---|
| **927 · What happens when memory evolves?** | On each release cross frozen/updated weights, frozen/refreshed memory and frozen/refitted retrieval or rule policy. Run the eight combinations on identical tasks and snapshots with independent memory and training budgets. Add stale, reservoir and fresh-success stores at equal capacity. | Replicate on the 921 stream and multi-turn ALFWorld. Use [706](notes/706_results.md) as a warning that keeping the old runtime can win. Separate the value of new information from the cost of changing the interface. |
| **928 · Learning regime** | Same initial checkpoint, requests, executor and binary verifier. Compare supervised replay, success-only imitation, demonstration-conditioned self-distillation and an outcome-reward update with a frozen baseline. Run two budgets. | Run a four-wave memory-augmented reward loop on one admissible task family. Vary fresh-only, uniform and priority-based replay, then simultaneous versus gradual aid withdrawal. Log prompt propensities, policy age, reward sparsity, KL, discarded trajectories and verifier exploitation. If no reward support, report that floor and continue imitation. |
| **929 · Adaptation and scale** | At 1B compare rank 8, rank 64 and full tuning on a matched subset, with starting competence and optimizer sensitivity. Repeat the four-display design at 7B, 13B and Zephyr. | Add an eligible newer 7–9B family, then a 27–32B model on H200. Compare base/instruction stage where possible. Freeze reasoning and generation budgets. Give a traced strong-model update priority over a large frozen-only sweep. Use full tuning at larger sizes only after profiling memory and checkpoint costs. |
| **930 · What does the association attach to?** | Cross equivalent two-alias names, output position, schema identity and assignment. Include changed semantics with a familiar name and new alias with an explicit map. Preselect hard negatives using the starting checkpoint. | Follow up with matched activation or adapter interventions across layer groups if a specific score effect survives aliasing. Require sham swaps, randomly matched layers, conditional execution and test prompts unseen in localization. Reject semantic specificity if the effect tracks spelling. |
| **931 · Evolving action sets** | Build nested distractor sets of 50, 250 and up to 1,000 tools only where distinct supported schemas exist. Compare lexical, dense and reranked retrieval at fixed budgets. First hold the target in the menu, then let retrieval fail. | Extend to expanding enterprise rosters, not-yet-available tools, retirements, renamed tools, redundant providers and changing permissions. Include external missing-tool and missing-argument tasks if accessible. Measure recall, choice given recall, end-to-end success, clarification, unnecessary calls and latency separately. |
| **932 · Capability versus search** | On cached replay and newly verified tasks, randomize sample count (1, 4, 16) independently of interaction depth (short, standard, extended). Compare a frozen model spending the training savings on inference. | Repeat on unfamiliar payloads, held-out compositions and new transformations with hidden tests. Plot successes at equal total tokens and verifier calls, one-shot reliability, task churn and number of verified paths. A best-of-k score requires a usable verifier. |
| **933 · Replay policy under limited budget** | Spend an identical 10%, 20% or 50% extra rehearsal allowance by random selection, retrieval hits, low starting margin, signed interaction forecast or a combined model learned only on earlier releases. Include fresh replay for all where cost permits. | Freeze the ranking on a new family before fitting. Measure actual saved failures and worst-display utility per token. Compare a small historical monitor and a gradient-based monitor at equal total compute. Prefer the cheap policy if it ties. |
| **934 · Repair without a complete archive** | Test paired graph offsets versus simple paired means, archived PMD, native decoding and trained router under missing edges, skew and disjoint menus. Estimate only within connected support. Cross pre-update availability with calibrated/current-only fits. | Predict offsets from display features for unseen menus, then distill corrected choices into a masked adapter. Require validation on entire held-out menus and informative-context controls. Track deprecated actions, no-call cases and unseen payloads. Discard an offset that predicts scores yet hurts task value. |
| **935 · Independent environment** | Test locally resettable enterprise execution on a disjoint stream if viable. Separately screen a second environment from another source, such as an executable workflow suite, a different documented task simulator or a controlled purchasing environment. | Take one prespecified comparison to a genuine second source. Keep TaskBench and APIGen as diagnostics when execution is unavailable. Consider a local coding-agent transfer experiment only with equivalent action definitions and isolated execution. No real accounts or side effects. Do not count a renamed subset as a new family. |
| **936 · Fresh replication** | Prepare split manifests and overlap checks early. After exploratory comparison, freeze predictions, selected model, one scientific contrast and one verified policy endpoint. Replicate with new histories and a new evaluation population. | Run under an independently checked protocol with a single fixed analysis. Report all denominators, deviations, intervals and results. If the available data permit only a descriptive external test, say so. |

### Rules for moving from a screen to a headline

- **Reproduce first.** For every new endpoint test a planted positive, a no-op and a deliberately broken case. Confirm that a scorer can detect change, that its unit is meaningful, and that a numerical repeat is smaller than the effect of interest. Check truncation and action validity before calling low success a learning failure.
- **Decide on practical stakes.** Before seeing development results, document a minimum useful change in points, calls or tokens for the particular deployment. Use a provisional 2 pp exact-call change, 3 pp live-win change or 10% cost reduction at preserved success to size pilot extensions when no domain-specific criterion exists. These are planning assumptions, not significance thresholds. Power the actual test from clustered discordance. Set a separate tolerated harm margin for cost claims.
- **Spend both ways.** Repeat a promising estimate across histories and at least one changed setting. Also repeat a consequential null or counterexample to estimate a credible upper bound. Expand inconclusive but well-supported comparisons if precision is affordable. Diagnose low movable mass, insufficient recall, saturation and reward floors separately. Preserve failures. Never stop a seed series because a p-value crossed a line.
- **Require a practical comparison.** Compare the strongest cheap deployable rule to the proposed intervention, including extra rollout, verifier, storage, scoring and retraining costs. A diagnostic gap may survive even if there is no deployable advantage. Keep those conclusions separate.
- **Check in at decision points.** Hand back evidence after the first verified multi-seed results across both investigations, after a strong external replication or contradiction, and before freezing the next independent evaluation. A well-measured null qualifies. Summarize what would change the paper, which result might be an artifact, and the next most discriminating experiment.

## Compute and launch sequence

**More jobs are feasible.** There is no user-imposed spending cap for this phase. The previous phase's local window expired on 22 December. The [new launcher](jobs/checkin1.py) uses a separate receipt directory and leaves the historical ledger and deadlines intact. The following estimates are from the December 21 planning pass. Use the [handoff](AGY_CHECKIN1.md) for current launch instructions.

| Constraint | Checked on ICE, 21 December 2026 UTC |
|---|---|
| Personal queue and usage | Empty at 21:48 and 22:05. Read-only `cl_usage.snapshot(save=False, verbose=True, incremental=True)` returned 644.7806 GPU-hours including prior work, zero reservations. The previous **local** ceiling would leave 119.2194 GPU-hours. |
| Old launcher | [Window](notes/900_window.md), [accounting](src/cl_usage.py) and [launcher](jobs/cl_launch.py) set 764 cumulative hours, stop 22 Dec at 02:05 UTC, eight one-GPU lanes, 55 minutes per job and 46 active or queued GPU jobs. At 22:05 UTC the nominal remaining four hours permitted at most 32 GPU-hours on eight devices even before queue delays and launch checks. These are historical planning choices. |
| Actual scheduler | `scontrol show partition coe-gpu` reports H100 and H200, maximum 16 hours. `sacctmgr show qos coe-ice` reports 50 submitted jobs per user, 960 GPU-minutes and 30,720 CPU-minutes per job, and 1,920 GPU-minutes per user across running time reservations. [Slurm's definitions](https://slurm.schedmd.com/sacctmgr.html) distinguish these from cumulative allowances. Eight 55-minute jobs reserve 440 GPU-minutes. Eight four-hour jobs would consume all 1,920. No 764-hour cumulative limit was visible. Other account limits, fair share, maintenance and availability still apply. |
| Storage | `pace-quota` showed scratch 657.4/1,024 GB and 874,633/1,000,000 files, leaving about 367 GB and 125,367 entries. Home was 28.1/30 GB. Use scratch for caches, pack trajectories, deduplicate models, and estimate image and checkpoint footprints before downloading. Cluster-wide utilization can hide user limits. |
| Models | The machine's `/etc/motd` explicitly prohibits Qwen and DeepSeek under the [state software rules](https://gta-psg.georgia.gov/psg/prohibited-software-services-ss-22-002). Exclude those recommendations and check derived checkpoints. Use cached OLMo 2 1B/7B for pilots, cached 13B and Zephyr for four-display transfer, then Olmo 3 7B and [Olmo 3.1 32B Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct) subject to runtime, provenance, context and memory checks. A family or post-training change confounds a pure size comparison. |

**Measured anchors.** Medians in the [local allocation ledger](results/cl/allocations.csv) for completed jobs, including setup. A 7B Study 834 H100 fit took 808 s (7 jobs). One 881 collection took 207 s (7), one 883 two-wave branch 390.5 s (44), a 7B 852 H200 schedule 559 s (15), and a 7B H100 888 interactive shard 517 s (45, range 336–1,121). This makes resampling training histories affordable. It does not predict enterprise rollout or 32B throughput.

| Wave | First work to dispatch | Sizing and decision |
|---|---|---|
| 0 · CPU and feasibility | 920 data census, independent swap scorer, 915 hard-negative analysis and archive coverage baselines. In parallel, test simulator reset and model templates. | CPU first. Then 4 single-GPU smoke tests × 20 min, at most 1.33 GPU-hours requested. Stop a broken parser, missing verifier or context overflow before scaling. |
| 1 · Balanced reproduction | Three independent 7B parents, three first collections, T/I/C/U/fresh branches per parent. Score crossed selectors and oracle continuations. Run a smaller 1B sanity check. | Using the old two-wave shapes, $3(808+207+5\times390.5)/3600=2.47$ H100-hours at medians before extra scoring. Plan 5–9 GPU-hours including the smaller run, audits and variance. This is an estimate. |
| 1 · External pilot in parallel | Two parent–descendant pairs on two renderings and a small ALFWorld paired recovery test. | Size 8 model/interface shards and 12 interactive shards at up to 45 min each, 15 GPU-hours requested. Measure successes, paired discordance, cost and truncation. Size the enterprise expansion from its own pilot. |
| 2 · Forecast and loops | 1B dose/reversal, then 7B. Four-wave ordinary streams and factorial clones. Start with two histories for engineering, then complete the declared set. | Six dose levels × two complementary fits × three histories gives 36 fits per size before reversals. At 834 medians of 319/808 s, about 3.2/8.1 GPU-hours for fits alone. First measure one complete new wave with all logging and verification. |
| 3 · Conditional scale and confirmation | Strong-model replication, reward training, larger released panel or graph repair according to results. | H200 first for 32B. Measure peak memory, model and simulator time, context fit and failure rate. Forecast GPU-hours as jobs × observed seconds × GPUs / 3,600, separately for development, repeats and confirmation. |

The first two pilots plus smoke tests request or estimate roughly **21–25 GPU-hours** in total, with no guarantee they would finish in the historical window. Keep H100s as the default for matched 1B/7B comparisons and H200s for larger models or longer contexts. Hold the device class fixed within contrasts. Keep eight lanes initially for continuity, with room for CPU verifiers under the 50-job limit. Recheck live limits before every finite batch. Use actual accepted Slurm IDs, unique tags and independent CPU checks after success. Keep failed jobs in accounting. The [wrapper](jobs/run.sh) uses account `ece`, partition `coe-gpu` and QoS `coe-ice`. Run training on compute nodes only. Protect old results and reserve hashes.

## How the paper should change with the evidence

| Evidence that survives a fresh test | Working title and main figure | Claim to leave out |
|---|---|---|
| Recorded successes predict new dependence, re-pairing attenuates it, and a shifted policy pays a verified cost | **When Agents Learn to Expect Help**. Trace one cohort from independent aid assignment through accepted experience to next-round error and a preventable task loss. | Inevitable amplification, unless the longitudinal test establishes it. |
| Training improves both components and the split depends on access, regime or payload novelty | **What Do Agents Learn from Their Own Successes?** Show the four crossed outcomes before and after calibration, then a verified novel-action control. This is today's strongest lead. | Broad capability acquisition from a greedy exact-match improvement. |
| Released lineages have excess sensitivity, replicated under randomized updates, with recovery costs or reliable repair | **How Training Ties Agents to Their Interfaces**. Plot parent-adjusted losses, repaired and broken cases, then wins against retry cost. | Attribution of opaque public training histories to our exact mechanism. |
| Effects appear chiefly with persistent assignment, and interactive recovery is cheap | **When Replay Changes Which Skills an Agent Can Use**. Show the hidden controlled effect, the dose where fresh replay helps, and where feedback absorbs it. | General claims about natural self-improvement or deployed agents. |

If both investigations succeed, lead with a single chain from accepted experience to selection, execution and task value. If only the incomplete-archive method wins, require comparisons against fresh replay and prior-aware calibration on at least two changing inventories before considering a methods-led paper. Preserve the controlled study as the fallback in every outcome.

**Eight-page structure.** Open with two complete policies before and after a prespecified change. Pages 2–3 give the matched intervention and its quantitative prediction. Page 4 gives the natural stream or the strongest counterexample. Page 5 gives the crossed components and one case the offset misses. Page 6 compares prevention and repair with their costs. Pages 7–8 show live transfer, recovery, nulls and limitations. Put one main question in each figure. Keep the indexed supplement auditable, with full seeds, algorithm details, raw denominators, deviations, benchmark mappings and negative cases. Trim repetition before reducing evidence.

**Deliverable for other researchers.** A small evaluation package should accept a renderer, checkpoint, archive and verifier. Return the policy comparison, dependence contrast, four crossed outcomes, paired intervals, cost and a CPU-only reconstruction example. Document training and redistribution terms before release. Keep the paper focused on learning across completed requests, with a single-action result sufficient for the thesis.

**Timing.** If ICML 2027 is the target, the [official dates](https://icml.cc/Conferences/2027/Dates) list 14 January for abstracts and 22 January for papers, Anywhere on Earth. Use the first week for 920 and the two pilots, the next for independent histories and prediction, and the following week to lock and run the strongest external test. Keep the last week for writing, checking and releasing what can be shared. Under a longer schedule, add a second training regime and broaden the audit. Do not let a 14-week benchmark wishlist displace a well-powered answer.

---

<details>
<summary>Reproduce the two exploratory calculations from existing development files</summary>

Run from `research/` at code revision `f29d88f` with `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 -B` and NumPy. The script below is read-only. It requires the local result directories excluded from Git. It checks source hashes for the primary inputs and matches 916's saved all-display and unaided exact-call means for each scoring rule, arm group, size and update. Reuse of an original grade when the prefix already matched follows [decode916](src/decode916.py). The direct decoding spot check in 920 is still needed for an independent validation.

The first output gives the number of movable records and nonzero tools, then policy value and the aligned contrast. The swap output gives $V_{00},V_{10},V_{01},V_{11}$, gain, selection, execution and interaction with paired intervals in the same order. The final difference for each update gives the unadjusted minus calibrated change in gain, selection and execution.

```python
from pathlib import Path
import csv, json, hashlib
import numpy as np
from decode916 import ARMS, syntax

root = Path('results/program')
def read(p):
    return json.loads(p.read_text())

def checked(p, digest):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    return p

src = root/'878'
def cohort(name):
    return read(checked(src/(name+'.json'), read(src/'checked.json')['files'][name]))

keys = [x['key'] for x in cohort('end')]
truth = {x['key']: x for x in cohort('end_truth')}
for m in ('olmo7', 'olmo1'):
    v = root/'884'/m
    hashes = read(v/'checked.json')['files']
    z = np.load(checked(v/'val.npz', hashes['values']))
    meta = list(csv.DictReader(checked(v/'meta.csv', hashes['meta']).open()))
    loc = {x['key']: i for i,x in enumerate(meta)}
    assert len(loc) == 460 and set(keys) == set(loc) == set(truth)
    assert ''.join(z['views']) == 'DFRL' and z['metrics'][0] == 'joint'
    assert tuple(ARMS) == ('X1','Y1','X2','Y2','X3','Y3','B')
    groups = sorted({(x['at'],x['api']) for x in meta})
    api = [meta[loc[k]]['api'] for k in keys]
    idx = np.array([[i for i,a in enumerate(api) if a==g] for _,g in groups])
    assert idx.shape == (46,10)
    rng = np.random.default_rng(50916)
    W = np.zeros((10000,46))
    for stage in sorted({s for s,g in groups}):
        j = [i for i,(s,g) in enumerate(groups) if s==stage]
        W[:,j] = rng.multinomial(len(j), [1/len(j)]*len(j), size=len(W))
    W /= 46
    def report(label, x):
        a = 100*x[idx].mean(1)
        print(m,label,a.mean(0).round(3),np.percentile(W@a,[2.5,97.5],axis=0).T.round(2))
    values = z['values'][[loc[k] for k in keys],:,:,0].astype(float)
    def raw(tag):
        return np.stack([values[:,z['labels'].tolist().index([a,tag])] for a in ARMS])
    b = root/'881'/m/'B'
    accept = read(checked(b/'experience.json',read(b/'checked.json')['feedback']))['accept']
    dose = dict.fromkeys(api,0)
    changes = 0
    for x in cohort('one_truth'):
        D,F,R,L = accept[x['key']]
        n = D+F+R+L
        changes += (D*L != F*R)
        dose[syntax.hx(x['action'])] += 6*(D*L-F*R)//max(n,1)
    sign = np.sign([dose[a] for a in api])
    print(m,'records and tools',changes,np.count_nonzero(list(dose.values())))
    diff = raw('I1')[-1] - raw('T1')[-1]
    report('I-T value, aligned T-I',np.column_stack(
        [diff.mean(1),-sign*(diff @ np.array([1,-1,-1,1]))/2]))
    S,E,parts = {},{},{}
    for tag in ('0','T2','U2'):
        def folder(name):
            return root/'916'/name/'selftrain'/m/tag
        plan = read(folder('plans')/'plan.json')
        p = np.load(checked(folder('plans')/'preds.npz',plan['preds_sha']))
        y = p['oracle_name']
        if tag=='0':
            ref = y
        assert np.array_equal(y,ref) and y.shape==(7,460,4)
        e = raw(tag)
        seen = set()
        for path in folder('decode').glob('*/calls.json'):
            calls = read(checked(path,read(path.parent/'checked.json')['calls']))
            for arm,table in calls.items():
                f = ARMS.index(arm)
                seen.add(arm)
                for (i,j),k in np.ndenumerate(y[f]):
                    c = table.get(f'{i}:{j}:{k}')
                    if c is not None:
                        e[f,i,j] = syntax.check(c,truth[keys[i]])[1]['joint']
        assert seen == set(ARMS)
        E[tag] = e
        rows = list(csv.DictReader((folder('score')/'summary.csv').open()))
        for s in ('raw_name','arch_prior','oracle_name'):
            S[tag,s] = p[s]==y
            a = S[tag,s]*e
            row = next(r for r in rows if (r['subset'],r['method'],r['metric'])==('all',s,'joint'))
            np.testing.assert_allclose([a[:6].mean(),a[:6,:,0].mean(),a[6].mean(),a[6,:,0].mean()],
                [float(row[k]) for k in ('xy_all','xy_D','b_all','b_D')],rtol=0,atol=1e-10)
            if tag=='0':
                continue
            for view in ('all','D'):
                def value(i,j):
                    u = (S[i,s]*E[j])[:6].mean(0)
                    return u.mean(1) if view=='all' else u[:,0]
                a,b,c,d = [value(i,j) for i,j in [('0','0'),(tag,'0'),('0',tag),(tag,tag)]]
                parts[tag,s,view] = np.column_stack([a,b,c,d,d-a,(b-a+d-c)/2,(c-a+d-b)/2,d-b-c+a])
                report((tag,s,view),parts[tag,s,view])
        if tag!='0':
            report((tag,'uncalibrated minus calibrated, D'),
                   parts[tag,'raw_name','D'][:,4:7] - parts[tag,'arch_prior','D'][:,4:7])
```

</details>
