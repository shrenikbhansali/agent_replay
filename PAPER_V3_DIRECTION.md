# Tie-Breaking Is Supervision

**ACL manuscript decision · Results through [8ac188a](https://github.com/shrenikbhansali/agent_replay/tree/8ac188a) · [Previous assessment and archived queue analysis](https://github.com/shrenikbhansali/agent_replay/blob/9674a87/PAPER_V3_DIRECTION.md)**

**For Antigravity on ICE** use [the experiment addendum](ANTIGRAVITY_V3_EXPERIMENTS.md) for additions to the existing Slurm queue. This memo explains how to interpret the results. The [status log](ANTIGRAVITY_STATUS.md) tracks the original recovery effort. The A40 campaign has ended.

**The strongest new application is predicting the benefit of a solver upgrade.** Keep the discovery that assigning equally correct solutions differently teaches a rule for later disagreements. Give it a practical test that the new jobs make possible. **When a team improves one component of a system, how much of that improvement reaches the user, and can the training log tell us in advance?** For this question the best evidence is a comparison of the *same reader, trained two ways*, before and after the same solver substitution.

> Two students see the same questions, the same proposed solutions and the same multiset of correct targets in each update. They agree on every example where only one proposal passes. Yet they learn opposite rules from the ties. Later, an upgrade to one solver helps both students. Which student benefits more depends on where its answer appears.

The first three sentences summarize the matched v2 experiment. The upgrade result comes from a separate, preliminary SQL panel. It needs independent replication before the whole paragraph can describe one experiment.

* **Working title today — Which Correct Answer Wins? How Tie-Breaking Shapes the Errors Language Models Make.** This version stands on the matched experiments and public-data evidence already available.
* **If the upgrade result replicates — Who Benefits from a Better Solver? How Tie-Breaking Shapes Learned Selection.** This is my preferred outcome for an oral submission. It connects training data, model learning and changes to the agent harness through a measurable decision. A remedy can fail and the central result can still stand.
* **What would change the title.** Look for an independent upgrade experiment on a second benchmark, plus a paired uncertainty interval. Preserve the existing causal claim if that replication fails.

## The result that changes the recommendation

### Two candidates let us isolate the return on an upgrade

In [E8.1](results/oral/e81_solver_upgrade/summary.json) the **reader** is Qwen3-8B or OLMo 3 7B with a frozen adapter. OLMo stays in the pool. Replace the Qwen3-8B **solver** (50.28%) with Qwen2.5-32B (61.86%) on the same 881 BIRD questions. Use the same slot before and after. The reader can generate its own SQL. We score the whole workload, including cases where both solvers fail.

**Exploratory calculation updated at the transfer.** Use seeds 131101–131103 for Qwen and 131102–131103 for OLMo. Within each reader, these seeds occur in all three trained arms. The values are gains in percentage points from upgrading a solver in place.

| Reader | Training rule | Solver kept first | Solver kept second | Average over orders | First minus second |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | First | +9.88 | +5.83 | +7.85 | +4.05 |
| Qwen3-8B | Last | +5.64 | +9.38 | +7.51 | −3.75 |
| Qwen3-8B | Equal | +6.47 | +6.55 | +6.51 | −0.08 |
| OLMo 3 7B | First | +7.15 | +2.33 | +4.74 | +4.82 |
| OLMo 3 7B | Last | +2.21 | +6.75 | +4.48 | −4.54 |
| OLMo 3 7B | Equal | +3.29 | +3.75 | +3.52 | −0.45 |

**The better slot reverses with training in both model families.** Pooling First and Last, replacing a solver in the favored slot buys an extra **3.90 pp for Qwen and 4.68 pp for OLMo**. Equal has a smaller interaction. The [trainer](src/exp1311_wave5_scale_and_mechanism.py#L187-L225) repeats one target on both orders for Equal. Keep [v2](paper/v2/selection.pdf) as the proof of exact matching pending checks of the retained examples after length filtering and batch trimming.

**Reproduction and inference.** In the [E8 report](src/exp1314_wave8_solver_upgrade.py), the second-slot gain is `gain_32b_last_vs_orig_o37_first_pp`. The first-slot gain is `regression_32b_last_vs_orig_qwen_first_pp` plus `upg_order_gap_32b_first_minus_last_pp`. Join each field's `per_seed` vector to the IDs in `checked_score_digests` in the report loop's order, then intersect. Half the difference between the First and Last rows' final column equals **H after − H before** in [v2's notation](paper/v2/prediction.tex). The earlier −0.28 pp estimate compared moving the solver and replacing it simultaneously on two seeds. Qwen First gains +5.83 pp [2.91, 9.66] keeping that solver second on all three seeds. The same ten databases recur across readers, so an independent benchmark and paired interval for the interaction matter.

Multiplying the 11.58 pp solver gain by the earlier three-seed E5 conflict sensitivity gives about 4.49 pp for Qwen and 6.55 pp for OLMo. These are retrospective predictions using overlapping SQL items. The independent test should compare the frozen rule with zero change, full copying, a pooled slope and a slope fitted to the original pair.

### Four candidates expose a real choice among training policies

[E8.1's four-solver pilot](prereg/e81_solver_upgrade.yaml) replaces Granite with 32B and reorders the other solvers under a constructed size-based rule. It tests the combined change. It cannot isolate a same-slot upgrade. Use the same distribution over the rule and its reverse before and after. Here is a **retrospective 50/50 example** for one Qwen seed, calculated from the two order means.

| Policy | Original pool (%) | Upgraded pool (%) | Gain (pp) |
|---|---:|---:|---:|
| Preserve collection order (Logged) | 55.90 | 60.22 | +4.31 |
| Independently redraw display order | 54.37 | 61.92 | +7.55 |
| Auxiliary verification head | 55.28 | 61.75 | +6.47 |
| Generate verification tags | 57.66 | 59.88 | +2.21 |

Redraw trails Logged by 1.53 pp before and leads by 1.70 afterward. That is a **3.24 pp change in relative performance**. Under this illustrative two-order mixture, a team choosing between these two policies breaks even when about 47% of requests use the new pool. This follows from weighting −1.53 and +1.70 by old and new traffic shares. The threshold changes with the order policy. With the size-based order alone, Redraw already wins before the upgrade. All five reported remedies beat Logged with 32B last, and all five trail it when that order is reversed. The 32B solver alone reaches 61.86%, within 0.06 pp of Redraw's order average. No case for purchasing an aggregator follows yet. A more valuable result may be a test for when to bypass it.

## What remains open

The [final transfer record](https://github.com/shrenikbhansali/agent_replay/blob/8ac188a/ANTIGRAVITY_STATUS.md) documents 502 verified runs. The two-solver result now covers both readers on one SQL bank. The four-solver upgrade still needs replication across seeds under an isolated same-slot replacement. [E1.5](prereg/e15_zephyr_h4_dpo.yaml) covers the public preference replay. A visible-choice public intervention and transfer to new operations remain separate tests. See the [ICE addendum](ANTIGRAVITY_V3_EXPERIMENTS.md) for the experimental designs.

### How the remaining results can change the lead

1. **Promote solver upgrades** if the training-by-slot interaction has the predicted direction in both readers, survives a direct paired test and replicates on a second independent workload. If only the interaction survives, recommend evaluating upgrade sensitivity. Claim practical gains only if the full system beats the simple alternatives at measured cost.
2. **Promote public training data** if changing tied preferences alone in the cited H4 recipe moves held-out behavior, with an independent behavioral endpoint and corroboration in a second workflow. This is the best alternative if the SQL upgrade result shrinks. Current H4 SFT and SQL DPO cannot jointly establish that result.
3. **Promote continual learning** only if a realistic mixed stream shows the effect being acquired or amplified over rounds, persists across independent starting checkpoints, and changes final task success. A plateau on pure ties or a bonus that explicitly rewards one position is insufficient.
4. **Otherwise keep the controlled discovery.** If effects vanish on transformed outputs or ordinary workloads, show the boundary. If a fallback wins, make the audit and the fallback the prescription. Maintain separate drafts for a broad memory paper and a deployment remedy.

## How the two reviews change the choice

The [original reviews and companion plan](CHECKIN1_SYNTHESIS.md) pull in two useful directions. The first reviewer wanted evidence that real self-improvement pipelines create reliance on the interface. Answer with the public audits, matched retraining and multi-round tests. The second asked whether apparent capability changes reflect what a model can do or how it accesses that ability. Answer with the same question in opposite orders, followed by unaided and transformed-answer controls. A reversal shows that the model can produce the answer under one presentation. It cannot establish that the model can solve the task independently.

The two later research plans sharpen those demands. Here is how I would resolve their different priorities.

| Advice | What the new evidence earns | Editorial decision |
|---|---|---|
| [Selection plan](reviews/v2/SELECTION_RESEARCH_PLAN.md) asks for causal isolation, a conditional rule hidden by marginal balance, a real workflow, a transformed answer and a prospective decision. | Strong isolation, one striking conditional example, real data and real retraining. The transformed task is weak and the joint forecast is open. | Make the controlled contrast and its hardest counterexamples central. Require an actual decision under a fixed deployment rule. |
| [Spotlight plan C](reviews/v2/SPOTLIGHT_RESEARCH_PLAN_C.md) asks whether the phenomenon extends beyond position, small students, supervised training and constructed data. It sets a high bar for practical improvements. | Source tags, nine readers, prompt-only training and a released checkpoint comparison broaden the finding. No single system clears all its fidelity, competence, scale and cost criteria. | Use that breadth to challenge one explanation at a time. Retain the full evidence in the appendix. Drop the universal mechanism and general-purpose remedy claims. |
| [Independent critique](reviews/verified-successes/AG_INDEPENDENT_REVIEW.md) showed that simple deterministic alternatives could beat earlier learned fixes. | A solo solver is competitive after the upgrade. Copyable outputs transfer strongly, while requiring a new answer largely removes the measured effect. | Compare against a direct fallback at measured cost. Test where learned selection stops helping. |

The practical test also separates the two original reviewers' concerns. Even a model that picks the right solution more often after an upgrade may perform poorly when the harness is removed. Report the assisted and unaided scores separately, with the untrained reader beside both.

## Four exhibits supporting the decision

### 1. The extra label exists in actual training data

Start with a single recovered H4 example, showing both scores, original slots, model names and chosen response. Show two routes side by side.

* **Prompt only.** In [H4 UltraFeedback](results/oral/e12_dataset_audit/summary.json), 17,407 of 61,113 aligned SFT rows have distinct tied maxima after normalization. In the preference split, 7,387 pairs have equal scores. Among the 7,289 with distinct responses, **7,280 choose the earlier original slot**. Raw lists are nearly always sorted by model name (63,207/63,967). The statistic directly measures slot, so report the ordering audit separately. An equal recorded score does not establish equal human quality.
* **Alternatives visible.** In [OpenMathReasoning GenSelect](results/oral/e12b_genselect_audit/summary.json), three of fourteen shards give 121,204 records, 38,824 gradable examples and 8,706 distinct ties among teacher-accepted solutions. The earliest passing candidate wins 57.02% versus 38.10% under uniform choice within each set. This is an observational association. Rank can carry information about quality. The [15-pipeline review](results/oral/e11_code_audit/summary.json) is purposive and PRM800K Phase 1 supplies a useful null. Keep HelpSteer2’s simulated length effect, CodeContests’ many valid alternatives and Arena’s human ties as context. They measure different stages of selection and cannot support a field-wide prevalence estimate.

An [H4 discussion](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/discussions/5) already flagged equal scores and first-maximum selection. [Tie-aware DPO](https://arxiv.org/abs/2409.17431) and [work on spurious preferences from ties](https://arxiv.org/abs/2605.11134) narrow the novelty claim. Our contribution should be identifying a *directional rule*, changing it under matched supervision, and testing where that learned rule predicts errors.

**Keep the causal links separate.** The [Zephyr recipe](https://github.com/huggingface/alignment-handbook/blob/main/recipes/zephyr-7b-beta/dpo/config_full.yaml) uses H4 preference data. Its [SFT-to-DPO comparison](results/oral/e13_l3_probes/summary.json) shifts the summed log-probability margin toward earlier candidates by 30.98 nats, versus −3.13 and −3.95 in two other model lines. The 562 probes reconstruct earliest versus latest tied maxima. Only 270 distinct equal-score pairs occur in the released test preferences. The checkpoint contrast changes many training decisions at once.

In [E1.4](results/oral/e14_h4_sp/summary.json), changing which tied SFT target is retained, with **no alternatives in the input**, moves that held-out margin by +1.65 nats for OLMo and +1.93 for Qwen. Random selection lies between the extremes. This identifies a change in what is imitated. A prompt-only model cannot observe a hidden slot. The 256-item local IFEval changes disagree in sign (−1.17/+1.56 pp). Two paired seeds per family are available. Reconcile the requested third seed, actual examples consumed after batching and truncation before claiming complete replication.

### 2. Assigning the same correct targets differently changes future decisions

Use [1219](results/program/1219/all.json) and [1220](results/program/1220/all.json) as the proof. Present each permutation twice in the same optimizer step. On distinct ties, First assigns the first passing target in each display and Last assigns the last. Both targets enter each history equally. Hold prompts, updates, single-winner assignments and paired initializations fixed. Define **D** as accuracy with the sole winner first minus accuracy with it last and **Δ** as half the difference between the First and Last fits' D values, in percentage points.

* Across three paired seeds, training on Spider yields Δ of 20.9–38.9 pp on Spider and BIRD for OLMo and Qwen. On BIRD, OLMo reverses success in the trained direction 370 times versus twice the other way, counting question–seed pairs. Both models can score 50% across orders on the very same item. Keep [v2's reversal diagram](paper/v2/priority.tex).
* Of 703 distinct Spider training ties, [693 survive two database perturbations](results/program/1238/all.json). [Gemma 4 12B and Mistral 24B](results/program/1223/triple.json) extend the SQL finding. In arithmetic, 692 of 720 training questions have distinct correct derivations. The target number matches across policies in every input slot, including the 28 single winners. Δ reaches 20.5–70.5 pp on GSM8K and SVAMP. Report strict-format scores beside numeric ones.
* Changing the preferred **label** while counterbalancing position gives +68.89/+51.73 pp for [arbitrary tags](results/oral/e24_e25_nonpos_dose/summary_src_arb.json) and +67.79/+50.23 for [model names](results/oral/e24_e25_nonpos_dose/summary_src_model.json), OLMo/Qwen. This is trust in a displayed label. The underlying generator need not have earned it. [Length](results/oral/e24_e25_nonpos_dose/summary_length.json) gives +12.8/+10.5 with a changed target distribution.
* **Can a balanced audit miss the rule?** With a marker reversing the favored position, [pure ties](results/oral/e23b_c2_pure/summary.json) yield a 99.91 pp interaction for OLMo while both global effects pass ±2 pp equivalence. Qwen gives 50.58 but one global effect is −5.82. In [mixed supervision](results/oral/e23_c2/summary.json) the interactions are only 2.77/0.69 in one seed. Show all three results in the same panel. This is a constructive failure of a marginal audit, with a clear boundary.
* **When two cues disagree**, [E2.4d](results/oral/e24_e25_nonpos_dose/summary_pos_x_src.json) needs a sign check before interpretation. In the [aligned arm](src/exp1307_nonpos_and_dose.py#L204-L221), the preferred tag is A and the preferred position is first. On one OLMo seed, the conflicting-cue gap is +1.04 pp. In the opposed arm, the first slot is now paired with **B** during training. The reported +71.28 compares first/B to last/A, where the learned cues agree. The comparison in conflict is first/A versus last/B, or D_pos + D_src = **+18.34 pp**. Report both crossed cells with paired intervals, and counterbalance label-to-generator assignments. The current source-only construction repeatedly selects the OLMo text on ties.
* A [55/45 versus 45/55 assignment](results/oral/e24_e25_nonpos_dose/summary_dose.json) still gives 9.52/8.13 pp in one seed. It is a sensitivity test. The observed GenSelect frequency has a different denominator and number of candidates. [Different implementations](results/oral/e24_e25_nonpos_dose/summary_tau_kappa.json) of similar aggregate exposure also diverge. Retain [dose diagnostics](results/oral/e24_e25_nonpos_dose/summary_dose_mech.json) and [audit simulations](results/oral/e43_tie_audit/summary.json) as supporting material.

### 3. A stronger reader can make fewer errors while its remaining errors stay directional

**Exploratory analysis for the scale figure.** [E5](results/oral/e5_scale_mechanism/summary.json) uses the same 289 unique-winner conflicts, two fits, both orders and three seeds for each reader. The [database split](src/exp1306_c2_conditional.py) uses 21 training and 10 held-out databases from BIRD training data. Label this separately from v2's 457 BIRD conflicts. Reuse across waves makes this a development panel.

| Reader | Mean conflict accuracy A (%) | Δ (pp) | Errors against / with trained priority | Share against (%) |
|---|---:|---:|---:|---:|
| Qwen2.5 7B | 74.08 | 38.70 | 785 / 114 | 87.32 |
| Qwen2.5 14B | 77.36 | 35.58 | 701 / 84 | 89.30 |
| Qwen2.5 32B | 82.04 | 27.62 | 551 / 72 | 88.44 |
| Qwen3 8B | 75.03 | 38.75 | 769 / 97 | 88.80 |
| Llama 3.1 8B | 72.90 | 41.87 | 833 / 107 | 88.62 |
| OLMo 3 7B | 62.26 | 56.57 | 1,145 / 164 | 87.47 |
| OLMo 2 13B | 56.72 | 63.84 | 1,304 / 197 | 86.88 |
| Granite 3.3 8B | 61.51 | 48.73 | 1,090 / 245 | 81.65 |
| Phi-4 14B | 79.04 | 32.24 | 643 / 84 | 88.45 |

For Qwen2.5-32B, accuracy is **95.85% when the sole winner occupies the trained slot and 68.22% otherwise**. Each side has 1,734 opportunities. Of 623 pooled errors, 551 fall on the latter side. Plot the two accuracies first and the share second. Mark the 32B quantized LoRA configuration. Avoid implying a controlled comparison of parameter counts across families.

With equal opportunities the two accuracies are A ± Δ/2. Consequently the percentage of errors against priority is **50 + 25Δ/(100 − A)** when A < 100. This is a re-expression of the same measurements. It does **not** estimate the fraction of mistakes caused by training. The headroom bound |Δ| ≤ 2 min(A, 100 − A) makes a shrinking absolute effect easier to interpret. Reproduce the counts from the repository root with

```python
import json
from pathlib import Path

report = json.loads(Path("results/oral/e5_scale_mechanism/summary.json").read_text())
for row in report["scale_ladder"]:
    d = row["Delta_pos_pp"]
    n = 2 * d["n_items"] * d["n_seeds"]
    errors = 100 - row["trained_acc_pct"]
    against, aligned = [round(n * (errors + s * d["point"] / 2) / 100) for s in (1, -1)]
    print(row["model"], against, aligned, round(100 * against / (against + aligned), 2))
```

Confirm the reconstructed counts from flags. Resample databases and paired seeds jointly across models, keeping both fits and displays together, and recompute the ratio in every draw. Include neutral assignment, stricter grading and executable-only controls. Do not treat the opportunities as independent trials. A retrospective check already limits generality. The same calculation gives 75–84% on v2's SQL-trained SQL panels and only 52–58% on SQL-trained OLMo/Qwen tested on arithmetic. Test a predeclared interval on an independent bank before claiming stability.

**Two different forecasts.** [E7](results/oral/e7_unified_mechanism/summary.json) uses base conflict error to predict Δ on the same SQL bank. Leave-one-model-out MAE is 2.92 pp versus 9.50 for log parameter count. In my additional check, leaving out each of five model lines (pool Qwens and pool OLMos) and refitting both intercepts and slopes gives 2.73 versus 11.26 pp, averaging over nine readers. At 32B, Δ rises from 14.04 pp on 108 easy conflicts to 45.76 on 55 hard ones. Across nine readers, the correlation of base error with raw Δ is +0.976 but with the share of errors against priority it is −0.36. Treat both as descriptive because the latter statistic divides by post-training error and the same items recur. But SQLite execution previews give OLMo **20.33 pp versus 56.75 predicted** and Qwen 16.38 versus 23.11. The relation is useful within this setup. It fails as a general mechanistic explanation.

[v2's forecast](paper/v2/prediction.tex) instead estimates **H**, half the change in the First-minus-Last full-benchmark gap when a designated solver moves from last to first. Conflicts won by opposite solvers contribute with opposite signs. If sensitivity is symmetric and the rest contributes zero on average, H is approximately the solver accuracy gap times prior sensitivity (as a fraction). Keep the Spider example where 38–41 pp on conflicts becomes roughly 1 pp overall. Add the reviewer's pooled baseline. I averaged the two student forecasts within each dataset and solver pair before scoring each student. On [eight new-pair cells](results/program/1234/all.json), individualized versus pooled MAE is 1.29 versus 2.04 pp. On [four KaggleDBQA/WikiSQL cells](results/program/1252/all.json) they **tie at 0.54**. Forecasting the aggregate effect is promising. Individual calibration has yet to earn its complexity.

### 4. A balanced model can still be wrong

Use a full-workload plot with the unadapted reader, strongest solver and simple fallback drawn as reference lines. Report mean accuracy, **F** (minimum of the two fixed-order accuracies), **R** (fraction solved under both orders), invalid outputs, unaided accuracy and cost. Keep conflict sensitivity in a separate column.

| Evidence | What survives scrutiny |
|---|---|
| [1237 one-pass collection](paper/v2/utility.tex) | Redrawing display order *after* selecting a target improves R by 2.2–4.0 pp on SQL and 1.2–2.3 on math. Mean gains are small. Some SQL intervals cross the proposed −1 pp safety margin. This intervention also changes displays on single winners. |
| [E4 four solvers](results/oral/e4_k4_sql/summary.json), three seeds | Qwen verification tags reach 57.36% mean, with +3.33 pp in F [0.12, 5.68] and +4.43 pp in R [1.23, 7.27] over Logged. OLMo verification tags average 43.61% against Logged at 45.93%. The remedy is reader-dependent. |
| [E8 four-solver upgrade](results/oral/e81_solver_upgrade/summary.json), one Qwen seed | Keeping the size-based rule, Logged improves 52.67→57.66% (+4.99 pp [3.01, 7.10]). Redraw improves 54.03→61.52%. The paired order × policy interaction on the upgraded pool is +4.31 pp (p = 0.0528). This differs from the two-solver interaction above. |
| [E9 TabMWP development](results/oral/e9_tabmwp_h1/summary_dev.json), one seed | Qwen's mixed redraw arm has D = −3.28 pp and 87.4% unaided accuracy, yet its conflict accuracy falls from base 97.54 to **5.74%** and overall mean from 90.43 to 57.71%. It matches the weaker, shorter solution on 116/122 conflicts. OLMo's mean also falls, 87.86→60.86%. Length and source are confounded. Test them separately. |

The corrected [E4 calculation](src/exp1309_wave4_competence_and_remedies.py) distinguishes F from R inside the bootstrap. The [E8 results](results/oral/e81_solver_upgrade/summary.json) include separate same-order gains and paired policy comparisons. The size-based sequence is an assumed order. A latency claim needs observed arrival times.

**Read the two TabMWP regimes together.** The [development card](results/oral/e9_tabmwp_h1/summary_dev.json) includes a second Qwen pilot retaining 496 ties, 326 Phi-only and 10 Granite-only training questions. The mixed policy now scores 89.43% in both orders versus Logged's 89.71/88.00%. That is about **+0.58 pp mean, +1.43 pp weaker order, −0.28 pp stronger order and +21.15 pp unaided** (67.14→88.29). It still trails base on the mean (90.43%) and unaided (89.71%), and Phi alone on the task (90.57%). These verified pilot runs precede the sampler correction and must stay separate from the corrected protocol. This suggests a large avoidable loss of unaided performance. It does not yet identify what fixed it. Training pool, single-winner supervision, views and updates changed together across regimes. Cross capped versus natural supervision with redraw on/off and unaided mix on/off at matched cost on development data.

**Two acceptance standards.** Preserve the [campaign's remedy criteria](ORAL_EXPERIMENTAL_PROGRAM.md) for that claim. Across two domains and two families, require ≥50% sensitivity reduction, ≥1 pp gain in F with lower bound above zero, mean lower bound above −0.5 pp, competitive simple baselines, unaided loss ≤2 pp and echoes <1%. For a deployment recommendation also test the [selection review's proposed](reviews/v2/SELECTION_RESEARCH_PLAN.md) ≥2 pp shifted-workload gain with positive adjusted lower bound and ≤5% wall-cost overhead. Record verifier calls, GPU time and p50/p95 latency. State which criterion was set before evaluation. Do not switch margins after seeing results.

## Interpreting the remaining tests

The [ICE experiment addendum](ANTIGRAVITY_V3_EXPERIMENTS.md) consolidates all execution instructions. Separate replication on new TabMWP questions from transfer to a new task and solver pair. On development data, Phi alone won all 122 conflicts. That limits claims about symmetry. The [corrected sampler](src/exp1315_wave9_tabmwp_h1.py) must be evaluated with distinct run IDs to exclude pilot adapters.

[Transformed math](results/oral/e21_t2/summary_math_dev.json) gives −1.09/+1.04 pp within the ±3 pp equivalence margins after development changes. The Qwen Last forced-premise control is only about 39%. Contrast with [tool-call transfer](results/program/1248/sql_all.json) and [its math counterpart](results/program/1248/math_all.json) on BFCL and API-Bank. Arithmetic-trained students show effects of 27.6–40.2 pp on call structure and arguments without executing the calls. Transfer beyond copying remains open.

## What to retain outside the main argument

* **Preference training.** The updated [DPO report](results/oral/e6_algorithms/summary_dpo.json) and [paired-seed fix](src/exp1310_wave6_dpo_star_grpo.py#L772-L804) resolve the mismatch flagged in the last memo. At β = 0.1, OLMo shows +19.72 pp across three paired seeds and Qwen +10.90 pp across two. OLMo’s Equal arm has D = +11.42 pp across two seeds.
* **Continual learning.** [Five-round self-training](results/oral/e6_algorithms/summary_star.json) reaches 99.65–100 pp in round one in the displayed First arm. The [implementation](src/exp1310_wave6_dpo_star_grpo.py#L590-L635) uses only multiple passing solutions for that arm and resets the adapter each round. This is saturation. Test a mixed stream retaining unique winners, a shared initial bank, and a switch of collection rule halfway through. Separate retained behavior on old items from acquisition on new ones. [GRPO](results/oral/e6_algorithms/summary_grpo.json) reduces clean First/Last **half-gaps** from 57.27 to 5.62 pp for OLMo and 40.31 to 13.15 for Qwen after 80 steps. Two rollout seeds share one SFT initialization per arm. OLMo's explicit +0.15 first-slot bonus yields D = 85.29 pp. Test clean erasure with equivalence margins, independent SFT starts and an untouched second domain before making this the lead.
* **Prompt-only consequences.** On [MATH-500](results/oral/e3_sp_rft/summary_math.json) shortest beats longest by 4.40/3.87 pp under the local grader. Test length censoring and fixed budgets. On [MBPP](results/oral/e3_sp_rft/summary_code.json) lint violations fall 7.07/10.73 pp while pass@1 changes −0.33/−1.60. [SQL](results/oral/e3_sp_rft/summary_sql.json) plan penalties and conditional latency are informative proxies. None certifies a cost-free improvement. Keep [displayed H4/PRM800K](results/program/1232/all.json) distinct from prompt-only replication.
* **Memory and assistance.** [1247](results/program/1247/math_all.json) recovers Qwen unaided numeric scores from 16.68 to 92.27% and 19.50 to 94.20%, with strict scores only 72.48/65.37%. Compare solo training and direct fallback. [1241](results/program/1241/sql_all.json) and [1249](results/program/1249/sql_all.json) constrain routing claims. First-token interventions explain only part of withdrawal. [Live 1202](results/program/1202/unseen_all.json) averages +40.05 pp on ALFWorld and +6.10 on WebShop with a negative OLMo WebShop result. Different interventions and endpoints belong in the [separate research history](directions/PRIOR_WORK_FOR_NEXT_WAVE.md).

## Proposed abstract for the evidence we have

When a verifier accepts several answers, which one enters the training set? In a public preference dataset, the earlier response is selected in 7,280 of 7,289 distinct equal-score pairs. We isolate the effect of selection in a setting where a model sees both proposals. Two training histories preserve every input, every single-winner decision and the multiset of correct targets in every update. They differ only in how correct answers are assigned to displays on ties. On unseen SQL questions with a unique passing solution, putting it in the position favored during training increases accuracy by 21–39 percentage points. Learned preferences also follow source labels under balanced positions and transfer from arithmetic derivations to function calls. In an exploratory solver replacement study, two readers gain nearly identical accuracy on average, yet benefit most from placing the new solver in opposite slots. We show how to audit which answers are selected and measure the consequences when the system changes.

## Eight-page writing plan

| Pages | Rewrite from [v2](paper/v2/README.md) | Question the reader should be able to answer |
|---|---|---|
| 1 | Open with the two readers and opposite responses to a better solver if replicated. Otherwise open with a matched reversal. Give one real collection example. | Why would yesterday's training log matter after a solver upgrade? |
| 2 | Draw the four v2 presentations. Keep the loss cancellation and the input and target invariants. | How can identical targets produce different gradients? |
| 3–4 | Show the SQL and math reversals, strict grades, source labels, the conditional audit and its mixed-data failure. Connect public occurrence to the two observability settings. | Is it just a first-slot preference, a grading artifact or copying? |
| 5 | Show absolute accuracies across scale, residual error counts and the failed execution-preview prediction. | What does a stronger reader buy? |
| 6 | Derive how opposite winners cancel in H. Test the **change** in H under substitution against the pooled baseline. | When does a better solver help, and where does the gain go? |
| 7 | Compare fixed policies and the strongest fallback on the full workload. Include unaided and transformed-output limits. | Which system should a team deploy? |
| 8 | Discuss prior work, limits of the causal and transfer claims, and a short audit protocol. | What should a data curator do differently tomorrow? |

**Closing advice for the reader.** Log every passing alternative, its order, source and selection rule. Audit choices conditional on the passing set and relevant subgroups. Evaluate the old and new components in the same slots, then score the deployment policy and unaided use. Compare against using the strongest solver directly before adopting a mitigation.

**Evidence record.** This synthesis uses [v2's pinned inputs](paper/v2/evidence.json), the [ledger](RESULTS_LEDGER.md) and all 27 [oral result summaries](results/oral) at the transfer snapshot. All 27 match their verified report digests. This checks published artifacts only. It does not independently grade private generations. The new contrasts and traffic calculation are exploratory.

**Bottom line.** Keep writing the matched discovery now. Reserve the headline and the last two results pages for the test most likely to change how people evaluate a system. Both readers now show the interaction on SQL. A second independent upgrade workload, credible uncertainty and a simple fallback comparison are the missing evidence for making that the paper's central application.
