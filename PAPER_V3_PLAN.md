# ACL v3 paper plan

**Recommended title — Who Benefits from a Better Solver? How Tie-Breaking Shapes Learned Selection**

**Decision after the completed ICE campaign · 26 December 2026**

[Evidence snapshot at 488d138](https://github.com/shrenikbhansali/agent_replay/tree/488d138) · [Final results ledger](RESULTS_LEDGER.md) · [Earlier decision criteria](PAPER_V3_DIRECTION.md) · [Existing v2 manuscript](paper/v2/selection.pdf)

## 1. The decision

Lead with **how a choice between two successful training answers changes the benefit of replacing a solver later**. The earlier memo required a direct paired comparison in both readers and replication on an independent workload. The BIRD and LiveCodeBench experiments meet that standard. The most persuasive evidence comes from the same controlled intervention carried through to end-to-end task success in both domains.

The audience is anyone training a model to use proposals from tools, agents or other models. A *solver* produces a candidate answer. A *reader* sees the candidates and generates the final answer. The reader can copy, combine or ignore them. A team wants to know whether replacing one solver with a stronger one will help. The hidden variable is how the team chose training targets when several proposals passed.

**The opening exhibit should make the counterfactual visible.** On 340 held-out Python problems, the replacement solver beats its predecessor by 8.82 percentage points alone. An OLMo reader trained to take the first passing answer gains **6.18 points** when the solver occupies the first slot and **0.20** in the second. Change only which answer wins training ties and the gains become **0.69** and **4.71**. Both versions of the reader saw identical examples of how to reject wrong answers. The preferred slot reverses. A fixed tendency of the base model to prefer earlier text cannot by itself explain that reversal.

Plan the paper around three contributions, in order.

1. **Identify the training signal.** Assigning the same correct targets to different presentations on ties changes behavior on new questions where only one solution passes.
2. **Measure its consequence.** The same intervention changes where a solver upgrade pays off by **4.80–5.60 points** across two executable workloads and two reader families. The effect is measurable on all questions, including those where neither proposal passes.
3. **Give teams an evaluation procedure.** Compare the old and new solver in each slot. Check absolute accuracy against a simple fallback. Redrawing order can make gains less sensitive to placement while making the system worse.

This changes the emphasis of [v2](paper/v2/README.md). Its tie experiment supplies identification. The upgrade experiment supplies the reason to care. Public training data show why the intervention is plausible. The failed fixes determine the advice. Keep the earlier [replay paper](paper/replay/replay.pdf) and [other directions](directions/README.md) separate.

## 2. The central experiment and its interpretation

### What is held fixed

Train **First** and **Last** from the same initial reader with paired seeds. Present each retained question in both orders. When only one proposal passes, both fits receive it in both orders. When distinct proposals both pass, First receives the earlier one and Last the later one. Each answer is still a target once across the two orders. Show the two-by-two assignment diagram and the [loss contrast](paper/v2/assignments.tex). Order-only and target-only terms cancel at common weights. The interaction can change gradients. This identity gives no guarantee about the final optimizer trajectory.

In the new two-solver experiments, the [SQL](src/exp1320_e81_bird_sameslot.py) and [Python](src/exp1317_e82_lcb_upgrade.py) reports check initial adapters, ordered prompts, target multisets by question and single-winner assignments after trimming. V2 used four presentations. V3 uses two. The new **Equal** control selects one tied answer independently of order and repeats it. Reserve the strict matching claim for First versus Last.

Freeze the trained readers. Hold the other solver and every question fixed. Replace the incumbent in slot 1, then repeat in slot 2 with the other solver in slot 1. Grade the reader's final answer in all eight cells per seed. Keep separate measures for three questions.

| Question | Measure | Denominator |
|---|---|---|
| Did training change the preference? | For each fit, D is accuracy with the sole winner first minus accuracy with it last. Δ is half the First-minus-Last difference in D. | Conflicts with exactly one passing proposal |
| Where does the upgrade help? | G is new minus old system accuracy for a **fixed solver slot** and training rule. I compares gains when the slot is favored versus disfavored by training. | Every question in the evaluation bank |
| Which system should we use? | Absolute accuracy by order, two-order mean A, lower of the two aggregate accuracies F, fraction solved in both orders R, unaided accuracy and cost. | Full workload under stated policies |

Use the following as the only main results equation. Each term is a percentage-point change.

$$
I = \underbrace{(G_{\mathrm{First},1}+G_{\mathrm{Last},2})/2}_{\text{favored slot}}
  - \underbrace{(G_{\mathrm{First},2}+G_{\mathrm{Last},1})/2}_{\text{disfavored slot}}.
$$

This is half the difference between the two slot contrasts. It subtracts a common slot preference and a training effect shared across slots. **I is neither the upgrade's average benefit nor the improvement from adopting a mitigation.** A reader could have high I and poor absolute accuracy.

### Main table to build

All entries are percentage points. Compute favored and disfavored means from unrounded G values. Use the existing paired intervals for I.

| Evaluation | Reader | First G₁ / G₂ | Last G₁ / G₂ | Favored | Disfavored | I [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| [BIRD](results/oral/e81_bird_sameslot/summary_ms24.json) | OLMo 3 7B | 8.03 / 1.07 | 1.36 / 5.60 | 6.82 | 1.21 | **5.60 [2.55, 9.68]** |
| BIRD | Qwen3 8B | 8.10 / 3.68 | 2.50 / 8.35 | 8.23 | 3.09 | **5.14 [2.86, 8.19]** |
| [LiveCodeBench](results/oral/e82_lcb_upgrade/summary_in_domain_sealed_target.json) | OLMo 3 7B | 6.18 / 0.20 | 0.69 / 4.71 | 5.44 | 0.44 | **5.00 [2.23, 8.28]** |
| LiveCodeBench | Qwen3 8B | 5.59 / 0.98 | 0.88 / 5.88 | 5.74 | 0.93 | **4.80 [1.89, 7.72]** |

* **SQL discovery and replication across seeds.** Use the BIRD training-data split with 2,117 questions from 21 databases in the training pool and 934 from 10 other databases for evaluation. The matched fits retain 1,040 presentations per epoch after balancing and trimming. Fixed OLMo 3 7B, replace Qwen3 8B with Mistral Small 24B, solo 48.29% → 58.24%. This bank was reused in development. Keep the [earlier Qwen2.5 32B experiment](results/oral/e81_solver_upgrade/summary.json) separate. Its registration does not cover this substitution.
* **Python confirmation.** Use the [locked protocol](prereg/e82_lcb_upgrade_lockbox.yaml) at e22852a. Of 474 training problems, 216 supplied matched supervision, including 110 distinct ties. Select the solver trio on [221 development problems](results/oral/e82_lcb_upgrade/summary_in_domain_dev.json). Evaluate frozen fits on 340 later problems from 79 contests. Fixed Phi-4 14B, replace OLMo 3 7B with [OLMo 3.1 32B](src/cx_models.py), solo 19.12% → 27.94%. Conflicts change from 37 to 47. Using all 340 problems avoids selecting on which solver won after replacement.
* **Inference.** Use the recorded 10,000 paired cluster × seed bootstrap draws, resampling databases or contests and three training seeds together across conditions. All 12 individual seed estimates are positive. Each leave-one-cluster-out estimate stays positive. Show these checks beside the intervals, especially with only ten SQL clusters. Readers share workloads. Keep the four estimates separate.

### A new explanatory panel worth making

**The favored slot also transmits regressions.** Partition questions by whether the incoming solver newly passes, newly fails or keeps the incumbent's pass status. Compute I within each subset and multiply by its share of the workload. These signed contributions sum to I. The aggregate reports already contain the subset gains needed for the first two terms. Obtain the third by subtraction.

| Workload and reader | Newly passes | Newly fails | Same pass status | Total I |
|---|---:|---:|---:|---:|
| SQL, OLMo | +8.85 | −3.41 | +0.16 | +5.60 |
| SQL, Qwen | +6.98 | −2.19 | +0.36 | +5.14 |
| Python, OLMo | +5.39 | −0.93 | +0.54 | +5.00 |
| Python, Qwen | +6.08 | −1.18 | −0.10 | +4.80 |

These are **retrospective** contributions in full-workload points, subject to rounding. SQL has 153 new passes and 60 losses. Python has 37 and 7. The latter seven make the negative term especially uncertain. Draw opposing bars on one axis with the net marked. Explain that each subset measures a **net system change**. Pass status can stay fixed while the text changes. Avoid claims of literal copying or a causal mediation fraction.

## 3. What earns space beside the main result

### Can we anticipate the size of the effect?

Keep a short test of the [v2 prediction](paper/v2/prediction.tex). Let H be half the First-minus-Last difference in the advantage of putting the designated solver first, across **all** questions. Then I = H(new) − H(old) exactly. If the reader responds equally strongly to either solver winning and other questions contribute zero on average, H scales with the signed solver accuracy gap. Subtracting cancels the fixed solver. This motivates predicting I from the development conflict effect as a fraction times the new solo improvement. Both assumptions can fail.

| LiveCodeBench prediction for I | OLMo | Qwen | Mean absolute error, pp |
|---|---:|---:|---:|
| Observed | 5.00 | 4.80 | — |
| Locked before seeing new solver grades | 4.50 | 4.00 | 0.65 |
| Locked formula given new solver grades | 4.51 | 4.14 | ≈0.57 |
| Registered zero / full copying | 0 / 8.82 | 0 / 8.82 | 4.90 / 3.92 |
| Retrospective pooled slope | 4.33 | 4.33 | ≈0.57 |
| Retrospective carry-forward of each development I | 5.28 | 4.22 | **0.43** |

For reproducibility, the locked slopes are 0.5114 and 0.4697, the solo change is 100 × 30/340, and the pooled slope is their mean. The formula gives 0.574 pp error before rounding, approximately 0.58 in the ledger. The last two comparisons follow the [selection review](reviews/v2/SELECTION_RESEARCH_PLAN.md) and were calculated after seeing results. The prediction generalizes in magnitude on this test. A simpler baseline does better, and the two readers share a single target. Do not claim a superior predictor or universal law.

### Does the training choice arise in real data?

Use **one public example** in the main paper. In the [OpenMathReasoning GenSelect audit](results/oral/e12b_genselect_audit/summary.json), three shards yielded 8,706 distinct ties among teacher-accepted solutions. The earliest passing solution won 57.02% of the time against 38.10% under uniform choice within each set. Rank may encode quality. Show the denominator and one anonymized schematic of selection, with no private generations.

Then show the [GenSelect intervention](results/oral/e16_genselect_perm/summary.json) on 1,000 tied and 1,000 single-winner training problems. Keep the selected solution and update its index after permuting the list. On 400 disjoint single-winner problems, the advantage of the winner appearing first falls by **22.00 [14.25, 29.25]** points for OLMo and **15.25 [4.33, 31.25]** for Qwen. Winner-last accuracy rises by 6.58 and 5.58 points, while the two-order means change by −4.42 and −2.04. The Qwen mean interval crosses zero. Disclose 19–23% malformed outputs. The intervention changes single-winner displays too. Only the matched experiment isolates training ties.

Keep [H4](results/oral/e12_dataset_audit/summary.json) and [Zephyr DPO](results/oral/e15_zephyr_h4_dpo/summary.json) together in the appendix. Among 7,289 distinct equal-score preference pairs, 7,280 favor the earlier original slot. In controlled LoRA retraining from the released SFT checkpoint, reversing ties changes summed log odds by 5.35 nats on 270 actual held-out pairs. Per-token and binary outcomes are inconclusive. The [joint success criterion](prereg/e15_zephyr_h4_dpo.yaml) fails. Separate this hidden preference signal from visible list order, the 562 reconstructed probes, and observational comparisons of released checkpoints.

### Would changing the pipeline help?

Use a single table with **three different outcomes**. Define Logged as retaining collection order and Redraw as independently reordering after target selection. The operational comparison allows displays to change on single winners. Keep the two-view matched fits and one-view policies in distinct rows. Numbers below follow OLMo then Qwen unless specified.

| Workload | Result to show | What the result permits |
|---|---|---|
| [Four-solver BIRD](results/oral/e81_bird_sameslot/summary_ms24.json) | Replace Granite 3.3 8B with Mistral Small 24B. The first-versus-fourth gain gap goes from 7.89 / 6.21 to 1.89 / −1.07. On the upgraded pool, Redraw improves F by 6.32 / 3.96, A by 1.89 / 1.52 and R by 5.78 / 5.53. | A case where robustness improves. The slot sweep fixes the other proposals. A, F and R here use two fixed schedules based on mean measured latency and its reverse. No request-level arrival trace. |
| [LiveCodeBench](results/oral/e82_lcb_upgrade/summary_in_domain_sealed_target.json) | Logged gain gaps of 5.59 / 4.61 become −0.39 / 0.10. Slot 2 gains improve by 2.65 [0.62, 4.69] / 1.57 [−0.67, 3.86]. Upgraded A changes 27.06 → 27.16% / 27.84 → 27.16%. | More even gains offer little mean benefit. Put the best trained in-domain mean (28.58%), unadapted Qwen (30.15%) and public-test fallback (33.24%) on the same scale. |
| [TabMWP](results/oral/e91_tabmwp_v2/summary_v2_phi14_gr8_sealed_test.json) | On 600 questions from 314 table clusters with Phi-4 and Granite, capping and balancing single-winner training cases makes Redraw costly. Qwen D falls 54.97 → 3.32 while A falls 81.42% → 65.25%. OLMo loses 5.08 points. With the natural pool the losses are 1.11 and 0.56 respectively. | A predefined failure case for the proposed fix. Of 191 evaluation conflicts, Phi alone wins 186. Shorter drafts and source are confounded. This is a policy test without a solver replacement. |

For TabMWP, report that verification tags recover 17.36 points over capped Qwen Redraw, only 1.19 over capped Logged. Natural mixed training improves unaided accuracy 5.83 points over Logged to 78.94%, still below unadapted Qwen at 90.33%. Include the [corrected development runs](results/oral/e91_tabmwp_v2/summary_v2_phi14_gr8_dev.json) and [registered test](prereg/wave9_lockbox_predictions.yaml) in the supplement. Discard the earlier sampler pilot from headline comparisons.

**Baseline qualification matters.** The Python fallback takes a unique public-test passer, otherwise preferring the stronger solver. The implementation ranks by aggregate scores on the evaluated split. Development gives the identical priorities, Phi over the incumbent and the replacement over Phi. Document that equivalence. On four-solver SQL the execution fallback scores 61.35%, above Qwen Redraw's roughly 57.5% mean and 58.24% under the random schedule. Its ranking also uses evaluation scores. Label that reference privileged unless a ranking fixed independently reproduces it. Include the best SQL solo at 58.24%. No live cost or latency advantage has been established.

### How far does it travel?

Give the transfer comparison one paragraph in the main text. Apply frozen BIRD adapters to new tasks and solver combinations without training on the target task.

| Target | OLMo | Qwen | Interpretation |
|---|---:|---:|---|
| [LiveCodeBench](results/oral/e82_lcb_upgrade/summary_ood_bird_sealed_target.json), full-workload I | −0.15 [−1.81, 1.54] | +3.53 [0.89, 6.87] | The SQL history can affect a Python upgrade. |
| [TabMWP](results/oral/e91_tabmwp_v2/summary_ood_bird_ms24_gemma412_sealed_test.json), conflict Δ with Mistral and Gemma | +3.06 [−1.67, 8.33] | +26.53 [10.13, 45.54] | Only 49 conflicts. Qwen's full-workload H is −0.72 despite the large conditional effect. The OLMo forecast of +38 misses badly. |

The repeated pattern merits attention. It leaves the architectural explanation open. Require a direct paired test before claiming a difference between readers. In-domain and transfer analyses reuse the same target questions. Do not pool their endpoints or count them as independent replications.

**Prediction accounting.** I checked the reported point estimates against the two registered sets of ranges. Each in-domain protocol lists 12 scalar forecasts and each observation falls within its range. The TabMWP ledger counts 11. Its registration includes two conflict effects, two deployment gaps, two capped Logged effects, two capped Redraw losses, one tag recovery, two natural tag effects and one unaided change. Each transfer protocol has four ranges. The two misses are OLMo's TabMWP Δ of 3.06 against [15, 70] and Python Δ of 4.95 against [5, 55]. On Python the OLMo upgrade estimate also has the opposite sign to the forecast, though inside the broad range. Give the individual targets and uncertainty in the appendix. Range coverage is descriptive and the endpoints are correlated.

## 4. Decisions from the reviews

The [original synthesis](CHECKIN1_SYNTHESIS.md) draws on [the first review](reviews/checkin1/agent1.md), [the second review](reviews/checkin1/agent2.md) and its [companion plan](reviews/checkin1/Replay_Research_Plan.pdf). The [interim direction](CHECKIN1_DIRECTION.md) and [early results](CHECKIN1_RESULTS.md) concerned withdrawal of assistance. Here the harness stays available and **one component improves**. That change gives us a cleaner, independently replicated test of how training history matters.

| Reviewer concern | Decision for v3 |
|---|---|
| Agent 1 wanted evidence that ordinary pipelines teach reliance on the interface, plus an account of how it evolves. | Use GenSelect for external relevance. Use the [two-block study](results/oral/e1321_p4_bounds/summary.json) as a limited continual-learning result. With mixed supervision, final Qwen accuracy on unseen conflicts is 70.07% continuing First, 53.75% switching to Last and 69.67% switching to Redraw. OLMo gives 54.33%, 53.40% and 56.69%. The collection rule was deliberately switched. Claims of spontaneous amplification or general forgetting would overreach. |
| Agent 2 and the PDF asked whether apparent progress reflects access or independent ability, and whether we manufacture the shortcut we remove. | Keep both orders, unaided scores and the unadapted reader together. Show [transformed math](results/oral/e21_t2/summary_math_dev.json) at −1.09 / +1.04 points with a weak forced-premise control. An order reversal demonstrates conditional success. It cannot establish independent reasoning or general transfer beyond copying. |
| The [selection plan](reviews/v2/SELECTION_RESEARCH_PLAN.md) asks for causal isolation, honest comparators and a policy decision. | Use the matched and one-pass designs for different questions. Include the carry-forward comparison. Show why a marginal audit may miss a rule in [pure ties](results/oral/e23b_c2_pure/summary.json) and why the large interaction largely disappears with [mixed supervision](results/oral/e23_c2/summary.json). |
| [Plan C](reviews/v2/SPOTLIGHT_RESEARCH_PLAN_C.md) asks for breadth beyond position, scale and supervised learning, with stringent practical criteria. | Report counterbalanced source labels, the nine-reader scale study and DPO as extensions. The trained system fails the competence criterion against simple baselines on Python. Full-parameter scale and matched deployment costs remain unproven. Limit the recommendation to an audit. |
| The [independent critique](reviews/verified-successes/AG_INDEPENDENT_REVIEW.md) asks what a deterministic alternative buys. | Put the fallback on the main results page, alongside the cost of obtaining and testing proposals. Never let a small order gap stand in for task success. |

**Positioning for the literature review.** Contrast with inference-time position bias, training on verifier-filtered outputs, learning from tied preferences, and solver selection or ensembling. Credit existing work on ties and order sensitivity. The differentiating test holds the marginal training content fixed, changes the assignment on ties, then intervenes on a component of the frozen system. Check the closest work cited in both plans before making any priority claim.

## 5. Eight-page manuscript blueprint

| Page | Question and exhibit | Editorial instruction |
|---|---|---|
| 1 | Who benefits when the same solver improves? **Figure 1** shows the Python OLMo crossover, with a small training-tie schematic. | Replace the v2 opening. In the abstract budget space for the problem, matched intervention, four estimates as a range, and the fallback caveat. No run totals. |
| 2 | How can equally correct supervision teach opposite rules? | Adapt [v2 assignments](paper/v2/assignments.tex). Define a tie relative to the verifier. Draw the held-fixed single-winner case. Introduce the public GenSelect audit. |
| 3 | Does it change decisions where only one answer works? **Table 1** pairs the controlled SQL and math reversals with a separately labeled GenSelect panel. | Compress [v2 priority](paper/v2/priority.tex). Use the Spider and GSM8K rows with strict grades. In arithmetic the final number is identical across training policies. Keep 693/703 [perturbed SQL ties](results/program/1238/all.json) as a verifier check. |
| 4 | How much reaches the whole workload? **Table 2** gives the four paired upgrade estimates, solo gains, sample sizes and intervals. | Define G and I before the table. Distinguish the development SQL bank from the registered Python confirmation. Show Equal and base as controls. |
| 5 | Why does it vary? **Figure 2** separates new passes from regressions. | Replace most of [v2 prediction](paper/v2/prediction.tex) with the accounting, forecast comparators and transfer paragraph. Retain the seven-loss caveat on the figure. |
| 6 | Does a one-pass collection change help? **Table 3** shows Logged, Redraw, base, solo and fallback by workload. | Replace the broader methods competition with A, F, R and unaided results. Report both capped and natural TabMWP. Put slot sweeps and timing details in the appendix. |
| 7 | What else can the reader learn, and when does the effect stop? | Use the [counterbalanced source-label control](results/oral/e1321_p4_bounds/summary.json) with 73.53 / 45.39 points of displayed-label preference in the source-only arm. Include the transformed-output boundary and one sentence on the rule switch. Relate the design to prior work. Cut the switch first if space is tight. |
| 8 | What should change in evaluation? | End with the audit below and explicit limitations. Reserve room for grading and reproducibility disclosures. Keep negative evidence on pages 5–6 even under space pressure. |

**Audit to leave with the reader**

1. Log all candidates, orders, sources, grades and the rule that selected the target. Inspect selection rates conditional on which candidates passed.
2. Freeze the reader. Compare incumbent and replacement in the same slots on the same questions. Report gains and losses alongside absolute accuracy. If matched training histories are unavailable, report the slot gap for the available reader and leave its training cause open.
3. Compare the intended ordering with its reverse and a fixed random schedule. Evaluate base, solo, unaided and executable fallback options at stated costs. Adopt a collection change only after checking actual workload accuracy and regressions.

## 6. Supplement and checks before drafting

* **A–B · Design and inference.** Pin dataset revisions, solver and reader IDs, actual training counts, verifier rules, matching certificates, exclusions, seeds and cluster intervals. Separate v2's 457 BIRD conflicts, the 289-conflict scale panel and the 934-question upgrade bank. These are study-specific benchmark protocols, outside official leaderboard scoring.
* **C–D · Upgrade and prediction.** Give all old/new absolute cells, solver-only grades, oracle union, Equal, invalid rates, truncation, leave-one-out checks, all four SQL slots, random and latency schedules. Include registration timestamps and deviations. LiveCodeBench uses public tests and up to 40 eligible private tests after size filtering. Later contests do not exclude pretraining exposure. Use Stage 2 CPU grades and report 121/54,400 in-domain and 90/34,000 transfer execution discrepancies. Record the post-lock missing-arm reporting fix.
* **E–F · External validity.** Group GenSelect, H4 and released checkpoint comparisons by whether alternatives are visible. Include the [scale ladder](results/oral/e5_scale_mechanism/summary.json), [additional readers](results/program/1223/triple.json), counterbalanced label mappings, mixed-stream controls, strict grades and failed predictions. Label [tool-call transfer](paper/v2/transfer.tex) as structural grading. Keep the unrelated archive remedies and memory studies in their existing papers.

**Checks for the next draft**

- [x] Reconstruct all four I estimates from the eight absolute cells per comparison using the known question and seed counts. Check the paired gain estimates and all registered point-and-range entries against the reports.
- [ ] Build a v3 exhibit manifest from [v2's pinned sources](paper/v2/evidence.json) and the linked summaries. Verify the exploratory subset accounting against saved grade aggregates before publication. If uncertainty cannot be estimated from retained data, keep that panel descriptive.
- [ ] Check every baseline's information and compute requirements. Retain the privileged label for SQL if necessary. Record which contrasts have multiplicity adjustment. Avoid interpreting a wide interval crossing zero as equivalence.
- [ ] In the writing phase, create a separate paper/v3 directory. Preserve v2, generate exhibits from the manifest, then draft around the three contributions. No additional GPU campaign is needed for this scoped claim.

**Review boundary.** All 37 published oral summaries matched verified report digests at the snapshot, including ten new summaries covering 411 run entries. This review used reports, training metadata, protocols and implementation checks. It did not regrade private generations, reopen held-out banks or change the manuscript.
