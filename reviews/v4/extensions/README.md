# Blind first reads of the expanded papers

**29 December 2026, ICE local time · [Manuscript commit ba4d7bd6](https://github.com/shrenikbhansali/agent_replay/tree/ba4d7bd6/paper/extensions) · [Review protocol](PROTOCOL.md) · [Earlier scores](../VERSIONS.md)**

Both manuscripts received **4 from Codex and 3.5 from Claude**. Both match their original overall scores. Neither meets the goal of 4 or better from both readers on the first blind read. We ran four independent simulated reviews with no replies or rescores. Each row links to the actual manuscript and the review. Soundness, excitement and overall compare the original with the expanded manuscript on a five-point scale.

| Paper | Reviewer | Soundness | Excitement | Overall | Confidence | Reproducibility | Oral potential |
|---|---|---:|---:|---:|---:|---:|---|
| [Training](training/anonymous.pdf) | [Codex](training/codex-initial.md) | 4.5 → 4 | 4.5 → 4.5 | 4 → 4 | 4 | 3 | High |
| [Training](training/anonymous.pdf) | [Opus 5.5 High](training/claude-initial.md) | 4 → 4 | 3 → 3 | 3.5 → 3.5 | 4 | 3 | Modest |
| [Ranking](ranking/anonymous.pdf) | [Codex](ranking/codex-initial.md) | 4 → 4 | 4.5 → 4.5 | 4 → 4 | 4 | 3 | High |
| [Ranking](ranking/anonymous.pdf) | [Opus 5.5 High](ranking/claude-initial.md) | 4 → 4 | 3.5 → 3 | 3.5 → 3.5 | 4 | 3 | Moderate |

Codex lowered training soundness by half a point. Claude lowered ranking excitement and reproducibility by half a point and one point respectively. One read per model cannot tell us which changes in the manuscripts caused those differences. The shorter distillation paper and the alternative ranking papers received 4 and 3. Those are separate submissions. Both expanded manuscripts used the same paper-only protocol as their originals. Neither reviewer received executable artifacts.

## What the reviews change

**Training has a strong causal result and a concrete test of generality left.** Both readers could reconstruct the factorial comparison from the reported program accuracies. Codex found the new proposer study and the equal-credit counterexample persuasive. Claude's main alternative explanation is that after the first choice, the prefix makes the rest of a copied answer easy. The arithmetic experiments require actual computation, but choosing a position and then executing its expression can still explain them. The second student learns from the placement of entire checked replies. Only its teacher received the one-token intervention.

The decisive experiment is a competent model repairing an answer or composing complementary information, with neither proposal sufficient and more than one genuinely uncertain decision. Measure accuracy on complete workloads, track errors on edited examples, and compare the change in training signal at the first decision with difficult later decisions. A practical test should use a separate, naturally collected dataset, with the decision rule fixed before measuring outcomes. The reported gains under reversed GenSelect training are secondary. The primary test across both families failed.

**Ranking has the clearest positive assessment of award potential from one reader.** Codex said the paper could approach borderline award consideration if the exact witnesses are independently verifiable and the downstream selection effect is better characterized. That is a conditional judgment. Claude found the universal ordering result mathematically persuasive but questioned its importance relative to other evaluation choices. Both want to see what happens when the candidate field, near ties or judge setup change. The headline construction uses access to scores. It does not prove that such access is necessary.

The next test is whether a practitioner can predict when a choice of opponents will matter. Compare close and separated races, include the three additional classifiers, and repeat on an independent archive. Supply the compact [verification materials](../../../demo/matching/README.md) alongside any eventual submission. The two strongest results for a talk remain the 13! construction and the rarity of random reversals on the same full GPQA panel.

## Checks run after receiving the relevant reviews

These checks were unavailable to the reviewers. The reviewed PDFs and recommendations remain frozen.

### Training

* **Tables 40 and 44 reconcile.** Codex identified an ambiguity in the order of averaging. Table 40 takes the absolute value of the shared contrast within each fit before averaging. Table 44 gives a signed mean. On APPS with Qwen, the shared contrasts are +5.99, +11.98 and −2.34 points. Their absolute values average 6.77, while the signed mean is 5.21. Subtracting 6.77 from 76.56 gives 69.79 points of attenuation. I verified the attenuation and majority calculations in all six panels against the [saved records](../../../results/v4/single_pass/) and [implementation](../../../src/v4/single_stats.py). The caption should specify the order.
* **One-label effects are imprecise.** The [OLMo](../../../results/v4/wild/o37_all_3s.json) estimate is +0.52 points with adjusted interval [−4.53, +5.47]. The [Qwen](../../../results/v4/wild/qwen3_all_3s.json) estimate is +0.57 [−6.04, +6.20]. On 753 ties, the redrawn choice actually changes the supervised token on 364, 364 and 367 lists across the three fits. See the [intervention description](../../../paper/calculation/public.tex). These estimates are consistent with effects in either direction.
* The [update-size comparison](../../../paper/calculation/auditnotes.tex) and [student error measurements](../../../paper/calculation/cross.tex) merit explicit reporting. The available evidence establishes that a single decision can suffice at the original training strength. It leaves efficacy per unit of update unresolved.

### Ranking

Claude suggested comparing the pairing intervention with resampling the prompts used for selection. I ran that comparison on all five tasks. For each of the original 20 five-fold partitions, I held the test prompts fixed and bootstrapped the selection prompts 1,024 times with replacement. Every sampled prompt retained its generator rows and released comparison pairs. All 13 models faced identical resamples within each draw. The paper's [cross-fitting code](../../../paper/extensions/crossfit.py) evaluates a pair of distinct draws using the same tie rule and test rows. The grade columns show the fraction of **all** test rows on which one selected response passes and the other fails.

| Task | Change opponents, winner | Resample prompts, winner | Change opponents, grade | Resample prompts, grade |
|---|---:|---:|---:|---:|
| GPQA | 2.81% | 50.99% | 0.95% | 16.27% |
| IFEval | 25.59% | 61.78% | 6.91% | 16.91% |
| MATH | 0% | 0.002% | 0% | 0.00046% |
| MBPP+ | 0% | 0.063% | 0% | 0.019% |
| MMLU-Pro | 0% | 0% | 0% | 0% |

[Diagnostic code](prompt_control.py) · [Results](prompt-control.json). The reported zeros mean no switches observed. The folds share data. These are retrospective sensitivity comparisons on different perturbations, with no additive variance interpretation or claim of comparable edit budgets. Resampling prompts generated considerably more disagreement on GPQA and IFEval. Holding prompts fixed still isolates a contribution from pairing. The 6.91% disagreement on IFEval is two-sided and cannot be called an accuracy loss.

One qualification matters for the near-tie explanation. The 0.0013-point IFEval gap cited in Claude's review is for the full within-row AUC target. The two leaders are 1.03 points apart under the full-panel average over legal pairings. Fold-specific margins and the set of competing models still need to be examined.

## Decision

Retain the two original discoveries as the starting points. Training offers the largest conceptual extension if the effect controls multiple decisions in a useful learner. Ranking offers a sharp result whose practical relevance now has a stronger comparison. Use the next research cycle to discriminate between explanations. Additional blind reads of unchanged drafts would give little evidence about either scientific question.
