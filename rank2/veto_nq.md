# Closed NQ, one verdict before disclosure

This is **exploratory development on previously studied questions**. Existing NQ results motivated the design. The outcome is HELM closed-generator quasi-exact match with the original history, assessment and question-component weights. A history-only fit cannot restore prospective status.

## Replay

Use the CPU HELM environment, the original manifests and private archives. Run from the checkout inside the usual Slurm job with a fresh private job directory. The code checks the authenticated primary assessment, repeats the HELM locks, checks order and baseline decisions, checks the protected-shuffle replay and counts token references from authenticated encodings. It loads stored verdicts and runs no inference.

~~~sh
export PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest rank2.test_veto_nq
python3 -B -m rank2.veto_nq
~~~

The aggregate file is `$RANK_PRIVATE/veto_nq.json`. Default replay requires the promoted protected-shuffle assessment. If that archive is unavailable, `--no-shuffle` runs Q and E and records the omission.

## Fixed policies

* Sort all 31 generators by historical equal-component EM, resolving exact ties by original index. A is the first of the top four with a nonempty normalized match in the passage, defaulting to the historical leader. Matching and class equivalence use the same NFKC, lowercase, punctuation, article and whitespace rules as `helm_controls`. These classes need not imply equal archived grades.
* Fit a pooled ridge-logistic answer selector on historical slots with equal total weight per question within each component. Features include historical reliability and rank, agreement by count, share, top-four support and reliability, lexical length, digits, token overlap, contiguous passage occurrence, position and predefined interactions. B maximizes this inexpensive score across the full field among nonempty classes different from A. This can select another incumbent. Ties favor historical order. B defaults to A if unavailable. The unrestricted inexpensive selector `learned` maximizes the same model on *all* classes.
* For `veto/cheap` fit the probability that A is right, using the same features restricted to the four incumbents. For `veto/e` add only A's evidence-conditioned yes/no logit margin with fixed transformations (clipped margin, tanh, sign and interaction with passage support). `veto/q` uses the question and answer in that judge prompt. All cheap features use the true passage throughout. E−Q measures a change in the verdict source given identical cheap evidence access. No challenger, entrant agreement, availability indicator or other answer scores enter this decision. Estimate the veto *before* any nomination at deployment, even on questions lacking a distinct B.
* `pair/cheap` learns to choose B on historical A/B grade disagreements using cheap A, B and menu features. `pair/endorse/e` adds B's verdict only, `pair/incumbent/e` A's only, and `pair/both/e` both plus a score difference. These gates see both alternatives at decision time. The incumbent variant tests whether knowing the alternatives in addition to the same A verdict matters. Each also runs under Q. These are separate pointwise calls. No direct comparison prompt was run.
* `max/e` is the raw judge maximum. `full/e` calibrates all slots with inexpensive features, individual verdicts, within-row win shares, maximum flags and gaps. `cheap` is the historical best of leader, A, full containment, plurality, supported plurality, learned selector, B, inexpensive A veto and inexpensive pair gate. `portfolio/e` is the historical best under a full-menu allowance among `cheap`, the E veto, incumbent, endorsement, both-verdict gates, `full/e` and `max/e`. A portfolio can pick a cheaper action. Show the calibrated full selector separately.
* Lowercase `b` denotes a protected word shuffle in the judge prompt only. Its creation used answers from the entire menu. This is a diagnostic and cannot serve as an undisclosed-entrant veto. Its training never affects Q, E or cheap decisions.

## Fitting and uncertainty

Use the original five salted historical component folds. For each fold recompute historical reliability and the entire nomination, fitting and prediction pipeline without the fold. Refits use the training side's own nominees and priorities, so in-sample nomination optimism remains possible. All logistic fits use fixed weighted standardization (scale floor 0.1, features clipped at five), ridge 4, intercept penalty 0.2 and history mass one per question on average. Pair classifiers retain only discordant rows at their original weights. With no such rows they return 0.5.

Fit each gate's threshold by realized out-of-fold gain on the full field. Override for strict exceedance by predicted A error or predicted B win, on the grid 1.0 to 0.0 by 0.1. Prefer the largest threshold within 1e−12 of best. Choose portfolios by the same historical out-of-fold payoffs in the order given above. Historical threshold and portfolio utilities are tuning diagnostics. Refit every model on all history once. Use that fit and those thresholds unchanged throughout assessment.

Reuse exactly the same A decisions on three smaller menus, the core alone, historical top ten, and core plus the bottom six. Recompute B with the same full-fit nominator using the new menu's local agreement. History contains all identities and full-menu threshold tuning uses historical B outcomes. This retrospective test withholds assessment alternatives at decision time. It does not test unseen generators or real-time model execution.

Aggregate the three direct judges by **equal mean of realized payoffs**, representing three separate one-judge policies. The linked 16,384 exponential component draws use `helm_assess`. Intervals are paired, pointwise and conditional on fitted history, without multiplicity or model-selection adjustment. Support subsets retain distinct nominees only, reweighting represented components equally and their retained questions equally. Counts in these subsets are unweighted. Small or homogeneous strata may be uninformative.

## Reading the aggregate

* Start with `contrasts`, especially `pair_oracle-cheap` and `veto/e-veto/cheap`. Initial development hurdles are three points of oracle headroom and about one point of realized evidence increment. Compare `veto/e-cheap` against a two-point aspiration, `veto/e-portfolio/e` and `veto/e-full/e` against a one-point tolerance, and inspect the challenger, pair, Q and shuffle contrasts. Also check `judge_contrasts`. These are feasibility criteria only.
* `means` gives percentages and absolute percentage-point effects. `trigger` is raw V and `switch` requires a different nominee. `false_veto` is P(V, A correct), a common upper bound on potential damage for every replacement. Veto gain equals `repaired` minus `damage`. Menu oracle regret equals `nomination_failure` plus `missed` plus `damage`. These identities are asserted per question. `novel_B` requires a normalized answer absent from the entire core. `novel_veto_gain` and `familiar_veto_gain` are unconditional contributions to E gain. `reuse` reports smaller-menu minus full effects.
* `support` checks whether E changes outcomes when literal occurrence cannot distinguish the pair. `disagreement_auc` uses 0–1 units, half credit for ties and only the opposing beneficial/harmful substitution types. It is undefined without both. `component_percent` has individual model rates.
* `score_costs` reports deployment-time requests and non-padding input tokens per arm and judge. A is always charged once per question. Gates that see B first can skip calls when B defaults to A. AB and full verification deduplicate within each question by the actual post-truncation rendered token IDs. `nominal` is the slot count before deduplication. Reusing a veto across menus requires no further verdicts. These costs omit historical fitting, generation, passage acquisition, CPU processing, batching and cross-question caches. No compute-speed claim follows.
