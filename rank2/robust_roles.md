# Sensitivity to selection and deployment composition

[The script](robust_roles.py) replays `halveearly − halvepair` and `direct − pair` at B=192 using the [registered policies](../prereg/rank2_decision_v1.md), cached scores and exact K-subset utility. It first verifies both panel fingerprints and reproduces all four full-roster selection distributions and deployment means against the main reports. No new scoring occurs.

```sh
PYTHONPATH="$PWD:$PWD/../research/.parquet" OPENBLAS_NUM_THREADS=1 \
  python3 -B -m unittest rank2.test_robust_roles

bash rank2/submit.sh robust-roles 1 20 6G bash rank2/cpu.sh \
  python3 -m rank2.robust_roles rb college_math
```

The two `<task>_robust_roles.json` reports appear in `.bench/rank2/$SLURM_JOB_ID/`. Values are probabilities or probability differences. Multiply gains by 100 for percentage points.

## Reading the reports

Each `groups` entry deletes the specified prompts from selection alone, deployment alone and both roles. The remaining questions keep equal weight. Selection deletions rerun all four policies on the reduced roster at the original budget. Deployment deletions reuse selection probabilities. Each shift subtracts the full-roster gain. The interaction equals the joint shift less the two individual shifts. `excluded_fixed_selection` reports the held-aside prompts under the original selector. `excluded_reselected` evaluates the same prompts after excluding their counterparts from selection. `contribution` includes their original population weight.

Follow `selection_key` into `selection` for per-judge choice frequencies, simulation errors, switch probability, total variation from the full roster and achieved costs. An unchanged selection roster reuses `all` exactly. The point replay uses the main banks and seeds spaced by 10, with the following seed for lab draws. Reduced rosters share bank entries. Independent-bank repetitions increase in blocks of eight up to 32 if needed to target primary MCSE of 0.05 percentage points. Check `mcse_target_met`. The original point estimate stays fixed.

## RB2

`id_changed` takes the union of all discrepancies between source and archived IDs at the original positions, cross-checked against [the enrollment audit](evidence/cohort.json). A disagreement in any judge file excludes the whole prompt in that sensitivity. Each of the five domain deletions runs separately on the original panels.

Use `diagnostics.influence.ranges` to assess direction and magnitude under each single-domain deletion. Compare `share_over_weight` to one to find domains contributing more absolute fixed-selector contrast than their size suggests. The denominator is the sum of absolute domain contributions, avoiding cancellation. Compare the equal-domain gain to the original prompt-weighted gain. Inspect choice-probability changes separately.

For a deployment domain of size \(m\) among \(N\) prompts, the reference SD under a uniformly random deletion of that size is \(s\sqrt{m/[N(N-m)]}\), where \(s\) is the sample SD of prompt-level gains. `max_tail` compares each absolute standardized shift to the maximum across both contrasts and all five groups in each of 16,384 shuffled partitions preserving domain sizes. This descriptive reference holds the selector fixed. Real domains need not be exchangeable.

## College Math

The [measurement plan](../prereg/rank2_scoring.md) flags an entire prompt if any slot exceeds 4,096 tokens in either new tokenizer. The code independently checks the token reference and offset arrays against locked hashes. The [selection](evidence/measurement/college_math_selection.json) and [deployment](evidence/measurement/college_math_deployment.json) metadata flag zero and one prompt respectively. The excluded subset is therefore a single-case diagnostic. Historical token lengths remain unknown.

`diagnostics.slate_exposure` also splits the original deployment experiment by whether the sampled K=8 slate actually contains any flagged slot. It integrates the unexposed mass by counting all-short subsets and obtains the exposed contribution by subtraction. For fixed policy choice vectors \(p,q\), the maximum change if only the two historical judges could change on exposed slates is bounded by exposure probability times \(\sum_{j\in\mathrm{historical}}|p_j-q_j|\). This bound is conditional on that proxy assumption.

## Uncertainty

The paired bootstrap resamples prompts independently in each role, preserving source and exclusion counts. All deletions use the same underlying resample. Each of eight banks uses 128 outer draws with 512 inner labs. `gains95` and `freq95` are descriptive marginal percentile intervals conditioning on those strata. `conditional` fields hold the original selector fixed. `half_inner` repeats selected calculations with 256 labs to check simulator noise. A singleton receives no separate subgroup interval. The main tournament remains the source of confirmatory inference.
