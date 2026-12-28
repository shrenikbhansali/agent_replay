# Scope and transfer of a rule based on a single score column

**28 December 2026, 14:54 UTC.** The [single-coin study](v4_single_switch.md) has results. At $p=2/3$, the runner-up becomes a majority winner using its own column alone in four of ten tests. The tests are the original 13 and six joint panels across five tasks. We also know the [sharp pair bounds](v4_uniform_winner.md), earlier GPQA numerical and instruction repeats, transfer results for majority files built by optimization, and earlier fixed-file controls. No test here is a blind model holdout. Keep this a robustness check.

## All models

On each of the ten panels, designate each model in turn, including the observed leader. Use the same two-thirds coin everywhere. The upper fraction of each row is determined by that model's **own** credit only. Do not use other columns to construct the policy. Only for evaluation, compute the chance of beating all others with margins of 1 comparison unit and at least 1 and 2 percentage points, keeping the rounding rule. Use conditional pairwise lower and upper bounds for every case. Record unresolved results explicitly. Compare the prevalence of a majority to unrestricted dependence on the same panels. Reproduce the previously evaluated runner-up results exactly.

Apply the following offline sufficient test. Multiply the high-branch probability by one minus the sum of upper bounds on high-branch failure against each rival. For any strictly positive conditional mean advantage, use the one-sided variance bound $v/(v+m^2)$ on failure with conditional mean advantage $m$ and conditional variance $v$. Otherwise use one. Compute this diagnostic against all rivals and for every designated target. It is not a necessary condition. Also report the change in standard deviation of the lead over the released leader, or over the released runner-up if the target is the leader. This tests whether rerandomization could flag such a design. Do not call the results invisible to a variance audit.

## Frozen application

For each of the six GPQA judges, keep its original per-row groups and coin distribution fixed. Score the resulting draws on both existing alternate sets of grades, the numerical repeat and the changed instruction. Report the same statistics without updating weights, even when the released order changes. Contrast persistence with the majority witnesses, which were specially constructed to ensure a strict lead on files carrying just over half the probability. These two constructions have different initial margins and probabilities. They do not form a matched trial of strategies.

On both original GPQA panels, try the same rule for the released runner-up, ranking options by one proxy judge at a time instead of the target. Include all **other** judges on the same panel, including the released leader. Here the proxy's high-score fraction always constitutes the high branch. Never use the target labels in the proxy rule. This explicitly tests whether one can transfer a scoring preference to another judge when even the target's own column is absent.

## Score information

On these same two GPQA panels, for each runner-up, replace its row ranking with a binary ranking. The primary statistic is above versus at or below that row's own mean score. It requires one bit per alternative once the mean is known. A stronger economy check uses only credit for the first comparison position and the remaining four positions each in turn. Report all five individual results. Use no other information in the assignment. The legal alternatives and a means of computing scores are substantive inputs in every case. These are deliberate constructions with shared randomness.
