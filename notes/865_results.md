# Recovering the display history of a frozen agent

21 December, 03:58 UTC · [Plan](863_pre.md) · [Evidence checks and repair](863_checks.md) · [Scorer](../src/testing865.py) · [Literature](869_literature.md) · [Attribution check](873_pre.md)

**An agent's weights preserve part of the link between a tool and the way that tool was displayed in replay.** Three content-free requests recover the assigned order for 65.43% [58.80, 72.69] of 36 paired tools at 7B OLMo. Two archive requests for each API give a stronger readout of 85.80% [80.56, 91.05]. The first is the primary historical prediction. The second, a prespecified alternative, supports a better practical policy. Neither uses logs of the assigned displays or incoming deployment questions. The estimated preference is specific to these controlled histories.

## How to estimate the bit

For each frozen model, compute the probability of each API name and an object boundary under each order of the same list. Normalize over allowed names and take the log. For each tool average the difference between positive and negative order over the three placeholders. Subtract the median difference for all 50 tools. Threshold at zero. The archive alternative instead takes the mean for that tool on its own two saved requests. The [shared-prefix probability tree](730_checks.md) verifies name boundaries, probability mass and a sample of conditional predictions on independent paths. We score the history only on tools with an actual assignment, using the same pairs resampled within cohorts across all fits.

At 7B, the placeholder AUROC is 67.44% [60.37, 74.95] and the archive AUROC is 94.65% [90.88, 97.82]. For tools in the first, second and third releases we get placeholder accuracies of 74.07%, 63.43% and 58.80%. The archive readout gets 92.13%, 85.65% and 79.63%. Exposure count is confounded with the identities of the tools. Using a balanced model to predict unused assignment bits is exactly 50% by complementarity, an implementation check. A different model trained on the reversed assignments is unavailable in practice.

## Recovery and service

The first two columns below are **bit accuracy** on the 36 assigned tools. All other columns are **whole-call accuracy** on a separate set of 1,169 requests across 50 tools, in percent. For each request, E5 chooses one past request, and the harness reads the estimated bit of its API. The generation prompt still has no worked examples. The archive adds a setup phase of 200 forwards with a scoring tree per model in this implementation. E5 still has to encode the deployment request. The primary baseline is the better fixed display per fit, chosen in hindsight and reselected within each of 10,000 paired bootstrap draws. Log uses the actual historical assignment with a positive fallback. Both is trained with both displays and chooses one at random.

| Order experiment | Blank bit | Archive bit | Blank | Best fixed | Log | Archive | Both | Archive minus fixed (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [7B](../results/program/865/olmo7/effects.csv) | 65.43 | 85.80 | 54.32 | 52.77 | 55.79 | 56.43 | 55.85 | 3.66 [0.87, 5.23] |
| [1B](../results/program/865/olmo1/effects.csv) | 65.28 | 88.89 | 47.04 | 45.72 | 50.13 | 50.58 | 49.35 | 4.86 [1.49, 6.97] |
| [13B](../results/program/865/olmo13/effects.csv) | 60.65 | 84.26 | 55.64 | 54.39 | 57.17 | 57.22 | 57.64 | 2.83 [0.40, 4.07] |
| [Zephyr 7B](../results/program/865/zd/effects.csv) | 63.43 | 81.94 | 58.14 | 57.10 | 59.43 | 59.32 | 59.18 | 2.22 [−0.32, 3.43] |

| Show or hide list | Blank bit | Archive bit | Blank | Best fixed | Log | Archive | Both | Archive minus fixed (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B | 72.38 | 87.04 | 53.33 | 50.80 | 55.83 | 56.48 | 56.76 | 5.68 [2.52, 8.20] |
| 1B | 78.70 | 91.67 | 47.80 | 44.88 | 50.74 | 50.18 | 50.14 | 5.30 [1.87, 8.22] |
| 13B | 72.22 | 89.81 | 53.68 | 50.57 | 55.81 | 55.37 | 55.72 | 4.81 [2.29, 7.08] |
| Zephyr 7B | 63.43 | 86.57 | 57.14 | 56.79 | 60.14 | 59.96 | 59.35 | 3.17 [0.78, 4.96] |

At 7B the **primary placeholder policy** has an unresolved advantage over Best fixed of 1.56 points [−1.26, 3.19] for order and 2.53 [−0.38, 4.82] for list access. Archive improves on Best fixed by 4.84 [0.98, 7.02] over 833 order requests and 3.00 [0.30, 4.94] over 176 unseen nonempty ones. Against Both on all 1,169, it gives +0.58 [−0.70, 1.82]. This neither establishes equivalence nor justifies prescribing specialized rehearsal with repair instead of balanced training. The [current-request entropy comparison](870_pre.md) matters because log probabilities on the incoming request might already provide enough information.

## Why did estimation sometimes beat the actual log?

In the [retrospective decomposition](../src/dissect873.py), the 7B archive rule beats the actual log by 0.63 points [0.16, 1.20] on the order intervention. Recovering an order **only when a log is missing** gives 0.27 [−0.03, 0.73]. Replacing a logged order and keeping the old default on missing orders gives 0.36 [0.06, 0.72]. Switching disjoint subsets makes these effects sum exactly per fit and draw. The small difference does not generalize consistently to the other backbones.

| Was there a log? | Right tool retrieved? | Requests | Weighted share (%) | Switch share of all (%) | Gained (pp) | Lost (pp) |
|---|---|---:|---:|---:|---:|---:|
| Yes | Yes | 741 | 63.17 | 9.08 | 0.380 | 0.032 |
| Yes | No | 117 | 10.92 | 1.17 | 0.097 | 0.083 |
| No | Yes | 268 | 22.33 | 7.74 | 0.347 | 0.093 |
| No | No | 43 | 3.58 | 1.03 | 0.042 | 0.023 |

Among paired tools, readout agreements contribute 16.40 points and disagreements contribute **−1.32 points [−3.00, −0.18]** of the 15.08 point practiced-order advantage. Thus the subset where the readout preferred the other order sometimes did better with that other order. This analysis selects the subset using archive data and looks up the actual tool in the evaluation. It is a diagnostic of alignment, and does not give the harness this lookup. The corresponding contributions on disagreements are −0.66, −0.06 and +0.27 at 1B, 13B and Zephyr. A policy given the correct tool and using the estimated order would reach 58.54% at OLMo 7B on all 50 tools. It cannot be implemented without predicting that tool.

[Decomposition](../results/program/873/olmo7/terms.csv) · [Policy differences](../results/program/873/olmo7/changes.csv) · [Historical alignment](../results/program/873/olmo7/tool.csv) · [Audit job](../logs/ed-terms873-7859693.log)

These are paired estimates on familiar development requests, with one initialization per model family except OLMo 7B, which uses three. The two studies reconstruct counterfactual choices from already generated calls. The same fits are used in [the prior log experiment](862_results.md). The order, access and subgroup analyses are related, and are not independent replications.
