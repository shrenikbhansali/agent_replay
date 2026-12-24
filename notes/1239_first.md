# When selection training crowds out repairs

[Analysis plan](1239_pre.md) · [SQL estimates](../results/program/1239/1219_first.json) · [Arithmetic estimates](../results/program/1239/1220_first.json) · [Recompute](../src/rescue1239.py)

Exploratory. We saw the rescue pattern on this seed before specifying the decomposition. We compare the untrained student reading both proposals to Equal, the order-balanced contrast on [SQL](1219_first.md) or [arithmetic](1220_first.md). Both students receive exactly the same proposals on each task. First and Last give the same broad SQL result and are included in the linked estimates. This is the effect of training on this history and does not isolate which aspect of the training causes the change.

## The same loss of repairs can accompany a large gain or a large drop

On BIRD neither proposed query succeeds on 816 of 1,534 questions. Averaging over the two orders, Qwen originally solves 54.5 of these cases. After Equal training it solves 0.5. The 54 lost rescues cost 3.52 points of accuracy over the whole task. On the same benchmark OLMo loses all 21 of its original rescues on average, yet makes much better use of single winners and stops spoiling double successes. Whole-set accuracy rises 8.02 points for OLMo and falls 4.95 for Qwen.

For each question write K for the number of passing proposals. Every request falls into one of three groups. Improvements on the groups K = 0, 1, 2 add to the overall difference exactly. An unparseable or missing proposal counts as incorrect, so there are **460** single wins on BIRD, including three outside the controlled set of 457 complete conflicts. The group never depends on the student's answer.

| Test | Student | Base → Equal, whole (%) | Change [95% interval] | K = 0, rescues | K = 1, single wins | K = 2, fewer spoiled |
|---|---|---:|---:|---:|---:|---:|
| Spider | OLMo | 64.41 → 72.73 | +8.32 [4.30, 11.97] | −1.31 | +6.67 | +2.95 |
| Spider | Qwen | 76.55 → 77.22 | +0.68 [−0.92, 2.23] | −1.60 | +2.13 | +0.15 |
| BIRD | OLMo | 28.94 → 36.96 | +8.02 [5.60, 10.12] | −1.37 | +8.25 | +1.14 |
| BIRD | Qwen | 46.54 → 41.59 | −4.95 [−6.90, −2.95] | −3.52 | −1.47 | +0.03 |
| GSM8K | OLMo | 91.96 → 91.43 | −0.53 [−1.40, 0.30] | −0.30 | −0.38 | +0.15 |
| GSM8K | Qwen | 92.87 → 91.85 | −1.02 [−1.93, −0.11] | −0.19 | −0.61 | −0.23 |
| SVAMP | OLMo | 94.95 → 94.55 | −0.40 [−1.25, 0.45] | −0.15 | −0.40 | +0.15 |
| SVAMP | Qwen | 95.50 → 94.75 | −0.75 [−1.60, 0.10] | −0.20 | −0.65 | +0.10 |

Each of the last three columns is a contribution to change in **whole-benchmark** percentage points. Rounding can introduce 0.01 point discrepancies. The sign of the final column is positive for fewer spoiled cases, the negative of the stored change in the failure term.

## Does this require visibly broken suggestions?

The two last columns restrict to the K = 0 cases where the reference is scorable and both proposals execute or yield numbers. Read these changes as differences in conditional success rates, in points. Intervals resample databases or questions in pairs 10,000 times, conditional on seed 119301.

| Test | Student | All K = 0 | Base → Equal correct (%) | Base → Equal exact copy (%) | Usable pair n | Change if usable [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| Spider | OLMo | 202 | 6.68 → 0 | 24.01 → 99.75 | 112 | −4.02 [−5.95, −2.21] |
| Spider | Qwen | 202 | 8.17 → 0 | 56.68 → 100 | 112 | −5.80 [−10.00, −2.40] |
| BIRD | OLMo | 816 | 2.57 → 0 | 18.38 → 91.91 | 228 | −2.41 [−4.47, −0.99] |
| BIRD | Qwen | 816 | 6.68 → 0.06 | 48.65 → 92.89 | 228 | −3.95 [−6.46, −1.90] |
| GSM8K | OLMo | 66 | 6.06 → 0 | 0 → 84.85 | 40 | −3.75 [−8.75, 0.00] |
| GSM8K | Qwen | 66 | 3.79 → 0 | 6.82 → 90.91 | 40 | −3.75 [−8.75, 0.00] |
| SVAMP | OLMo | 34 | 4.41 → 0 | 0 → 80.88 | 21 | 0.00 [0.00, 0.00] |
| SVAMP | Qwen | 34 | 5.88 → 0 | 7.35 → 85.29 | 21 | 0.00 [0.00, 0.00] |

All four restricted SQL estimates are negative with intervals excluding zero. Arithmetic remains inconclusive. Neither baseline learner solves a case in the restricted SVAMP group, leaving no opportunity to measure a decline. On the 34 cases without that restriction, First with OLMo and Last with Qwen still recover some answers. Avoid claiming that all trained students universally lose this ability.

## Two different explanations

The fitted reader could have become a worse independent solver or could have learned to let proposals displace its own answer. These traces cannot decide between them. [Study 1240](1240_pre.md) withdraws suggestions. [Study 1241](1241_pre.md) asks whether the same successful solutions can teach different rates of repair by allowing a third correct target in training. The original solvers also supplied the starting students, so their unaided accuracy on the K = 0 subset is zero by construction. Unassisted comparisons must include the complete population.

Jobs 7950005 and 7950033 verified the per-question identity, including cases where bad proposals are incomplete. No additional generation or data selection was used for this analysis.
