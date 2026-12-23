# 937 · Field hints do not isolate the gain. Version changes can reverse it.

22 December 2026. **Exploratory, on previously used 921 development examples and fits.** [Protocol](937_pre.md) · [worker](../src/schema937.py) · [analysis](../src/report937.py) · [results including all per-fit panels](../results/program/937/report.json).

We asked whether giving agents the names of the argument fields would erase the extra unaided success of uniform replay. **The primary contrast is inconclusive.** There is a stronger clue from deliberately changing field names, with substantial variation across training histories.

## Test and estimand

Use OLMo 2 7B seeds 92101–92103 after two waves. T trains on verified successes in their original views. U spreads the credit for each accepted record evenly over all four views. The second wave follows each policy’s own model, so later records can differ. Each number averages over fits of the same requests. The focal set contains 162 nonempty calls from 31 tools whose complete targets never occur in teaching or either practice wave. Intervals resample tools 10,000 times retaining all fits and paired conditions. These intervals describe tool sampling at those fitted weights. They omit training-seed uncertainty and do not adjust for exploratory comparisons.

**Supplying fields.** Fix the correct tool by imposing its name as the generation prefix. Under a list of names alone, U − T is +3.09 pp. Adding the field names changes this to +2.88 pp. The difference in differences is −0.21 pp [−2.99, +2.44], with fit values 0.00, −7.41 and +6.79. On the 74 novel calls with multiple arguments it is −0.45 [−4.50, +3.20]. Listing only the tool names hurts all three models relative to giving no list. The extra context is itself an intervention. Adding types to the fields changes the U − T contrast by another −1.03 pp [−2.12, −0.20].

| Condition with correct tool fixed | Parent | T | U | U − T in pp, paired 95% interval |
|---|---:|---:|---:|---:|
| D, no list | 77.8 | 83.1 | 87.9 | +4.73 [0.79, 9.92] |
| N, tool names | 68.1 | 77.2 | 80.2 | +3.09 [−1.11, 8.02] |
| K, add fields | 82.3 | 84.4 | 87.2 | +2.88 [0.40, 6.06] |
| F, add types | 86.2 | 88.7 | 90.5 | +1.85 [−0.19, 4.82] |
| W, F plus instruction to use current keys | 86.8 | 88.9 | 90.1 | +1.23 [−0.43, 3.77] |
| V, W plus a v2_ prefix on every field | 31.7 | 49.2 | 38.9 | −10.29 [−16.67, −4.73] |
| P, fields assigned to other tools | 21.0 | 13.8 | 15.2 | +1.44 [−3.68, 8.33] |
| A, only required target keys for the correct tool | 82.7 | 85.0 | 87.7 | +2.67 [0.19, 5.91] |

Under D the gain in getting the key set right is +5.76 pp [1.20, 11.64]. Exact calls as a share of calls with correct keys are 91.2% for T and 90.7% for U. The denominators differ. The V results point in the other direction. Outputs with at least one old key increase by +10.08 pp [4.36, 16.56]. Removing the version prefix where present brings the U − T comparison to −0.62 pp [−1.80, 0.37]. This is consistent with copying legacy keys. It does not establish a change in semantic understanding.

## Version change and sensitivity

| 921 seed | T on V with tool fixed | U on V with tool fixed | U − T on V | Change in U − T from W to V | U − T on D with free decoding |
|---|---:|---:|---:|---:|---:|
| 01 | 45.68 | 38.89 | −6.79 | −6.79 | +7.41 |
| 02 | 35.80 | 35.80 | 0.00 | −0.62 | +6.79 |
| 03 | 66.05 | 41.98 | −24.07 | −27.16 | +0.62 |

**The largest version cost occurs in the fit with the smallest unaided gain.** This cannot establish a universal trade-off within a fit. Both replay policies improve the mean over the frozen parent on V. A single prefix changes length, syntax and tokenization. Follow up with multiple models, renaming a minority of fields, semantic and randomized aliases, training controls, and independently executed tasks. Test a method that learns both recall and responsiveness to updates. Include simple prompt and mechanical translation baselines where a mapping is available.

| Free decoding, novel calls | Parent | T | U | U − T in pp |
|---|---:|---:|---:|---:|
| D | 71.0 | 78.2 | 83.1 | +4.94 [1.05, 9.62] |
| N | 60.1 | 69.8 | 73.0 | +3.29 [−2.41, 9.64] |
| K | 75.3 | 77.8 | 80.7 | +2.88 [−2.90, 9.33] |
| F | 79.0 | 81.9 | 84.6 | +2.67 [−3.48, 9.80] |
| W | 79.2 | 82.1 | 84.4 | +2.26 [−2.86, 8.43] |
| V | 29.6 | 43.4 | 36.0 | −7.41 [−15.46, 1.11] |

The free change in U − T from W to V is −9.67 pp [−16.26, −3.79]. On all 256 calls U − T is +4.82 pp on D and −8.59 pp on V. These scores use benchmark JSON equivalence. No live tool was run here.

## Verification

Batches cx001/002, GPU 7878046/54/56, CPU 7878047/55/57. All 32,256 generations verified against token IDs and prompt/weight pins. The permissive and strict exact-call indicators agree on all generations. Of the 4,608 D and F re-decodes matched to prior free generations, 10 texts changed and three changed exact grade. CPU job 7878312 ran `python3 src/report937.py results/program/937/report.json`. Use a fresh destination for replication. SHA-256 `5cdfdd93825dd998bddac9b005931d4cdbfffc10c704da8ec3762aad4b1e2c8e`.

