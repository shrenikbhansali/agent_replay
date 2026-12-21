# Does the change in rendering survive another replay schedule?

20 December 2026 · [Plan](689_pre.md) · [Five-order result](693_results.md) · [7B estimates](../results/program/693/7/12345/main_double/effects.csv) · [1B estimates](../results/program/693/1/12345/main_double/effects.csv)

Use the same eight-service projection and 256 dialogue assessment clusters. Fit each condition separately for each of the five service orders with the same training seed. Within a schedule only the catalogue in past teaching examples changes, while the optimizer batches and targets stay fixed. Both arms use the current catalogue at inference.

| Model | Schedule | Arrival, original | Arrival, current | End, original | End, current | End difference and 95% interval |
|---|---|---:|---:|---:|---:|---|
| 7B | Equal, two passes | 63.29 | 63.31 | 49.26 | 60.49 | +11.23 [9.19, 13.27] |
| 7B | Up to twice as many earlier, one pass | 51.69 | 50.77 | 47.51 | 58.29 | +10.78 [8.87, 12.77] |
| 1B | Equal, two passes | 47.92 | 47.66 | 26.74 | 42.12 | +15.37 [13.40, 17.38] |
| 1B | Up to twice as many earlier, one pass | 35.29 | 34.32 | 24.49 | 42.02 | +17.54 [15.43, 19.63] |

End differences are paired and computed before rounding. Units are exact complete calls in percent and differences in percentage points. The within-service dialogue bootstrap shares draws across order and arm. It characterizes assessment variation conditional on our fits. These two schedules share evaluation cases and the underlying teaching data.

The [BFCL practice study](https://arxiv.org/pdf/2612.28037) motivates the second schedule. The sampling unit is one call. In this adaptation a maximum of two earlier pairs per new pair are drawn from the full earlier history without replacement per update. For one order on average that is 637.8 past presentations and 400 new, with 131.8 steps. Under the equal schedule there are 700.4 past presentations (350.2 times two passes) and 800 new, with 195.2 steps. The latter retains only 96 pairs. The alternative schedule thus increases access to the history and reduces the actual count of gradient presentations of past data.

With current rendering the alternative schedule is 12.53 points lower on newly arriving services at 7B and 13.34 lower at 1B. Final differences shrink to −2.20 and −0.09. This does not isolate a replay ratio. The different number of passes, sample coverage, buffer size, and number of optimizer steps all matter. The finding that travels is the advantage of updating the old catalogue within each schedule.

## Are extra optimizer steps enough?

[7B](../results/program/693/7/12345/main_double_base/effects.csv) · [1B](../results/program/693/1/12345/main_double_base/effects.csv)

Under the equal schedule M and P take the same 195.2 steps and 1,500.4 training presentations per order on average. P fills the replay positions using incoming material only and also sees the current catalogue. The average padded training counts are 779,385 for M and 775,267 for P. S trains on the incoming data alone for an average of 106 steps. Compare the same 520 held-out calls in 256 dialogues across the five service orders.

| Model | M vs P on arrival | M vs P at end | S at end |
|---|---:|---:|---:|
| 7B | 63.31 vs 63.74 | 60.49 vs 38.92 | 34.88 |
| 1B | 47.66 vs 48.64 | 42.12 vs 19.06 | 16.36 |

M minus P at 7B gives −0.44 [−1.88, 1.07] on arrival, +21.58 [19.16, 24.04] at end. At 1B these become −0.98 [−2.42, 0.48] and +23.06 [20.48, 25.61]. Repeating current examples accounts for most of the arrival improvement over S but fails to account for the end-of-stream result. These estimates compare the training inputs, not exclusively their age. Previously seen services add different kinds of example and different answer strings to the batch.

## More memory, more practice and retrieval

[All eleven 7B arms](../results/program/693/7/12345/main_double_base_warm_neighbors/effects.csv) · [All eleven 1B arms](../results/program/693/1/12345/main_double_base_warm_neighbors/effects.csv) · [7B budgets](../results/program/693/7/12345/main_double_base_warm_neighbors/budgets.csv) · [Procedure](../src/api689.py)

The [CPT4DST script](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/baseline_scripts/run_t5_replay.sh) motivated storing up to 50 pairs per service. AF and MF recompute the same deterministic selection for each previous service. L and T retain the standard 96 calls and add retrieved demonstrations to the instruction. T retrieves from the archive available when the example arrived and displays the corresponding list of signatures. L uses the current memory and list. Both use the current runtime for evaluation. This latter comparison changes **two** sources of prompt content at once.

| Model | Procedure, old → current | Arrival (%) | End (%) | Paired end change [95%] |
|---|---|---:|---:|---:|
| 7B | 50 per service, AF → MF | 66.04 → 64.64 | 57.06 → 75.87 | +18.81 [16.65, 20.88] |
| 1B | 50 per service, AF → MF | 51.07 → 48.89 | 40.10 → 62.88 | +22.77 [20.39, 25.16] |
| 7B | 96 total with retrieval, T → L | 66.40 → 65.94 | 59.59 → 63.37 | +3.78 [1.80, 5.70] |
| 1B | 96 total with retrieval, T → L | 52.13 → 51.98 | 44.71 → 47.40 | +2.69 [0.94, 4.43] |

At 7B the AF → MF end changes by order are +21.29, +17.38, +21.03, +15.27 and +19.08 points. At arrival MF trails AF by −1.40 [−2.50, −0.35]. The end advantage travels to a larger memory but fails to describe acquisition. The T → L end changes at 7B are +3.61, +4.79, +3.22, +1.01 and +6.25. At 1B the last order reverses by 0.65 points. Retrieval helps the original rendering particularly strongly. At 7B T improves on A by 10.33 points [7.19, 13.47] while L improves on M by 2.87 [−0.18, 5.88]. T and L consume 868.5 input tokens per final call, compared with 527.9 for A, M, AF and MF. Training L uses 1.31 million padded tokens per order versus 779,385 in M.

**Budget caution.** The implementation maintains the 96-call retrieval archive as a separate quantity. The AF and MF rehearsal histories draw directly from past services. Reading the field named buffer as total storage for F would understate its requirements. The eight service counts of 49, 54, 48, 45, 58, 53, 48 and 45 imply 385 retained calls if each service is capped at 50 after admission. The last update uses 335, 337, 340, 335 or 340 previous calls depending on order. On average the full schedule presents 1,353.2 earlier calls before two passes (2,706.4 presentations), takes 445.2 optimizer steps and costs about 1.92 million padded tokens with current rendering. M takes 195.2 steps. The +15.37 [13.06, 17.72] end difference of MF vs M at 7B therefore combines its storage, coverage and update advantages. A stricter comparison must cross the two memory sizes with the two draw counts and keep the corresponding numbers of updates fixed.

All results share assessment histories with the main result. This is a projection onto method invocation on Google’s SGD training source. The numbers are not scores on continual dialogue state tracking.

