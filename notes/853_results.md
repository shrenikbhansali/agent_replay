# Persistent associations hurt. Is alternating better than drawing afresh?

21 December 2026 · [Frozen comparison](850_pre.md) · [Checks](850_checks.md) · [7B primary receipt](../logs/ed-policy8537-7860060.log) · [1B replication](../logs/ed-policy8531-7860092.log) · [Report script](../src/report853.py)

**The primary test does not support a benefit from remembering the previous pairing.** Alternating the display of each archived record beats fresh random assignment by just **0.11 points [−0.60, 0.76]** on average across four deployments. The mean of each fit's worst deployment changes by −0.15 [−1.23, 0.98]. At 1B the estimates are +0.61 [−0.62, 1.92] and +1.64 [−1.05, 4.87]. Neither is an equivalence test.

The larger, consistent effect is the cost of letting an association persist on a skill. Redrawing the pairing every time beats caching a bit for an entire API by **4.86 [2.58, 7.53]** at 7B, 3.19 [1.46, 5.22] at 1B. Even if a pipeline caches two independent bits for the two records of a tool, the corresponding advantage is 2.68 [1.57, 3.89] at 7B and 1.91 [0.86, 3.01] at 1B. Forcing the two records to have opposite signs shrinks this difference to +0.55 [−0.20, 1.32] and +1.03 [−0.34, 2.48]. The same record can receive exactly the same treatment every time and yet the tool can see both pairings.

| Rehearsal association | Record excess | Tool excess | 7B neither | List | Examples | Both | 7B mean | 1B mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S, fixed by tool | 1.000 | .980 | 42.54 | 45.68 | 52.55 | 54.23 | 48.75 | 43.82 |
| C, fixed by record | 1.000 | .562 | 48.11 | 48.09 | 53.50 | 54.04 | 50.94 | 45.10 |
| P, opposite records | 1.000 | .024 | 52.72 | 51.69 | 53.58 | 54.29 | 53.07 | 45.99 |
| R, redrawn | .235 | .154 | 53.24 | 52.03 | 54.32 | 54.88 | 53.62 | 47.01 |
| T, alternate | .026 | .023 | 53.78 | 51.88 | 54.35 | 54.89 | 53.73 | 47.62 |

Excess is the absolute difference in counts of the two assignments per unit, summed over units and divided by the number of replay slots, then averaged across blocks. Total signed excess is zero in every arm and every optimizer step. All learners update on the same 4,224 presentations in the same 264 steps, including 912 earlier replay slots with two presentations per slot. Each uses the same teaching calls, nearest neighbors, token budget and individual rates of list and example exposure. The text displayed is always current. One unpaired tool receives opposite assignments in S. Its two records keep batch totals exact.

| Size | Block and seed | S | C | P | R | T | T − R | R − S |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7B | 1, 18501 | 47.99 | 52.03 | 53.00 | 53.92 | 53.53 | −0.39 | 5.93 |
| 7B | 2, 28501 | 48.32 | 50.14 | 53.18 | 53.46 | 54.43 | 0.97 | 5.14 |
| 7B | 3, 38501 | 49.94 | 50.64 | 53.02 | 53.46 | 53.22 | −0.24 | 3.52 |
| 1B | 1, 18501 | 42.45 | 45.35 | 46.25 | 46.40 | 46.79 | 0.39 | 3.94 |
| 1B | 2, 28501 | 43.99 | 44.54 | 45.22 | 46.74 | 48.09 | 1.35 | 2.75 |
| 1B | 3, 38501 | 45.01 | 45.42 | 46.49 | 47.90 | 47.98 | 0.08 | 2.89 |

Use the additional [745](745_pre.md) STE development panel, 857 requests for 37 earlier tools. Both adapter initialization and the random assignments vary across blocks. The 15 7B fits all used H200, the 15 1B fits H100. Average within tool and then across tools, fits, and uniform deployments. Recompute the worst fixed deployment separately within each fit and bootstrap draw. Intervals use 10,000 paired tool resamples within introduction batches conditional on these fits. These data were previously used in an order study. The 7B and 1B estimates on this panel are a replication within one source.

## What changes in the responses?

At 7B, switching from a fixed assignment per tool to fresh draws raises direct exact success by 10.70 [4.88, 18.17] points and success with both aids by just 0.65 [−0.55, 1.85]. Averaged over deployments, method choice gains 6.91 [4.02, 10.03] and argument accuracy gains 3.81 [1.81, 6.20]. Syntactic validity changes by −0.06 [−0.14, 0.00]. On 312 incoming requests for 13 tools there is little change, +0.29 [−0.21, 0.88] points. The change on the entire 1,169-request panel is +3.68 [2.01, 5.63].

The 176 earlier nonempty calls absent from teaching cover 24 tools. At 7B the same R − S advantage is +6.50 [2.48, 11.20] with the original retrieval rule, +4.59 [1.72, 7.78] after moving to E5 at service time. The corresponding **1B result is inconclusive** at +0.12 [−2.62, 2.55] and +1.32 [−0.02, 3.13]. For T − R on this group we have −0.13 [−1.08, 0.73] and −0.23 [−1.13, 0.63] at 7B, −0.49 [−2.05, 0.81] and −0.33 [−1.92, 0.95] at 1B. On all earlier tools the primary contrast with E5 is +0.06 [−0.53, 0.64] at 7B and +0.54 [−0.67, 1.83] at 1B. The two retrieval rules agree on the first choice 570 times out of 1,169. They share 1,223 of 2,338 query and example pairs.

The cleanest recommendation is to include a fresh random control whenever possible. We can explain a failure of replay, but attributing algorithmic superiority to a particular counter or alternation procedure would go beyond this evidence. [7B disaggregated effects](../results/program/853/olmo7/effects.csv) · [1B effects](../results/program/853/olmo1/effects.csv) · [Exposure counts](../results/program/853/olmo7/exposure.csv)
