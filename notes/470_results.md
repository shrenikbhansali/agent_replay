# Where should an agent write a batch of successes?

20 December 2026. [Protocol](470_pre.md) · [experiment inputs](../results/program/470/inputs.json) · [response lock](../results/program/470/seal.json) · [27 policies](../results/program/470/scores/cells.csv) · [example and costs](../results/program/470/examples/trace.csv).

## Immediate decision

Do not expand this particular three-way intervention. A policy that writes all three ways fails to establish a gain over the matched alternative. The learned check rarely changes what the agent submits. Retrieval can hurt even on nearby requests. A future test should make the procedure an active and verifiable part of solving a task and measure when the weights still use evidence from memory.

Two independent starting adapters each practiced a common archive of 1,887 approvals. Each of 12 skills contributes 16 examples F and a separate comparison bundle R. From each checkpoint we made 24 additional adapters. Each practiced its assigned bundle with common replay for eight updates. A memory write enables retrieval of three related examples from the assigned bundle. A procedure write compiles phrase-conditioned checks from earlier successes. If applicable and missing from the first draft, a check can change the third prompt and preference among executable candidates. N means skip the corresponding write. Tags are ordered **weights, memory, procedure**. We evaluated 24 cue-bearing and 16 nearby cue-absent requests per skill, 381 distinct requests overall. Totals include 26,426 generated attempts. We executed each distinct request and answer pair once under the grading rules, with 6,999 unique evaluations.

| Assignment | Cue present S | Nearby S | Input tokens per vote, cue present | Output tokens per vote, cue present |
|---|---:|---:|---:|---:|
| NNN | 53.30% | 55.99% | 579 | 99 |
| RRR | 51.39% | 47.92% | 1,082 | 103 |
| FFF | 52.95% | 49.22% | 1,083 | 96 |

Branch practice adds an average of 15,948 input and 1,873 target tokens for F and 15,942 and 1,859 for R, once per updated branch. NNN uses the common prior. FFF relative to RRR changes submissions by +1.56 pp [−3.50, +6.53] on the [focused stratum](../results/program/470/scores/focused_database.csv) and +1.30 [−4.62, +7.32] on the [nearby stratum](../results/program/470/scores/outside_database.csv). The three-way difference on focused requests is +0.52 [−0.17, +1.31]. With F versus N, writing everywhere gives −0.35 and −6.77 [−12.28, −0.35] respectively. Against a two-component policy chosen using the other bundles the F/N full write loses 8.33 points on nearby requests. All are exploratory comparisons.

The F-versus-N retrieval main effect averaged over other assignments is +0.82 pp on focused items and −8.46 pp [−13.84, −2.29] on nearby items. The gap is +9.29 [0.44, 17.26] with [database resampling](../results/program/470/examples/db.csv) and [4.08, 14.41] with [bundle resampling](../results/program/470/examples/bundle.csv). Against R, the same difference shrinks to +1.00 [−7.31, +8.42] by database. The cues define different question populations. This result does not identify a causal effect of adding a cue or a reliable crossover in which write to choose. Bundles, requests and priors are reused. Neither resampling analysis by itself captures every source of dependence.

[Support](../results/program/470/scores/support.csv) is the bottleneck. Although both eight-cell designs are full rank, across F/N arms a procedure activates on only 38 of 576 focused skill-request-draws and changes an answer on 14. On nearby items those counts are 14 and 3 of 384. Across F/R arms the counts are 56 and 26, and 15 and 6, respectively. Under an [independent rescue and damage calculation](../results/program/470/scores/rescue.csv), focused F/R predicts 53.77% versus 52.95% observed. Of 280 initially wrong votes, a single weight, memory or procedure change separately rescues 5.00%, 21.79% or 2.86%. Their union rescues 23.57% and FFF rescues 21.07%. FFF also spoils 16.89% of initially correct votes. Complementarity cannot be inferred from rescue counts alone.

## A complete example chosen by the first public trigger

Draw 4701, bundle ge, request 6790. The learned phrase “at least” appears in 16 prior successes and 13 include the corresponding comparison, against a background frequency of 2.23%. The procedure can steer sampling and selection. Slots are zero based. The first two requests cost 420 input tokens each for FFF and the third 463, with three 29-token replies. All 24 attempts in the table execute. All fail on the grading state. The selected answer changes slots in two branches. A rule firing and a correct answer are distinct events.

| Placement | Active | Chosen slot | Total input | Total output | Extra practice input + target |
|---|---|---:|---:|---:|---:|
| NNN | no | 0 | 615 | 139 | 0 |
| NNF | yes | 0 | 658 | 180 | 0 |
| NFN | no | 0 | 1,260 | 87 | 0 |
| NFF | yes | 2 | 1,303 | 144 | 0 |
| FNN | no | 0 | 615 | 154 | 14,159 + 2,200 |
| FNF | yes | 2 | 658 | 185 | 14,159 + 2,200 |
| FFN | no | 0 | 1,260 | 87 | 14,159 + 2,200 |
| FFF | yes | 0 | 1,303 | 87 | 14,159 + 2,200 |

The H100 warm-start attempt 7843447 failed at allocation during training. Retry 7843472 and draw 7843448 ran on H200. We used the successful checkpoints, charged the failed run and kept the same workload. See [replication and instrumentation](../src/inspect479.py).
