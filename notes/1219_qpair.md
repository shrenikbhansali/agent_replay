# Choosing among two winners teaches a rule for deciding between a winner and a loser

24 December 2026 UTC · [Before running](1219_pre.md) · [Training inventory](1219_population.md) · [Checked Qwen results](../results/program/1219/qpair.json)

First read on Qwen3-8B, one seed, First versus Last. The SQL verifier and both solver drafts are fixed. The model writes a complete answer after seeing **both** drafts, with neither name visible. Order is fully counterbalanced in training, including within each update. On 559 training questions where just one answer worked, all supervision is identical regardless of position. We change only which program is the target when the verifier accepts two different programs. There are 703 such questions. The two policies have the same number of instances of **each** target per question per update.

## Where exactly one answer passes

The first two columns measure the advantage in points of placing the correct solver answer first, separately for the two fitted models. The priority effect is half the difference between these two advantages. It averages over the two ways of assigning priority, so a stable preference for the first draft cancels. We compute the conflict population once from the original solver responses. No question is removed because the student fails to answer.

| Population | First | Last | Priority effect [95% interval] | Stricter grade |
|---|---:|---:|---:|---:|
| Spider dev, 305 | +23.61 | −22.30 | +22.95 [16.91, 27.32] | +21.64 |
| BIRD dev, 457 | +22.98 | −19.91 | +21.44 [15.87, 26.13] | +19.26 |
| GSM8K test, 87 | +18.39 | −21.84 | +20.11 [13.22, 27.01] | +13.22 |
| SVAMP, 42 | +9.52 | −4.76 | +7.14 [0.00, 14.29] | 0.00 |

Both SQL effects grow when both proposed programs execute, to +30.95 [20.08, 38.65] and +26.95 [19.33, 35.00] points respectively. The direction is positive regardless of which actual solver is correct. The changes are largest when the correct solver is OLMo, +42.71 and +38.00. All time-sensitive references can be removed without changing the two primary point estimates. The stricter SQL comparison keeps column order.

The student saw no math examples during this adaptation. On all four math runs the reader returned a readable number on every problem, with no SQL-like output or truncation. Requiring the requested final-line format still gives +13.22 [6.90, 19.54] on GSM8K. The SVAMP result is low precision and fails to show a shift under the strict grade. Neither math row is a full benchmark score. We cannot claim generalization to math as a whole.

## Why ordinary execution scores can miss this

| Benchmark | Training rule | OLMo displayed first | Qwen displayed first | Equally weighted | Changes in success on reversing the order |
|---|---|---:|---:|---:|---:|
| Spider, all 1,034 | First | 74.37 | 77.27 | 75.82 | 7.35 |
| Spider, all 1,034 | Last | 77.27 | 74.56 | 75.92 | 6.77 |
| BIRD, all 1,534 | First | 40.09 | 44.00 | 42.05 | 7.43 |
| BIRD, all 1,534 | Last | 43.87 | 40.03 | 41.95 | 6.84 |

These fixed displays require no knowledge of which proposal passes. The average scores differ by about **0.1 percentage point** on each benchmark, even though the better ordering reverses. This is a pair of point estimates. It does not establish equivalence. Using the Qwen solver alone gives 75.82% and 43.48%, so neither fitted system has demonstrated a robust improvement over the stronger solver. The useful intervention would have to improve the poorer fixed ordering without an unacceptable loss on average. The uniform rule and the unadapted reader remain separate checks.

All intervals use 10,000 paired resamples, grouped by database or arithmetic problem, with just one fit per rule. Independent CPU checks followed H200 jobs 7941523 and 7941989, from bx283 and bx291. The first joint CPU analysis was 7944738. Three paired seeds and the second learner are required by the original criterion. This early read is descriptive.
