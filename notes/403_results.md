# Repairs on altered database contents

[Plan](403_databases_pre.md) · [Perturbation](../src/thin403.py) · [Evaluation](../src/robust403.py) · [Database checks](../results/skills/spider/learn348/tree395/robust403_7/copies.csv) · [7B](../results/skills/spider/learn348/tree395/robust403_7/repeats.csv) · [1B](../results/skills/spider/learn348/tree395/robust403_1/repeats.csv)

Start with the [fixed decisions from 399](399_results.md). Test the reference and candidate programs again on six additional database copies with seeded row deletion. If all original parents of a child are removed, remove the child, iterating to closure. The original primary key constraints, SQLite relationships, and supported joins corresponding to benchmark foreign key metadata are checked in memory. This test preserves previously supported matches along the declared directed relationships. Unrecorded domain constraints might be lost. An initial metadata check stopped because the benchmark lists SQLite's internal sequence table as a user table in store_1. We exclude that internal table, and require all referenced keys to resolve to real user tables. The checks then pass for all 28 schemas.

Six of the 168 variants retain all rows by chance. Of the 780 table instances, 111 are unchanged and 14 are empty. Removal of referenced rows can have a large effect. Of 119,802 input row instances across six copies, 80,541 are removed in total. Every one of the 7,464 reference evaluations succeeded. Thus the prespecified stable and strict metrics coincide. All original database answers reproduce. No private output from this exercise is used for training. See the [full audit](../results/skills/spider/learn348/tree395/robust403_7/manifest.json).

### Repeated development, averaged over 3732 and 3733

Percentages require a correct result on all seven databases for that question. Reach added counts new questions with at least one successful edit among four where all three base proposals miss this stricter criterion. Intervals are paired by database, as in 399.

| Model | Base | With X | Reach added | With edits | Gain over base, points | Gain over X, points |
|---|---:|---:|---:|---:|---:|---:|
| 7B D | 52.89 | 54.06 | 3.30 | 53.14 | 0.24 [−0.15, 0.65] | −0.92 [−2.00, 0.25] |
| 7B M | 52.77 | 52.85 | 4.10 | 53.78 | 1.00 [0.33, 1.78] | 0.92 [0.18, 1.81] |
| 1B D | 38.22 | 38.67 | 2.37 | 38.54 | 0.32 [−0.15, 0.86] | −0.12 [−1.08, 1.09] |
| 1B M | 37.18 | 38.46 | 3.22 | 37.90 | 0.72 [0.24, 1.35] | −0.56 [−1.31, 0.16] |

At 7B the M minus D difference in gains over the base is +0.76 points [0.16, 1.46]. It was +0.88 under single-database comparisons. At M, 17.5 of the original 20 repairs per run hold on every copy. The five harms per run remain. At 1B all correct repairs hold. With the stricter criterion the strongest X baseline, 7B D, scores 0.28 points higher than the strongest joint edit system, 7B M. The method is competitive on these cases at the expense of extra local executions. Absolute rates drop across all methods.

An incorrect query can match on all these databases. Deleting rows often preserves spurious coincidences and can leave very little signal. Reference programs and natural language can disagree. Passing this check is evidence of stability to this particular perturbation. The [distilled evaluation suite](https://arxiv.org/abs/2010.02840) uses a different construction and is intended for the held-out schemas. Our comparison also requires the same output columns in the same order as the reference. We make no Spider leaderboard claim.

