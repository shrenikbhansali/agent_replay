# What does a recent demonstration tell us after the update?

21 December 2026, 02:03 UTC · [Plan](839_pre.md) · [Code for scheduling](../src/priority839.py) · [Scoring](../src/reread840.py) · [Alternatives](838_literature.md) · [7B scores](../results/program/840/olmo7/means.csv) · [1B scores](../results/program/840/olmo1/means.csv)

**The same clue is useful before practice and of little help afterwards.** On the 7B STE development stream, offer a demonstration pair to half of a pre-update batch. Favoring requests whose nearest example just arrived improves pre-update accuracy by 4.21 percentage points versus distributing this help uniformly. On the same questions with the same choices after training, it changes accuracy by −0.57. The difference is 4.77 [1.98, 7.40]. The corresponding effect at 1B is 2.82 [−0.13, 5.66].

## At a quarter of requests helped

Use mixed direct and E5 rehearsal throughout. The clock marks the end of each update. Early policies spend their entire quota in the pre-update phase. Ties are resolved uniformly at random and we compute exact expectations. The first row takes a quarter of each phase. Accuracy is the mean over both phases in each of three releases, with equally many requests per API and equal weight for releases.

| Priority | 7B exact (%) | 1B exact (%) | Fraction requiring E5 search | 7B model tokens |
|---|---:|---:|---:|---:|
| Uniform across phases | 46.78 | 39.89 | .25 | 124.76 |
| Early, uniform | 49.56 | 42.29 | .25 | 124.80 |
| Early, highest similarity | 50.39 | 43.37 | .50 | 125.41 |
| Early, highest similarity margin | 49.83 | 42.64 | .50 | 124.47 |
| Early, recent closest demo | 51.66 | 43.18 | .50 | 124.68 |
| Early, either demo recent | 51.43 | 43.00 | .50 | 124.55 |
| Early, recent closest then highest score | 51.84 | 43.31 | .50 | 124.93 |
| Early, older closest demo | 47.46 | 41.39 | .50 | 124.91 |

The [primary comparison](../results/program/840/olmo7/effects.csv) is recent closest versus uniform, both early. The 7B gain over the two phases is 2.10 [0.83, 3.31] points. The recent rule gains 1.27 [−0.63, 3.13] over prioritizing by similarity, which has the same search budget. At [1B](../results/program/840/olmo1/effects.csv) these contrasts are 0.90 [−0.44, 2.20] and −0.19 [−2.36, 1.88]. We cannot conclude that recency reliably beats similarity. Repeated requests and their service times are grouped by API in 10,000 resamples within release of introduction. Schedules are fixed on the original batches. This is one order and fit per history.

For the 346 decisions requiring nonempty calls absent from the teaching set, recency reaches 32.03% at 7B, against uniform early 31.82 and similarity 30.34. At 1B the respective numbers are 26.65, 26.44 and 23.93. These subgroup means weight requests equally within release, then releases equally. They measure the delivered schedules. Recency serves 23.71% of subgroup requests and similarity 12.19%. Do not claim a substantial improvement on novel calls. At 7B the unlimited E5 specialist still leads by 7.24 points [4.90, 9.61] on the full stream. Prioritizing all early requests with twice the display budget scores 55.64%.

## A rule with no batch or fixed size

Search before the update, then show examples only when the closest one has just arrived. After the update answer directly. At 7B this uses examples on 17.97% of queries and scores 51.56 versus 48.98 with the same expected number of random displays in each phase. At 1B it scores 42.58 versus 41.48. It searches the whole pre-update phase. Label-informed analysis reveals that the nearest example's age predicts whether the query is about an incoming API on [97.25%, 95.27% and 94.38%](../results/program/840/olmo7/lookup.csv) of the three releases. These accuracy levels depend on how related the operation names and request language are across releases.

The [scheduling pass](../logs/ed-rank839-7858316.log) re-encoded the two-example archive and reproduced all 1,792 deployment lookups. It checked random tie handling by enumerating permutations of small cases, every quota and monotonicity. [Scoring](../logs/ed-read840-7858328.log) rechecked the age labels against 809 and recovered all overlapping uniform phase schedules in 831 for four learners at both sizes. Official splits and reserved games remain outside these studies.
