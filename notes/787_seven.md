# Which part of the household call receives supervision?

20 December 2026, 23:51 UTC · [Design](783_pre.md) · [Earlier result at 1B](787_first.md) · [7B order one](../results/program/787/olmo7/1/means.csv) · [Contrasts](../results/program/787/olmo7/1/effects.csv) · [Scoring receipt](../results/program/787/olmo7/1/checked.json)

**First of three curricula.** We vary one update from each of five common training checkpoints. All policies have access to the same updated inventory and execution memory. “With” adds three ranked demonstrations when choosing the high-level action. Each cell is game success in percent, averaging the five releases equally. There are 420 incoming games and 1,260 repeated assessments of earlier games among 504 distinct goals.

| Practice | Incoming without | Incoming with | Earlier without | Earlier with |
|---|---:|---:|---:|---:|
| Uniform mixed B | 69.52 | 65.00 | 77.83 | 78.91 |
| Method emphasis without examples M | 65.95 | 64.52 | 77.65 | 78.67 |
| Method emphasis with examples A | 55.71 | 67.62 | 80.55 | 80.07 |
| Always aligned F | 61.43 | 69.29 | 49.16 | 80.42 |
| Reassigned P | 67.38 | 67.38 | 75.30 | 79.68 |
| Direct practice D | 70.48 | 66.43 | 82.02 | 79.24 |

The A−M effect on retrieval benefit for incoming games is **13.33 points [8.65, 18.42]**. Success with examples improves by 3.10 [0.26, 6.48] and unaided success declines by 10.24 [5.90, 14.60]. The effect on procedure selection alone is 22.14 points. Moving the same amount of weight on arbitrary tokens gives −0.24 [−2.08, 1.53] on game success. The effect in excess of this control is 13.57 [9.16, 18.50]. The A−M contrast on earlier games is −1.49 [−3.43, 0.57], a difference of 14.83 [9.53, 20.75] from incoming games.

F−P changes retrieval benefit by 19.54 [13.80, 25.78] points across all available games, 7.86 on incoming and 26.87 on earlier games. A fully direct update from the mixed starting weights scores well on its own. These one-update comparisons cannot tell us the outcome of always practicing this way.

[Exact replication of the unweighted call](../results/program/786/olmo7/1/repeat.csv) holds in 3,335 of 3,360 cases. All intervals use the same paired resamples of 55 rooms and are conditional on the fitted policies. In B, M and A the assisted presentation always comes second. Training time, learning rate and context thus vary together. A stronger control would present both views within the same gradient step. See the [device comparison](790_results.md).
