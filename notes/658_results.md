# Does the preference survive on the next incoming games?

20 December 2026 • [Design before deployment](655_pre.md) · [Verified intake](../results/program/655/verified.json) · [Previous panel](652_results.md) · [Two-type learner](642_results.md) · [Three-type execution](../src/next657.py) · [Two-type execution](../src/next660.py)

## Units and readouts

The 232 later assignments in the four-plus-two split and 348 assignments in the three-plus-three split share 116 repeated placement games. We checked native resets on 464 distinct opening states. Every game is from the existing development intake. Each model has a disjoint prefix and next block, and its future commands and rewards are excluded from training. The method has been developed on other cohorts and with other learners on some of these same games. This is a temporal transfer test with supervised acquisition and fixed intake.

Each block is interleaved by family. At eight demonstrations per arriving family test the next 24 per family. At 32 test the next 32 per family. Both evaluations use the 96-new-slot training controls and the same fixed early location history, with one whole-game reward at 50 commands. M uses plain practice and L uses practice conditioned on the current demonstrations. The four columns cross that practice choice with memory off and on at deployment. Interaction is L minus M under retrieval less the same difference under no retrieval. The last column is L-on relative to M-off in percentage points. Intervals are conditional on one stream and fit, preserving rooms and the paired cases. All intervals are nominal.

| New families | Size and date | Next games | M off | L off | M on | L on | Interaction | Matched advantage of L |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Three | [7B, 8](../results/program/658/olmo7/7850619/8/fixed/summary.csv) | 72 | 50 | 45 | 46 | 50 | +12.50 | 0.00 [−7.02, 6.25] |
| Three | [7B, 32](../results/program/658/olmo7/7850618/32/fixed/summary.csv) | 96 | 73 | 45 | 72 | 76 | +33.33 | +3.13 [−2.97, 9.68] |
| Three | [1B, 8](../results/program/658/olmo1/7850621/8/fixed/summary.csv) | 72 | 49 | 47 | 46 | 45 | +1.39 | −5.56 [−12.77, 0.0] |
| Three | [1B, 32](../results/program/658/olmo1/7850620/32/fixed/summary.csv) | 96 | 69 | 57 | 65 | 75 | +22.92 | +6.25 [−0.92, 15.22] |
| Two | [7B, 8](../results/program/661/olmo7/7850166/8/fixed/summary.csv) | 48 | 40 | 18 | 35 | 38 | +52.08 | −4.17 [−12.50, 3.85] |
| Two | [7B, 32](../results/program/661/olmo7/7850182/32/fixed/summary.csv) | 64 | 55 | 14 | 49 | 51 | +67.19 | −6.25 [−16.67, 3.70] |
| Two | [1B, 8](../results/program/661/olmo1/7850167/8/fixed/summary.csv) | 48 | 36 | 24 | 30 | 39 | +43.75 | +6.25 [−2.22, 16.28] |
| Two | [1B, 32](../results/program/661/olmo1/7850183/32/fixed/summary.csv) | 64 | 52 | 25 | 47 | 54 | +53.13 | +3.13 [−4.29, 11.43] |

For the primary three-family, 7B, release-32 readout, enabling retrieval during training improves success by 4.17 points [0.90, 9.20] **when both systems must use retrieval**. Removing that requirement from the ordinary learner changes the comparison. On two incoming families, the cost of removing the memory after practice becomes particularly high. Neither matched system wins consistently across these next blocks. There is no clean causal separation of training order from skills, repeated draws, training set size and task composition in this comparison.

The time-aware T control in [649](649_pre.md) trains on examples from before each demonstration. It wins 80 of the 96 incoming tasks at the primary readout, versus 76 with the retrieval-conditioned learner and 73 with M off. At 1B the three counts are 76, 75 and 69. On the recurring 7B panel T with current retrieval won only 85 of 120. The new games all come from the three arriving types. A changing mixture can alter the apparent ranking and justify a new forecast experiment. This finding is exploratory.

## A longer view after the release-32 update

[Aggregation](../src/later668.py) · [Results by strategy](../results/program/668/summary.csv) · [Paired differences](../results/program/668/effects.csv). Holding each checkpoint fixed, evaluate first attempts on all games at positions 33–116 per incoming queue. This combines the already reported next 32 with the following 32 and final 20. Each task occurs once per assignment order. Current retrieval means refreshing only at 32, 64 and 96 with released supervision. Frozen means keeping the release-32 memory until the end. The full-horizon pooling and choice of highlighted timing contrast were made after looking at block results.

| Incoming families and size | Games | M off | M on | L off | L on | L frozen | X off | T on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three, 7B | 252 | 185 | 185 | 120 | 185 | 190 | 184 | 194 |
| Three, 1B | 252 | 180 | 172 | 146 | 183 | 182 | 176 | 190 |
| Two, 7B | 168 | 128 | 124 | 30 | 128 | 125 | 126 | — |
| Two, 1B | 168 | 120 | 115 | 54 | 133 | 127 | 119 | — |

* **Equal totals can hide dependence.** On three families at 7B, L on gains twelve games and loses twelve relative to M off, a net zero [−3.67, 3.96 points]. On two families, it gains nine and loses nine [−5.78, 5.62]. The interaction on the latter population is +60.71 points [48.34, 70.85]. Dependence can be large even when the better matched strategy is unclear.
* **Deployment support can substitute for more supervised positions.** At 1B on two families, matched L beats M by 13 games [+1.80, +13.27 points]. Changing the incoming budget from 24 to 96 raises the M-off score from 74 to 120, and the L-on score from 126 to 133. At 7B on the same stream the two dose responses are 106 to 128 and 132 to 128. This also changes old rehearsal from eight to 32 slots, exposure to distinct records and the number of gradient steps. On three incoming families the analogous 7B responses are both 184 to 185. This contrast is a hypothesis for resource allocation, conditional on the arrival stream.
* **Refresh can move in either direction.** At 1B on two families, updating only the memory of L wins six extra games with no losses [+0.70, +7.24 points] over keeping it frozen at release 32. At 7B on three families there are six gains and eleven losses [−4.43, +0.45 points]. T on wins nine more than M off at 7B and ten more at 1B on the three-family split, with intervals that include zero. Targeting a new sequence is essential before choosing this as a learning strategy.
* **Scope.** An exact normalized match with a selected current example occurs on just two of 252 requests and four of 168 requests, respectively. The sensitivity excluding these cases is labeled “unique” in the tables. It is insufficient to assert compositional novelty. The final recipient of each example still sees related vocabulary and families.
