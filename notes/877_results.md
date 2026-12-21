# Filtering for success changes how often the two aids appear together

21 December · [Derivation](877_pre.md) · [Scorer](../src/keep877.py) · [Intervention](835_results.md) · [Token-preserving control](843_results.md)

Suppose a deployment independently flips two fair coins to give a learner the tool list and examples. An archive keeps only exact calls. How often did those successes use a familiar pairing? Each question was answered in all four conditions. We can calculate the expected composition of such a log directly.

| Intervention | Size | Fraction successful | Familiar combination in archive | Excess over independently drawing from each aid's frequency among successes, by request | By skill |
|---|---:|---:|---:|---:|---:|
| [List present](../results/program/877/835-7-123/effects.csv) | 7B | 46.27% | **55.39%** | **6.37 [4.26, 8.58]** | 6.80 |
| [List present](../results/program/877/835-1-123/effects.csv) | 1B | 40.10% | 56.85% | 8.08 [5.44, 10.75] | 8.97 |
| [Order only](../results/program/877/843-7-123/effects.csv) | 7B | 48.53% | 52.05% | 2.27 [1.17, 3.43] | 2.57 |
| [Order only](../results/program/877/843-1-123/effects.csv) | 1B | 42.29% | 53.85% | 4.32 [2.44, 6.70] | 4.70 |

The last two columns give differences in percentage points. The third and fourth columns describe two different denominators, all attempts and successes. At 7B with lists, the exact probability of a match after drawing independently from the successful frequencies for each request is 49.02%, a little below chance. The minimum after arbitrary re-pairing is 6.05%. Thus an excess over chance is avoidable under the measured per-request marginals. This is a statement about replay weights. It does not imply that another display would have led to success during collection.

Only 59.35% of request and fit pairs in that comparison succeed at least once. No amount of rearrangement of successes gives a learning target for the other 40.65%. The same fraction with the balanced model B is 59.90%. The magnitude of the dependence across tools, measured as the unsigned difference between the retained distribution and the product of the marginals by skill, is 7.53 points for X/Y and 1.63 points for B. All intervals condition on the six original histories. Bootstraps resample 18 API pairs within introduction batches. The quantity in the fourth column rescales the earlier interaction. The last two columns additionally use the joint pattern of successes. None of the columns is independent replication or evidence of an effect **after** training from the filtered successes.

[Additional household diagnostic](../results/program/877/A-7-1/effects.csv) on the first 7B curriculum gives 54.79% familiar pairings among successes at the final release, and 5.66 [4.26, 7.49] points after controlling the two individual frequencies. Grouping by skill gives 5.93 points. This is across the actual traffic mix with 420 earlier and 84 incoming games. The broader study measures all transitions with a different weighting.

[Attempt 7860008](../logs/ed-keep877-7860008.log) detected that the pair ID field alone was insufficient for 18 distinct clusters. The [archived scorer](../logs/keep877.7860008.py) wrote no results. [7860014](../logs/ed-keep877v-7860014.log) used introduction batch plus pair ID and resampled within batch. Independent enumeration of both positions on the successful log and of feasible fixed-margin tables passed on 510 signed distributions. No model predictions changed.
