# The first verdict-based retry policy does not clear the baseline

20 December 2026, 03:50 UTC. [Design](464_pre.md) · [estimation details](464_model.md) · [archive](../src/archive464.py) · [forecasts](../src/forecast464.py) · [7B receipt](../results/program/464/7/forecasts/complete.json) · [1B receipt](../results/program/464/1/forecasts/complete.json).

We reused the historical three-draw, 1,244-question Spider training-source development panel. The first answer is greedy with the closest three examples. Stop, use two more samples with that same set, or sample twice with different examples. All submissions use the locked executable plurality. We simulated 24 randomized histories per draw. Each fitting question yields only one assigned verdict. Hold the evaluation questions out by database. Use seven blocks with four databases each, in hash order. The primary analysis goes forward through blocks. A hypothetical penalty of 0.01 per two additional calls is subtracted from accuracy. A learned policy can save calls and still lose under that price. Access to all three verifier outcomes is clearly separated.

## Forward evaluation

All values in points of accuracy less retry cost. Simple policies selected for comparison on this repeatedly observed development panel use different examples on every retry after direct training (D), always retrying, and the same examples only when the first draft fails to execute after demonstration training (M). The confidence cutoff also decides between continuations. The ridge policy uses residualized action targets and current confidence. The final column is a diagnostic cutoff with full supervision on past blocks.

| Model and training | Simple | Cutoff | Ridge | Ridge − simple [95%] | Full feedback cutoff |
|---|---:|---:|---:|---:|---:|
| [7B D](../results/program/464/7/forecasts/D_forward.csv) | 52.89 | 52.36 | 51.83 | −1.05 [−1.65, −0.52] | 53.11 |
| [7B M](../results/program/464/7/forecasts/M_forward.csv) | 52.54 | 51.94 | 51.77 | −0.77 [−1.35, −0.24] | 52.47 |
| [1B D](../results/program/464/1/forecasts/D_forward.csv) | 33.86 | 33.39 | 32.79 | −1.07 [−1.65, −0.54] | 33.79 |
| [1B M](../results/program/464/1/forecasts/M_forward.csv) | 36.66 | 36.48 | 35.93 | −0.74 [−1.15, −0.31] | 36.77 |

These are paired database bootstrap intervals conditional on training draws, fit policies, logging replicates and block order. Forward training sets overlap. The estimates do not support claims about other sequences. The minimum number of assignments for a single arm within any training version, draw, block or logging repeat was 21 per size. See [logging support](../results/program/464/7/forecasts/support.csv), [calibration](../results/program/464/7/forecasts/calibration.csv), [assignment repeats](../results/program/464/7/forecasts/replicates.csv).

At 7B the cutoff uses 2.12 calls / 849 tokens versus 3 / 1,178 for D, and 2.14 / 848 versus 1.32 / 531 for M. Its differences are −0.52 [−1.16, 0.04] and −0.60 [−1.17, −0.08]. D has a real latency tradeoff. M loses even on average cost for these policies. Removing the first block or training on all other blocks leaves the cutoff below the simple policies on each of the four comparisons. Numbers may differ by 0.01 due to rounding.

## Decision

Do not scale this router on the same requests. A per-request hindsight advantage of 3.56 to 3.88 points at 7B is insufficient evidence that the identity of the better retry is learnable. In [D](../results/program/464/7/headroom_D.csv) and [M](../results/program/464/7/headroom_M.csv), even a hindsight policy that decides at block level has at most 0.27 points left at this price. The additional base-model rescoring pass in the change diagnostic would need charging at deployment. There is no gain here to justify it.

Preserve the two simple procedures and the cutoff as practical comparators. The next experiment should give the agent a reason to consult a particular experience and to override it when the request specifies a conflicting rule. A later method needs gains on its own history, including acquisition and exploration costs. This exercise has neither.

