# When demonstrations stop helping, what has changed?

20 December 2026 · [Before seeing the outputs](742_pre.md) · [Program](../src/change743.py) · [Rollout results](741_results.md) · [Skill retirement literature](758_literature.md)

Hold the last 100 demonstrations, candidate APIs and every request prompt fixed. The last block of 78 optimizer steps changes a mixed-practice agent from its third to its fourth checkpoint. Evaluate it with and without its two highest-ranked worked examples on both sides of the update. No list of names is shown in these comparisons. The incoming cohort comprises the same 208 requests for the 13 latest APIs.

| OLMo 2 | Before, direct | Before, examples | After, direct | After, examples | Change in retrieval advantage, before minus after |
|---|---:|---:|---:|---:|---:|
| 7B | 3.37 | 14.42 | 64.90 | 64.90 | +11.06 [1.92, 21.63] |
| 1B | 7.69 | 17.79 | 58.17 | 59.13 | +9.13 [−4.33, 25.48] |

At 7B, the direct policy gains 61.54 points and the example-conditioned policy gains 50.48 points. The smaller retrieval advantage therefore accompanies improvement on both routes. On the earlier 592 requests the same change is −3.21 points [−7.43, 0.68]. The incoming-minus-earlier difference is +14.27 [4.17, 25.58] at 7B and +9.47 [−5.33, 27.00] at 1B. Intervals resample APIs 10,000 times within each release holding all prompts together. The two cohorts contain different tools. The entire training block includes practice on both earlier and incoming skills.

## Tracking individual incoming requests

The 7B agent has equal rates after the update with and without examples. These routes disagree about success on **20** requests. The breakdown shows why a zero mean gap cannot decide which requests can safely lose access to memory. Counts come from the [paired transition file](../results/program/743/olmo7/B_D_R_F_L/transitions.csv).

| 7B before update | Both succeed after | Only with examples after | Only direct after | Neither succeeds after |
|---|---:|---:|---:|---:|
| Both succeed | 6 | 0 | 0 | 0 |
| Only with examples | 24 | 0 | 0 | 0 |
| Only direct | 1 | 0 | 0 | 0 |
| Neither succeeds | 94 | 10 | 10 | 63 |

All 24 retrieval-only cases become successful in both conditions. Of those 24, 19 answers were already in the two-item-per-API memory, and **zero** are in the 45-request subset with new, nonempty calls. At 1B all 22 cases make the transition, including 11 with a stored answer and five with a new, nonempty call. The latter counts are too small for a broad claim. At 7B the new, nonempty subset starts at zero with either route and ends at 27.50% direct and 35.94% with examples when averaging over the eight represented APIs. That is a different direction from the overall retrieval effect.

## Consequences for a method

The full intervention changes which requests benefit from reading. It does not establish that **seeing** examples caused the improvement in answering without help. An example-conditioned specialist starts its update with a different ability and a different set of retrieval-only successes. Comparing the two selected groups of successes would confound the estimate. A direct test should start from one identical checkpoint whose earlier successes have already been fixed, then change only how it practices the next block. Training before that block and evaluation after it must be unchanged. Keep a separate analysis of work that actually requires new arguments.

The archive-checking harness supplies a further negative control. Under the updated 7B weights the refreshed routing rule changes incoming accuracy by −3.85 points [−8.65, 0.00] relative to keeping the previous decisions. A policy that adapts every time the checkpoint changes can be premature. This result is conditional on the current tie rule and two retained examples per API.

[7B complete contrasts](../results/program/743/olmo7/B_D_R_F_L/effects.csv) · [1B contrasts](../results/program/743/olmo1/B_D_R_F_L/effects.csv) · [1B individual transitions](../results/program/743/olmo1/B_D_R_F_L/transitions.csv)
