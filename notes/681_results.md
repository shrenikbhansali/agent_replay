# When a new instruction describes an old game

20 December 2026 • [Eligibility](669_pre.md) · [Before training](670_pre.md) · [Practice](../src/online671.py) · [Room-level analysis](../src/order681.py) · [Counts](../results/program/681/counts.csv) · [Estimates](../results/program/681/effects.csv) · [Schedule comparison](../results/program/681/spacing.csv) · [Resources](../results/program/681/practice.csv)

Two of the published [CL-ALFRED behavior curricula](https://arxiv.org/pdf/2403.07548) separate instructions describing the same underlying game. Projecting each onto six ALFWorld families yields 384 demonstrations per schedule. We measured the agent before giving it each incoming block of 16 examples, except the first block of each family when the relevant procedure is still unavailable. After each family we also ran 84 disjoint games. Each record below concerns the training-source projection, text-only inputs and the one-call robot. There are two observations on the same set of disjoint games. The unit for uncertainty is the room, shared across both orders.

**What does access to a previous description buy?** Of 576 incoming decisions across schedules, 284 are returns to a trial previously presented in a different batch, and 166 retrieve that trial among the three nearest demonstrations. Returning to a trial can be legitimate and useful. It measures a different capability from solving a new one. For a direct test retain all training and fitted weights, remove the same-trial demonstration before retrieval by using privileged record identity, and replace it with the next eligible example. This diagnostic affects the retrieved contents only. The first-encounter and disjoint panels must agree exactly between the two deployment views. They do.

| Population | Decisions | 7B wins with and without same trial | 7B change in points [95% interval] | 1B change |
|---|---:|---:|---:|---:|
| Incoming batches | 576 | 459 / 447 | +2.08 [1.07, 3.16] | +3.99 [2.43, 5.81] |
| All returning trials | 284 | 237 / 225 | +4.23 [2.20, 6.38] | +8.10 [5.20, 11.47] |
| Returning trial actually retrieved | 166 | 150 / 138 | +7.23 [3.79, 10.84] | +13.86 [8.97, 19.57] |
| Returns with no exact wording match in the exposure history | 275 | 228 / 216 | +4.36 [2.29, 6.53] | +8.36 [5.38, 11.74] |

The original incoming win counts for ordinary practice and no retrieval are 439 at 7B and 385 at 1B. The matched retrieval policies win 459 and 446. Preventing same-trial access changes their counts to 447 and 423, and changes the estimated net gain from +3.47 to +1.39 points at 7B and from +10.59 to +6.60 at 1B. These are within-run interventions. They do not imply that every observed stream advantage came from repeated games.

**Do new game outcomes support a broader transfer claim?** The retrieval policy trains and tests with three examples. Its comparison is the same supervised update and practice slots without any retrieval. On the 504 common disjoint games, 7B increases from 731 to 752 wins over the two orders, +2.08 points [0.09, 4.26]. Among the 237 genuinely unseen procedure/object/destination combinations the two policies tie at 308/474, +0.00 [−3.81, 4.09]. At 1B the corresponding gains are +2.58 [−0.31, 5.48] and +2.11 [−2.25, 6.42]. Retrieval adds 71,568 input tokens on the 1,008 calls. On that panel disabling memory after retrieval training costs 26.19 points at 7B. That figure substantially overstates the net advantage of training and testing with retrieval.

Grouping descriptions of the same game together produces zero returns across batches. Spacing them systematically produces 384. At 7B the retrieval-trained policy with retrieval wins 752, 752 and 745 disjoint games under the published, grouped and spaced schedules, respectively. Altering spacing also affects early diversity and what is in the bank. A score on the incoming stream should report its exposure population. These controls provide little support for a substantial improvement on novel combinations.

The 10,000 room resamples condition on fixed adapters and the two projected orders. [Checks and hashes](../results/program/681/checked.json) link the 24 model runs to independent replays of the game commands.
