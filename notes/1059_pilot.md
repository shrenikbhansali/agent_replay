# All calls parse and four out of five searches find the opposite journey

Development, 22 December 2026. [Design](1059_pre.md) · [Input and offline database checks](1058_pre.md) · [Census](../results/program/1058/census.json) · [Two fitted agents](../results/program/1059/two.json), CPU 7884679 · [Learner](../src/route1059.py) · [Scoring](../src/report1059.py).

## The two formats

A train or taxi client encodes a route as an ordered pair. One convention puts departure first, the other puts destination first. Both are described in the prompt. The agent needs to read the previous state, update another field from the latest dialogue and output the route in the current order. The list of legal actions and values is identical in both orders. This is a **constructed** API change over real MultiWOZ 2.2 training dialogues and an offline train database. The experiment neither makes reservations nor estimates the risk of real client upgrades.

The [census](../results/program/1058/census.json), CPU 7884492, verifies the two orders, roles, target sets and result sets. On A, all 200 dialogues have two unspoken locations carried into the current call, a real change outside those fields, and an alternative paired journey with the endpoints exchanged. Train accounts for 160, of which 154 have nonempty reference results in both directions. Of those, 150 have a deterministic target whose reversal yields the opposite nonempty results. The Natural comparison uses 200 different train and taxi follow-ups without counterfactual journeys, including 133 genuine edits to endpoints. Its lookup support is 96 trains. The conventions and presentations are imposed even in this comparison.

**Matched** starts at the previous named learner and learns the positional format on 112 already-taught train and taxi requests, using only agreeing pairs of conventions. **Named** uses the original weights and lets a deterministic converter handle the roles before and after inference. It still has to update the actual values and identify the right service. C presents a matching prior input. X presents the same information in the other convention.

## What the verifier selects on the 232 practice dialogues

| Learner | Approvals out of 928 | Agreeing among approvals | Expected matching count from margins | Excess share in points | Two matching approvals only |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B | 365 | 322 | 184.00 | 37.81 | 119 |
| Granite 8B | 360 | 332 | 184.33 | 41.02 | 141 |

Each request contributes four actual attempts, one per presentation. The expectation uses the independent coupling of the two accepted margins **within the same request**. Neither dialogue label selection nor the display frequencies alone account for this contrast. Exactly two requests in each model succeed on all four presentations. [1060](1060_pre.md) changes which old presentation is attached to an approved call. There is no feedback on A or Natural.

## What happens on the upcoming dialogues

Means on A, equally weighted by learner. Averages for X include two order changes for each of the two journeys. All intervals below resample dialogues, keeping the fits and presentations together.

| Outcome | Matched | Named |
|---|---:|---:|
| Whole call C | 71.31 | 64.50 |
| Whole call X | 0.50 | 64.50 |
| Whole call X, original journey | 0.50 | 64.50 |
| All four X calls right | 0.00 | 61.75 |
| Valid X call | 100.00 | 98.12 |
| Endpoints reversed, X | 98.19 | 0.62 |
| Other fields right, X | 70.62 | 65.00 |
| Whole call X if every prediction is reversed | 69.94 | 0.12 |
| Right train set C | 82.39 | 73.70 |
| Right train set X | 0.24 | 73.70 |
| Wrong nonempty train set X | 96.43 | 19.48 |
| Exact opposite journey's result set X | **81.90** | 0.00 |
| Right train set X if every prediction is reversed | 81.90 | 0.00 |

The opposite-journey rate is 80.52% for OLMo 3 and 83.28% for Granite, 81.90% [76.62, 86.93] overall. This compares entire nonempty result sets against both annotated journeys. It counts all supported X requests in the denominator. Train lookups do not check passenger count, so a correct lookup is a different outcome from a completely correct state.

On Natural the corresponding whole-state X figures are 8.62 and 59.50, versus 67.88 and 59.50 for C. Matched's right-result rate falls from 81.25 to 8.07, with 85.68 wrong nonempty. Reversing each output restores the right result on 76.04%. The alternative journey is only defined for A.

The Matched agents have been trained on a shortcut. They keep the previous locations in place. Validation alone cannot help. When both declarations can be parsed reliably, expressing the prior state in the new order is equivalent to C and is an excellent solution. The experiment isolates an error in meaning behind legal calls and its selection for future learning. It does not establish a deployment advantage for neural rehearsal over a converter.

## Initial format controls

[All four learners](../results/program/1059/all.json), CPU 7884821. Parent without additional positional training already has a large mismatch problem, 54.25% correct states on C and 2.25% on X. On X, 95.06% are legal, only 0.32% of train results correct and 63.31% reversed. Matched increases C and also increases opposite trips to 81.90%. The failure is present before teaching only agreeing conventions. Mixed acquisition with all four order combinations instead achieves 68.69% correct C, 58.75% X, 40.50% simultaneously on all four X calls, 73.05% right train results on X and 9.66% opposite. Its Natural X exact state score is 47.75. It sees twice the number of teaching prompts as Matched. The matching-only training is a controlled learning history and does not explain the entire initial deficit.

## Seven agents from 7B to 32B

[CPU 7884970](../results/program/1059/seven.json). Individual numbers from the initial Matched learner, before applying a replay rule. The column for excess is the difference between the actual fraction of agreeing order declarations among successes and that obtained under independence at fixed per-request margins.

| Agent | Practice approvals | Excess, pp | Two matching approvals only | A exact C | A exact X | Opposite trains X |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B | 365 | 37.81 | 119 | 68.00 | 0.75 | 80.52 |
| Granite 3.3 8B | 360 | 41.02 | 141 | 74.62 | 0.25 | 83.28 |
| OLMo 2 7B | 313 | 35.14 | 103 | 66.25 | 0.00 | 81.66 |
| Phi-4 14B | 444 | 32.73 | 100 | 77.88 | 1.38 | 81.98 |
| OLMo 2 13B | 347 | 36.60 | 114 | 60.12 | 0.12 | 70.94 |
| Mistral Small 24B | 388 | 45.45 | 170 | 79.25 | 0.50 | 86.69 |
| OLMo 3 32B | 407 | 36.53 | 114 | 76.50 | 1.62 | 84.09 |

Across these seven fits **zero** of 1,400 agent-dialogue pairs have all four X calls correct. This is 200 shared dialogues. On individual X calls 99.79% [99.55, 99.96] are valid and 0.66% [0.30, 1.09] correct. The endpoints are reversed on 97.68% [96.73, 98.52] and the other fields are correct on 71.00%. The 154 linked train dialogues return the exact opposite journey 81.31% [76.37, 85.95] of the time, a wrong nonempty result 96.41% and the requested set 0.42%. The latter is 81.84% on agreeing formats. On Natural full calls are 11.39% X and 67.68% C. The two largest agents show the same risk as the smaller ones, in contrast to the [SGD spelling condition](1030_pilot.md). This is a result on the stipulated learning history. It does not show that an untrained agent would always make the same mistake.
