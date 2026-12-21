# A change in the harness can reverse which experience is worth practicing

20 December 2026 • [Plan made before the practice results](631_pre.md) · [Updates](../src/spend631.py) · [Primitive episodes](../src/play632.py) · [Analysis](../src/coupled633.py) · [Data provenance](624_results.md)

## What changed

A is repeated placement. B is using a lamp. We observe eight demonstrations of each. Freeze a separately trained request translator, a 96-item memory, the programs and the evidence about where to search. For each model size, keep the same early primitive checkpoint and vary the new action positions trained. Include 32 identical older positions, mix them using the same permutation and take two passes through batches of eight. Every updated arm gets 32 optimizer steps. The agent at deployment sees the six routines and the three closest examples. If the translated request invokes a supported routine, the robot executes it. Otherwise the primitive model takes over from reset. There are no retries and no access to the true task at decision time. The two possible deployments enable all four earlier routines plus either A or B.

**On the 40 incoming requests the direction reverses at both sizes.** The table reports wins after 96 new action positions. The installation changes which requests reach the primitive policy. These are development rooms, the translator and updates have a single training realization, and none of the four direct scores has a routing cost.

| Model | Available routines | No update | Practice A | Practice B | Mix |
|---|---|---:|---:|---:|---:|
| 7B | Direct only | 24 | 23 | 28 | 23 |
| 7B | Four earlier | 16 | 14 | 18 | 16 |
| 7B | Earlier and A | 17 | 12 | **18** | 16 |
| 7B | Earlier and B | 15 | **18** | 16 | 16 |
| 7B | All six | 16 | 16 | 16 | 16 |
| 1B | Direct only | 14 | 18 | 21 | 24 |
| 1B | Four earlier | 11 | 13 | 15 | 17 |
| 1B | Earlier and A | 13 | 13 | **19** | 20 |
| 1B | Earlier and B | 18 | **20** | 16 | 17 |
| 1B | All six | 20 | 20 | 20 | 20 |

[7B counts](../results/program/633/olmo7/7849973/syntax/fixed/96/outcomes.csv) · [7B effects](../results/program/633/olmo7/7849973/syntax/fixed/96/effects.csv) · [1B counts](../results/program/633/olmo1/7849958/syntax/fixed/96/outcomes.csv) · [1B effects](../results/program/633/olmo1/7849958/syntax/fixed/96/effects.csv)

Compute the A-practice minus B-practice advantage under B installation, then subtract the same advantage under A installation. The 7B primary contrast is (18 − 16 − 12 + 18)/40 or +20.0 percentage points [4.9, 32.6], with 10 favorable and two unfavorable case contrasts. At 1B it is +25.0 [4.8, 44.4] with 12 favorable and two unfavorable. Intervals are 10,000 paired percentile resamples of 23 rooms, preserving both installations and all practice choices for each game. They do not reflect optimizer or stream variance, and are unadjusted across secondary tests.

## What the interaction buys

Suppose the two installations are equally common and we know the installation before spending the practice budget. Practicing the unavailable skill maximizes the pairwise A/B comparison here. At 7B it gives 18 incoming wins on average versus 17 for always practicing B, 15 for A, 16 for a mix, 16 for leaving the agent unchanged and 14 for practicing the enabled one. Its advantage over fixed B is +2.5 points [−3.6, 8.6]. The margin over the mix is +5.0 [0.0, 11.4]. Choosing B after looking at these numbers is an optimistic fixed comparator.

Across all 120 games, the policy gives 76.5 wins for 7B versus 74.5 for a mix and 75.5 for fixed B. At 1B the policy and the mix tie at 75. Direct execution with B practice gets 91 wins at 7B and direct mixed practice gets 91 at 1B. A practical advantage remains unestablished. At 7B the proposed assignment averages 520 model calls per panel compared with 2,730 for direct B practice. All six routines without fallback require just 120 calls and yield 74 wins. Resource matching requires a success versus calls curve including direct policies with earlier termination.

For 7B, enabling A leaves 10 of the 40 incoming games to the primitive policy. Of the 30 accepted calls, 13 select the wrong routine. Enabling B leaves 17 to the primitive policy and 13 of the 23 accepted calls select the wrong routine. Among 80 earlier games the corresponding primitive exposures are two and one. Under the proposed rule earlier wins are 59 and 58 against 63 with direct B practice. At 1B earlier wins are 56 and 55 against 67 with direct mixed practice. The current router accepts many costly mistakes before the updated policy has any opportunity to act. With all procedures enabled, well-formed routing hides the primitive update by construction.

## Limits and controls

* At 24 new positions the 7B switch estimate drops to +10.0 [−8.8, 30.6] and 1B to +7.5 [−5.9, 22.2]. On all games, practicing the unavailable operation changes success relative to the mix by +0.83 points at 7B and −2.50 at 1B. See the [7B](../results/program/633/olmo7/7849973/syntax/fixed/24/effects.csv) and [1B](../results/program/633/olmo1/7849958/syntax/fixed/24/effects.csv) files.
* The 7B incoming contrast is +5 with no examples, −5 with shuffled retrieval and +10 when retrieving different procedures. At 1B the corresponding values are +7.5, +15 and +32.5. Unconstrained generation with nearby examples gives +20 at both [7B](../results/program/633/olmo7/7849973/open/fixed/96/effects.csv) and [1B](../results/program/633/olmo1/7849958/open/fixed/96/effects.csv). Changes to location lookup cannot affect the switch contrast when routes are fixed, since the identical automated episode cancels from each within-installation subtraction.
* The draws of 96 positions contain 96 unique A commands, 55 unique B commands and 96 unique mixed commands. Here uniqueness refers to trajectory plus time index. There are 117 eligible A positions and 55 B positions. Training inputs including both passes are 158,650, 140,686 and 150,568 respectively, with 1,954, 1,782 and 1,844 supervised tokens. Update times are 35.2, 33.2 and 35.1 seconds at 7B and 8.2, 7.3 and 7.7 at 1B, including logit checks and saving, excluding initialization. The short schedule uses 24 unique new positions in every arm, with 40,290, 35,152 and 38,858 inputs and 440, 424 and 436 targets. Its update times are 7.8, 7.6 and 8.4 seconds at 7B and 2.4, 2.0 and 2.1 at 1B.
* This is an action-budget experiment with a changing **opportunity to use** the weights. No task-specific effect between two identical automated deployments is expected. A credible method must decide when to invoke a routine or defer, choose an update before seeing new outcomes, justify any resource constraint and improve on the fixed alternatives. The [translator experiment](637_pre.md) tests an update whose effects can reach every game.
