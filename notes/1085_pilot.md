# A learning-rate control for order sensitivity

[Design](1085_pre.md) · [worker](../src/trace1085.py) · [audit](../src/report1085.py). The two agents and the first of their acquisition histories are **selected** examples of large effects in [1079](1079_pilot.md). Mistral uses ordinary replay, Phi-4 uses independent weighting. The learning rate is constant at the arithmetic mean of the original sequence in both new arms. All repeated batches have the same membership, initial parameters, per-batch step sizes and number of optimizer updates within this comparison. Forward and reverse refer to whole batches. All numbers require eight correct maps per geography pair.

| Agent | C, original schedule forward | C, constant forward | C, constant reverse | Reverse minus forward at constant rate | A/B for all three |
|---|---:|---:|---:|---:|---:|
| [Phi-4](../results/program/1085/constant.json) 7888130 | 23 | 79.5 | 100 | +20.5 [15.0, 26.5] | 100 |
| [Mistral Small](../results/program/1085/msconstant.json) 7888214 | 0.5 | 19 | 100 | +81.0 [75.5, 86.5] | 100 |

**Order matters even at equal nominal rates per batch.** This holds for each of these selected fits, with intervals conditional on them. Any mechanistic account must allow sequential gradient evaluation and optimizer state. A/B remained at ceiling. The loss in both constant-rate forward arms arises entirely on A/C. Those clients use the same order under different versions. B/C, whose order differs under the same version, stays at 100. On individual A/C calls the exact opposite region appears in 6.00% and 27.88% respectively. Both are zero after reversal.

## What the traces show

The [first recorded path](../results/program/1085/start.json) 7888069 and both comparisons above verify that the read-only scores leave the original saved adapter bytes and all final output tokens identical. The Mistral reverse arm at the original schedule also exactly reproduces its earlier run. These checks are needed to interpret the paths.

The same 8 Dual areas in one world are each shown under AC and CA. The mean correct minus alternative sequence log likelihood starts at +9.9 nats for Mistral. With the original schedule the forward run is at +1.2 by step 8, −7.0 at step 16 and −6.4 at step 64. With that schedule in reverse **batch** order it is +15.5, +15.8 and +18.9 at the same three steps. The first differing logit gap ends at −8.5 and +17.3. With constant rates the full likelihood gaps end at +0.5 and +17.6. Phi-4 shows that the mean alone can mislead. At constant rates the gaps are +5.9 and +7.1 at the end, although the all-eight results still differ substantially. These are paired choices between two supplied continuations. They cannot estimate free generation accuracy or the failure rate of random schedules.

## Complete six conditions for each agent

[Joint check](../results/program/1085/main.json) 7888512. Mean all-eight C over the two selected agents is 11.75 under Original, 99.25 under Back, 99.75 under Yoked, 99.75 under Rise, 49.25 under Even and 100 under EvenBack. A/B stays at 100 except for 99.75 under Yoked. Yoked minus Original is +88.00 [85.00, 91.00] at the same learning rate for every specific batch, with temporal order of rates reversed. Back minus Rise, with each batch now getting its alternate rate, is −0.50 [−1.50, 0.50]. Constant-rate reversal gives +50.75 [47.00, 54.50]. Order can be decisive for one assignment of rates and have negligible effect under another.

**Reproducibility qualification.** In the traced Phi-4 reverse run the saved weights differ from the earlier untraced reverse fit and one of 3,600 output sequences changes. The changed action is in the C panel, moving all-eight from 99.5 to 99%. Keep the traced figure when analyzing this experiment. Its initial scores agree with the other five arms. This rules out an assertion that every instrumented run retraces an identical sequence of weights. The two Mistral repeats and the Phi-4 forward repeat are exact.
