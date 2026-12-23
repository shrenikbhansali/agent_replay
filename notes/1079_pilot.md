# Holding the trained map exactly fixed before replay

[Protocol](1079_pre.md) · [worker](../src/ordering1079b.py) · [analysis](../src/report1079.py) · [rerun](../results/program/1079/identity.json) CPU 7887010.

The two Mistral Small 24B fits in [1067](1067_pilot.md) yielded very different responses on C. Restarting each from its own acquisition weights, regenerating the exact schedule and rerunning the original optimizer gives the identical saved adapter file in both cases. Of 3,600 decoded calls on each fit, **zero token sequences change**. With the second acquisition all eight combinations involving C still succeed for 200 out of 200 region pairs. With the first they succeed for one. Both give every familiar image correctly. This rules out a reproducibility failure on the two actual reruns. It does not establish determinism on different hardware, optimizer implementations or training settings. The two starts also have different successful practice examples.


## Initial order effects and extension decision

[First two order changes](../results/program/1079/first.json), 7887176. Data for 22 December 2026 at 20:55 UTC. With the first start, original, reversed and rotated orders score respectively 100, 100 and 99.5% on A/B. On C they score **0.5, 99.5 and 93.5**. Reversal minus the original order gains +99.0 points [97.5, 100.0] at a familiar difference of zero. In the second start the corresponding A/B scores are 100, 99.5 and 100, and C stays at 100 for all three. A single identified case is sufficient to show the order is capable of changing a service's behavior in this way. Its frequency is unknown.

Proceed with the rest of the six different order salts on both starts. Use the option in [the design](1079_pre.md) to repeat the full comparison for Phi-4 with independent weighting. This is a deliberately selected second test, since the earlier Phi-4 I fits have 23 and 99.5% on C despite near perfect familiar performance. Also use OLMo 2 13B I for comparison. Its earlier C scores were both low. The prompts and regions are reused. Draw no conclusion about other services from these conditional intervals.


For the first history on A/C, 64.5% of the 800 individual invocations render exactly the wrong member under the original order. On reversing order the rate is **zero**, with rejection falling from 10.5% to zero and successful images rising from 21.375% to 100%. Rotating gives 0.375% other-region and 97.875% correct. B/C correct rates are 99.875, 99.875 and 100%. An unconditional axis exchange whenever the version differs would also fail B/C. For the second history both A/C and B/C are perfect across these three orders.


## Phi-4 and the independent assignment

[Phi-4](../results/program/1079/phi.json), CPU 7887626. With the first acquisition, reversing steps takes success with C from 23 to 99.5%, **+76.5 points [70.5, 82.5]**, with 100% on both familiar panels. With the second it moves C from 99.5 to 100%, as it does on A/B. This is a second selected case in another model family with a different replay method. The histories were chosen because of a disagreement already observed. They are evidence of the possibility of a large effect. [The first five Mistral orders](../results/program/1079/five.json), CPU 7887479, also show that four of the five reach at least 93.5% on C in the first history. The very low first value is an outlier there.


## All nine Mistral orders and the first three for two more agents

[Nine orders](../results/program/1079/nine.json), 7888037. The exact rerun is a repeatability control and is excluded from the distribution. Each entry requires all eight executions for one geography pair, averaged over 200 pairs. Both columns use the same questions and weights. The same six hash salts define permutations across histories.

| Order | First familiar | First C | Second familiar | Second C |
|---|---:|---:|---:|---:|
| Original | 100 | 0.5 | 100 | 100 |
| Reverse | 100 | 99.5 | 99.5 | 100 |
| Rotate | 99.5 | 93.5 | 100 | 100 |
| Mix1 | 99 | 99 | 99.5 | 99.5 |
| Mix2 | 100 | 100 | 100 | 100 |
| Mix3 | 100 | 100 | 100 | 100 |
| Mix4 | 100 | 100 | 99.5 | 99.5 |
| Mix5 | 97.5 | 97 | 100 | 100 |
| Mix6 | 100 | 100 | 100 | 99.5 |

The large failure is specific to the original order of the first history. Mean absolute pairwise differences are 0.78 familiar and 23.58 with C in that history. The second history has 0.25 on both. All six new hash permutations in **both** histories meet 97% on C. Including the originally selected failure in a distribution can make a rare event look frequent. Each schedule alone was run without looking at intermediate scores.

[Three orders](../results/program/1079/threex.json), 7888042. Under independent weighting Phi-4 has first C scores of 23, 99.5, 100 and second C scores of 99.5, 100, 99.5. OLMo 2 13B has **32.5, 86, 70.5** on C versus 98.5, 95, 95 familiar in the first history. The second has **30, 76.5, 7** on C versus 94, 94, 99 familiar. The reversal effects on C are +53.5 [46, 60.5] and +46.5 [39.5, 53.5]. The ordering is original, reverse, rotate throughout. Here even the history with the best familiar performance can be very poor with C. The planned [rate controls](1085_pre.md) use two other models.

## The six new permutations on both additional agents

[Complete distribution](../results/program/1079/nineextra.json) 7888604. These outcomes were opened following the [1087 forecast lock](1087_pilot.md). The columns below complete the preceding three-order comparison. All reruns of the original orders recovered the same exact adapter bytes and generated token sequences. Small numerical differences are possible in the separately instrumented traces of [1085](1085_pilot.md).

| Agent | Start | Panel | Mix1 | Mix2 | Mix3 | Mix4 | Mix5 | Mix6 | Mean absolute pairwise gap, all nine |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo 2 13B | 1 | A/B | 97.5 | 96 | 99 | 94 | 97 | 98 | 2.11 |
| | 1 | C | 82.5 | 42 | 62.5 | 75.5 | 43 | 97.5 | 26.89 |
| | 2 | A/B | 94.5 | 92.5 | 96 | 93 | 94.5 | 95.5 | 2.14 |
| | 2 | C | 87 | 72 | 54 | 88.5 | 92 | 28.5 | 36.47 |
| Phi-4 | 1 | A/B | 99.5 | 100 | 99 | 100 | 100 | 99.5 | 0.36 |
| | 1 | C | 100 | 99 | 96.5 | 100 | 87.5 | 60 | 25.33 |
| | 2 | A/B | 100 | 100 | 100 | 100 | 100 | 100 | 0.11 |
| | 2 | C | 100 | 97.5 | 91.5 | 100 | 65.5 | 84.5 | 11.31 |

**Phi-4's second start** is the cleanest illustration. The six additional permutations solve every familiar set of eight. On profile C, the best solves all 200 pairs and the worst solves 131. This second history appeared stable under the first three orders. The effect is not confined to the originally selected failing histories. Across all nine orders, 8 of 9 and 3 of 9 OLMo 2 fits exceed or equal 95 on the familiar test, versus all nine on both Phi-4 starts. This does not estimate the same statistic for any unselected model family.
