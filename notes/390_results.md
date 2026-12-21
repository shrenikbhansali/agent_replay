# The better weight update depends on what the agent does with its calls

[Discovery](380_results.md) · [Prespecified repeats](390_sampling_pre.md) · [Aggregator](../src/pool390.py) · [Paired effects at 7B](../results/skills/spider/learn348/refresh363/reps373/sample390/repeats_7/fresh.csv) · [1B](../results/skills/spider/learn348/refresh363/reps373/sample390/repeats_1/fresh.csv) · [Next scale](413_scale_pre.md)

**The 7B effect changes by 5.63 points on the actual submitted answers.** The agent learned from 2,271 approved programs. It trained either on a question and the typed schema alone (D training) or with three historical demonstrations (M training). The output sequences and the ordering of examples are the same. All three calls of the eventual agent share that agent's updated weights. Each agent learns its own answer selection rule from the same old commitments on a 1,436-question probe. The two operations are changes to the training inputs and to the program that spends three calls at deployment.

1. **Different prompts, DMX.** One greedy answer with D, one with the three similar examples in M, one with three random examples X. D, M and X share the same typed schema. Every memory example comes from another database and has a different normalized question.
2. **Repeated retrieval, MCE.** Keep exactly the greedy M answer that appeared in DMX. Use the remaining two calls to draw answers from the same M prompt at temperature 0.7. No top-p or top-k truncation. This includes one greedy call and two draws. It is a fixed policy for spending these three calls.

The same approved archive also supplies the exemplars used by M and X at deployment. The demonstration IDs themselves never change when the weights change. A new evaluation on a different stream or task family is needed to learn whether the response is specific to this archive. These experiments use the same 1,244 development questions on 28 databases. D, M and X differ in input length. Extra training context and generation time are material.

### All paired runs

Entries are M training minus D training in percentage points. One measures a uniformly selected call, reach measures success of at least one call, and submitted uses the selection rule. The last column is the submitted effect under different prompts minus the submitted effect under repeated retrieval. The two 3731 rows motivated the additional repetitions. The other rows use fresh optimization and sampling draws.

| Size | Seed | One DMX | One MCE | Reach DMX | Reach MCE | Submitted DMX | Submitted MCE | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1B | 3731 | 2.55 | 7.10 | −2.49 | 7.56 | −1.53 | 5.55 | −7.07 |
| 1B | 3732 | 1.34 | 4.26 | −3.30 | 3.70 | −1.93 | 2.25 | −4.18 |
| 1B | 3733 | 2.01 | 4.88 | −1.29 | 6.11 | −1.13 | 5.14 | −6.27 |
| 7B | 3731 | 2.20 | 1.05 | −2.81 | 3.70 | −1.61 | 2.81 | −4.42 |
| 7B | 3732 | 1.13 | 1.42 | −3.70 | 4.18 | −2.57 | 3.05 | −5.63 |
| 7B | 3733 | 2.04 | 1.39 | −3.05 | 4.74 | −1.45 | 4.18 | −5.63 |

Mean paired effects over the two new draws per question before drawing 10,000 paired bootstrap samples of databases. Each question contributes equally to the mean. Intervals describe variation between sampled databases conditional on these policies, draws and this development set. There are few independent clusters, the data were used repeatedly and the seeds do not make new independent evaluation questions.

| Quantity in points | 1B | 7B |
|---|---:|---:|
| One, different prompts | +1.67 [0.36, 3.27] | +1.58 [0.20, 2.94] |
| One, repeated retrieval | +4.57 [3.07, 6.52] | +1.41 [−0.64, 3.33] |
| Reach, different prompts | −2.29 [−4.23, −0.10] | −3.38 [−5.25, −1.37] |
| Reach, repeated retrieval | +4.90 [2.60, 7.87] | +4.46 [2.21, 6.67] |
| **Interaction in reach** | **−7.19 [−9.63, −5.11]** | **−7.84 [−10.11, −5.81]** |
| Submitted, different prompts | −1.53 [−3.10, 0.19] | −2.01 [−4.00, −0.07] |
| Submitted, repeated retrieval | +3.70 [1.51, 6.45] | +3.62 [1.23, 5.93] |
| **Interaction in submissions** | **−5.23 [−7.28, −3.25]** | **−5.63 [−7.48, −3.93]** |

Joint 95% sensitivity with 100,000 shared sign multipliers over the two interactions and two component reach effects gives [−10.41, −5.26] and [−7.74, −3.52] for the two 7B interactions, [−9.89, −4.50] and [−7.66, −2.79] at 1B. The component reach effects at 7B have opposite signs even under those bands. At 1B the band for DMX reach extends to +0.15. Removing one database at a time leaves the submitted interaction between −5.97 and −5.04 at 7B and between −5.71 and −4.90 at 1B. [7B sensitivity](../results/skills/spider/learn348/refresh363/reps373/sample390/repeats_7/simultaneous.csv) · [1B](../results/skills/spider/learn348/refresh363/reps373/sample390/repeats_1/simultaneous.csv)

### What accounts for this?

For each request, the count of correct attempts equals an indicator of any success plus the count of redundant correct attempts. Submissions equal the any-success indicator less the opportunities the selector misses. At 7B both procedures show a similar change to the average attempt. On each hundred requests M training increases the number of correct attempts by 4.74 with DMX and about 4.22 with MCE. Redundant successes increase by **8.12** with DMX and **decrease by 0.24** with MCE. Hence the −7.84 difference in reach effects. DMX misses 1.37 fewer reachable answers, while MCE misses 0.84 more. This reduces the difference to −5.63 after selection.

At 1B both increase redundant successes, by 7.32 and 8.80. The average attempt responds much more to the new training inputs under MCE. Most of the difference in coverage now comes from the number of successful attempts. Even with the same empirical preference reversal at both sizes, the arithmetic contributions are different. The accounting identity does not establish why the logits changed.

### Absolute rates and cost

A/B are samples from D, C/E are samples from M. G is a direct schema with types omitted. Entries are submitted percentages over the two new runs. Input tokens are totals for the three calls per question, rounded. Output tokens also vary, especially at 1B. The complete distributions and calls are in the frozen records.

| Calls | 1B D | 1B M | 7B D | 7B M | Input tokens | Output tokens 7B D / M |
|---|---:|---:|---:|---:|---:|---:|
| D M X | 38.38 | 36.86 | 55.59 | 53.58 | 941 | 93 / 93 |
| D M G | 40.47 | 38.79 | 54.98 | 55.06 | 705 | 91 / 93 |
| D A B | 37.58 | 34.69 | 53.09 | 52.37 | 626 | 94 / 100 |
| M C E | 33.76 | 37.46 | 50.96 | 54.58 | 1,075 | 92 / 93 |
| D C E | 37.18 | 37.26 | 54.82 | 54.06 | 925 | 93 / 95 |
| M A B | 38.42 | 37.22 | 55.47 | 54.62 | 775 | 93 / 98 |
| D M A | 39.07 | 36.90 | 55.23 | 54.38 | 775 | 93 / 96 |
| D M C | 37.74 | 37.26 | 54.30 | 54.34 | 925 | 92 / 94 |

[7B results](../results/skills/spider/learn348/refresh363/reps373/sample390/repeats_7/scores.csv) · [1B results](../results/skills/spider/learn348/refresh363/reps373/sample390/repeats_1/scores.csv). The pairs are credible alternatives. The best absolute rates in this small grid come from direct training at both sizes. It would be misleading to advertise the MCE improvement over its matched baseline as a win over the best system. Replacing random X by G in the different prompts comparison reduces the 7B submitted interaction to −3.54 [−5.42, −1.94]. Comparing DMX to repeated D gives a reach interaction of −3.74 [−5.61, −1.86] at 7B and +1.13 [−0.54, 3.01] at 1B. Thus it matters what the repeated prompt contains.

**Claim to test next.** A change to the examples seen during a weight update can look favorable under several single-call tests and still change sign when scored as part of a particular multi-call agent. This makes component-level ranking an unreliable rule for accepting updates. Is that effect predictable from the agent's earlier feedback? Can the agent choose an inference program jointly with a weight update without observing the unsubmitted outcomes? Sampling and prompt identity both change between DMX and MCE, motivating a test that varies them separately.

