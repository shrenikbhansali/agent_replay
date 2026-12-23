# Can an agent learn a shortcut from the order of words alone?

[Plan](1100_pre.md) · [training](../src/orientation1100.py) · [analysis](../src/report1100.py) · [one model](../results/program/1100/one.json) 7890659 · [two](../results/program/1100/two.json) 7890829. Development. On 128 edits, all four conventions and every semantic conversion receive identical weight. Only the pair of directions in which earlier and current documents discuss channel positions changes. Either direction tells the reader exactly the same thing. The score for following mention order is the probability of producing the answer consistent with comparing the two orderings of words, regardless of their stated indices. On half the cells this is the exact opposite color. We measure agreement with that behavior, without inferring a unique internal algorithm. The documents are authored interventions. They represent the same approved calls but are newly phrased.

| Training | Follow order | Individual correct | All 32 | Follow order, new text | Individual correct, new text | All 32, new text |
|---|---:|---:|---:|---:|---:|---:|
| Same | 77.17 | 72.75 | 0 | 74.00 | 72.48 | 0 |
| Different | 42.91 | 92.87 | 26.88 | 59.74 | 86.32 | 9.17 |
| Mix | 50.04 | 99.96 | 98.75 | 54.87 | 94.25 | 55.62 |

The first two learners are Granite 8B and Phi-4. The Same minus Different difference is **+34.26 [33.77, 34.77]** points in agreement with the shortcut on familiar descriptions and +14.26 [13.68, 14.82] under six alternative wordings. On the familiar language over 99.9% are valid. Mix solves all 32 on 100% and 97.5% of the cases per family. On the six new forms those scores are 17.92% and 93.33%. The primary comparison requires five learners, and the 40 pairs used for the intervals reflect variation in colors and edits, holding document templates fixed. There are only two practiced and six new families. No statement about a population of future authors follows.

## All five students

[Primary](../results/program/1100/primary.json), 7891360. Every semantic conversion and the weight of each document are identical per edit and convention pair. Same and Different vary which equivalent earlier and current descriptions occur together. The call is graded by the resulting pixels and size. For a fixed color and one family of descriptions, a joint success requires both colors, all four semantic conventions, and all four orders of mention, 32 executions.

| Training | Follow order | Individual correct | All 32 | Follow order, new text | Individual correct, new text | All 32, new text | All 192 new |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same | 74.78 | 75.12 | 2.00 | 73.16 | 75.22 | 1.17 | 0 |
| Different | 40.72 | 90.70 | 50.50 | 52.53 | 86.37 | 30.33 | 5.5 |
| Mix | 50.02 | 99.98 | 99.25 | 53.85 | 94.42 | 51.75 | 14.5 |

Same minus Different is **+34.06 [33.73, 34.41]** points on the familiar mention-order score. Every model is positive, +41.41, +27.11, +30.51, +65.12 and +6.17, in the order Granite, Phi-4, OLMo 2 13B and 7B, and OLMo 3.1 32B. Both are 100% valid. Same reaches 99.95 on descriptions with identical direction and 50.30 on those with opposite directions. Different gives 81.42 and 99.98 instead. On six unfamiliar families the corresponding contrast in following the order is **+20.63 [20.22, 21.05]**. It ranges from +19.56 to +21.22 over the six. Copying or reversing always would score 50% agreement with mention order over the balanced cells. There are nevertheless many outcomes outside that rule.

Mix gains 73.00 [71.00, 74.63] points over the mean of these endpoints on familiar all-32 and 36.00 [34.17, 37.92] on the six other forms. Requiring all six for the same pair is harder and leaves 14.5% successful, against 98.5% across both familiar descriptions. The prespecified positive effects are present. Novel wording and individual students remain critical limitations. These observations concern language variants of one synthetic color operation.
