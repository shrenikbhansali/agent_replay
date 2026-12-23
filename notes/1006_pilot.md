# Stale names and stale values are separate problems

22 December 2026, 14:08 UTC. [Construction](1005_pre.md) · [protocol](1006_pre.md) · [checked OLMo 3 7B and Granite 3.3 8B comparison](../results/program/1006/two.json), CPU 7881185. Development analysis on the existing 700 MultiWOZ conversations from [981](981_pre.md). Both the names in an earlier state and the currently requested output stay in the original registry throughout this comparison. No translation is needed.

## Intervention

Suppose the customer has already specified the departure city and now requests tickets for two. Add an earlier party size to the same state. Can a model keep the unmentioned departure city while replacing the previous passenger count? Each practice example is a verified success. Pair it with another from the same service on which the user requested a different value of the same role. Match puts each current party size in its own earlier state. Cross exchanges the two inserted values. The user statements and the two accepted answers are identical across rules. We check equal weighted input token histograms **per pair**, identical physical rows, step grouping, padding and equal target credit **per item**. The relevant earlier state changes for each individual request. Both rows are processed for each success, one gets credit.

There are 198 selected OLMo 3 edits and 224 Granite edits after the single historical attempts. All identified using previous states, conversations and the successful outputs themselves. Original replays the same edits without injecting any new earlier fact. B is the unchanged agent.

## Results

Of the 700 development conversations, 420 admit a test with a literal current addition, a silent retained slot, and two suitable alternate values in the disjoint teaching set. X inserts an earlier value conflicting with that requested in the real utterance. S inserts a matching one. O retains the original input without insertion. Pass X or S only if the complete update succeeds under both possible unspoken values **and** both first and last positions for the added field. O requires both values in the original order. Separate from these controlled cases, the last columns use only unmodified records.

| Update | X, n=420 | S | O | Explicit field on X | Hidden field on X | Original 700 | Genuine overwrites 53 | Literal overwrites 34 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 45.00 | 46.67 | 67.14 | 76.31 | 90.71 | 63.43 | 56.60 | 67.65 |
| Original | 60.71 | 72.02 | 80.00 | 77.62 | 96.07 | 70.86 | 58.49 | 76.47 |
| Match | 60.95 | 77.50 | 75.12 | 77.98 | 96.19 | 63.57 | 58.49 | 77.94 |
| Cross | 74.05 | 73.93 | 73.57 | 94.64 | 96.55 | 66.21 | 64.15 | 76.47 |

* Cross improves X over Match by **13.10 points [10.12, 16.07]**, with individual effects +15.71 and +10.48. Explicit-field accuracy changes +16.67 [13.93, 19.52], hidden-field accuracy +0.36 [−1.19, 1.90]. Across individual decisions, emitting the inserted stale value at that field with the right method drops by 11.55 points. X minus S changes +16.67 [13.45, 19.88]. S itself falls 3.57 points.
* Cross also beats Original on X by +13.33 [10.24, 16.55]. The cost is a **loss of 4.64 points [−6.57, −2.71]** on all unaltered cases. The changed-state selection is highly nonrandom, and both modified practice policies always show a prior with an extra field. This creates a different task distribution.
* On genuine overwrites, the difference to Original is +5.66 [0.00, 12.26]. On the 34 literal overwrites it is exactly zero [−5.88, 5.88]. This is a small and important limitation. Literal current information sometimes conflicts with implications in other turns. A constructed conflict is not evidence of natural frequency or of improved task completion.
* Intervals use 10,000 whole-dialogue resamples with both agents retained together. The 420 and 700 panels overlap. The controlled edits are hypothetical. There is no claim about the availability of the modified journey or booking.

## Next test

[1008](1008_pre.md) independently changes the earlier vocabulary and its factual agreement with the latest user message. In Joint, both forms of conflict occur together or neither does. In Separate, only one occurs at a time. This holds the complete earlier state and target marginals fixed **per request**, asking whether experience with each conflict alone transfers to both at once.
