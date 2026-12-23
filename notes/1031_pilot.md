# The old action can still be a valid choice

22 December, development. [Design](1031_pre.md) · [scores](../results/program/1031/twopair.json), CPU 7882656. Same 730 conversation turns, one OLMo 3 7B and one Granite 8B history. The correct decision is now a single session-specific action handle drawn from the same 23 valid handles for every menu. A deterministic derangement makes every old letter wrong when the assignments conflict. There is no persistent handle dictionary. I and T were previously trained on the normal full-call task only. The agents were **explicitly warned** that codes may differ.

| Fit | X | C | Omit examples F | All four | Picks old handle on X |
|---|---:|---:|---:|---:|---:|
| Acquired B | 68.22 | 90.31 | 86.20 | 52.26 | 19.83 |
| Recorded T | 81.54 | 92.36 | 87.88 | 70.48 | 8.39 |
| Independent I | 86.23 | 90.79 | 88.46 | 75.96 | 3.80 |

The full-call I strategy transfers to X by +4.69 points [3.46, 5.96], with +6.99 and +2.40 across fits. C −1.58, F +0.58. The excess of correct calls tracks a reduction of 4.59 points in choosing exactly the obsolete handle. The mean legal mass on X is above 99% in all three cases. All action decisions are forced among those choices. This test ignores argument generation and any option to decline.

The pre-specified breakdown by retrieved content helps localize the change. X rises by 17.02 points [13.52, 20.69] on 163 requests where **both** examples show the correct operation. The individual changes are +22.39 and +11.66. Here the old letter falls by 17.18. The gain is +1.82 for one example and −0.45 for neither. More repetitions coincide with a different distribution of tasks, so this does not by itself establish a causal repetition effect. Directly intervene on the number and identity of examples. Even on the doubly shown cases, I on X is 81.44 below 90.64 with no examples. The benefit of examples is conditional on their relevance and reliability.

On 733 separate practice requests under this letter interface B approves 2,337 and 2,498 of 2,932 choices on the respective two histories. Exact matching-source shares exceed independence at the same margins by 4.64 and 7.71 points. Using the legal conditional probability of a correct action as expected acceptance gives 7.38 and 8.07 points. [1032](1032_pre.md) trains on these logs. Paired intervals over dialogues are conditional on the fixed fits.
