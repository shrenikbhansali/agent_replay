# When good retrieval during replay creates dependence on memory

20 December 2026, 22:00 UTC · [Prespecified intervention](759_pre.md) · [Assignment](../src/branch759.py) · [Checkpoint copies](../src/fork760.py) · [Scoring](../src/evidence761.py)

**The same agent can end up equally good with memory and very different without it.** We copy the exact pre-update state at each of three boundaries in STE. For the new skills, the two agents practice with the same two demonstrations from the same retriever. During replay of earlier skills, one receives the nearest two demonstrations (R). In the other, we reassign intact blocks among the eight earlier requests in each batch (J). Both get exactly the same demonstration texts, questions and target calls per batch. After the update we ask the same questions twice, once directly and once with the same two nearest demonstrations. Neither agent sees a tool list in this experiment.

## Primary contrast on earlier skills

| Model | Rehearsal | No retrieval | Retrieval on | Retrieval benefit |
|---|---|---:|---:|---:|
| 7B | Nearest (R) | 26.86 | 51.16 | 24.30 |
| 7B | Reassigned on earlier examples (J) | 54.19 | 51.75 | −2.45 |
| 7B | One exposure each with and without demonstrations (B) | 52.35 | 54.06 | 1.71 |
| 1B | Nearest (R) | 26.05 | 44.15 | 18.10 |
| 1B | Reassigned on earlier examples (J) | 46.39 | 48.59 | 2.20 |
| 1B | One exposure each (B) | 41.36 | 45.45 | 4.09 |

The increase in retrieval benefit caused by nearest versus reassigned replay is **26.75 points** at 7B [16.05, 38.66] and **15.90** at 1B [8.22, 23.96]. At 7B the change in unaided accuracy is −27.33 [−39.66, −15.77] and the change with retrieval is −0.59 [−4.50, 3.37]. No equivalence margin was specified. The small observed difference with retrieval does not establish statistical equivalence.

The same intervention on earlier practice changes retrieval benefit on *incoming* requests by only 3.19 points [−1.84, 9.23] at 7B. The difference between these effects on earlier and incoming skills is 23.55 [10.66, 36.88]. The 1B difference is 10.96 [2.53, 19.66]. At 7B the earlier unaided disadvantage is present at all three boundaries, with gaps of 34.90, 20.75 and 26.35 points. This comparison holds new practice fixed, which helps localize the consequence of changing earlier rehearsal.

### Beyond copying

Of 1,184 assessments of earlier skills, 230 require a nonempty typed call absent from teaching up to that release. Repetitions of the same question are included when the task remains available. At 7B unaided accuracy on this subset is 8.60% under R versus 30.05% under J. With memory it is 24.28% versus 26.78%. At 1B the corresponding pairs are 9.01% versus 17.46% and 15.98% versus 20.67%. These are descriptive figures. Familiar method names and individual arguments may still recur.

## What the intervention changes

All 1,824 earlier demonstration blocks change recipients. On the earlier training presentations, one of the two examples shows the target method 1,216 times with nearest retrieval and 43 under reassignment. Exact targets occur in 576 versus 14 blocks. All 1,824 incoming presentations in R and J retain the same blocks, with the correct method 1,338 times and the complete call 606 times. These are real calls. Reassignment changes topical relevance, method and argument overlap and the chance of copying. This experiment does not isolate which signal matters most.

The 7B R and J practice inputs both total 618,506 tokens over the three independent updates. Targets total 58,038. The padded counts are 803,148 and 793,160. Different padding remains a small compute difference. B uses 470,707 input tokens and 780,390 padded positions. **B is an essential practical control.** At 7B on earlier skills, it trails J by 1.84 points unaided and leads by 2.31 with memory. Reassignment has not established a general advantage over simple mixed practice.

## Audit trail

The same checkpoint is copied independently for each branch at each release. Every B repeat reproduces the three original adapter files byte for byte at both sizes. On the final 1,600 prompt repeats all token digests match, 1,573 responses at 7B and 1,553 at 1B match exactly in text, and 6 and 7 respectively change correctness. The earlier readout also generated two extra views, which changes batching. We use the new common readout for every post-update branch. The rare generation differences are a reason to be cautious about small effects.

We average requests within API, APIs within release and releases equally. Intervals resample APIs within introduction cohorts 10,000 times, keeping histories and repeated requests paired. We have one initialization and one sequence of APIs. All questions are training-source development cases. The comparison measures the behavioral influence of a training procedure on access to skills. It cannot distinguish a missing skill from an execution failure when an expected prompt is missing.

[7B partial comparison](../results/program/761/olmo7/w/effects.csv) · [7B release means](../results/program/761/olmo7/w/stage.csv) · [1B partial comparison](../results/program/761/olmo1/a/effects.csv) · [1B release means](../results/program/761/olmo1/a/stage.csv) · [Practice inputs](../results/program/761/olmo7/w/fees.csv).
