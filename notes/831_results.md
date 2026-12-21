# When should the learner spend a limited number of reads?

21 December 2026, 01:32 UTC · [Assumptions](831_pre.md) · [Full-index results](809_results.md) · [Implementation](../src/outage831.py) · [Checks](../logs/ed-out831-7857758.log)

**If examples can be consulted for half the questions, giving priority to requests before a weight update helps a mixed learner on this stream.** At 7B this is worth 5.56 points [4.35, 6.77] over uniformly random access. It does not require a task label, a second adapter or the outcomes of stored requests. This is a scheduling rule derived after seeing the component results, on a balanced stream where the phase of each request is public.

| E5 mixed learner | 7B exact calls | 1B exact calls |
|---|---:|---:|
| Spend all reads before weight updates | 55.64 | 48.95 |
| Uniform random half, expectation | 50.08 | 44.15 |
| Spend all reads after updates | 44.52 | 39.36 |
| Always show examples, twice the reads | 56.68 | 52.69 |
| E5 specialist with unlimited reads | 58.90 | 57.17 |

At 7B each of the three half-budget policies uses the same 130.21 input tokens per request in expectation. Total language-model costs including generation are 145.82, 145.74 and 145.66. All read the same bank of at most 100 records. The same request is assessed before and after learning on the same installed index. Hence moving its read to the other phase cannot change its input-token bill. The policy only needs the phase, and does not need to remember the earlier request. Actual traffic may differ in size or composition across phases. No claim follows about optimal scheduling on such traffic.

The [7B comparison](../results/program/831/olmo7/effects.csv) against practicing with lexical examples but still prioritizing E5 reads before updates is +0.54 [−0.64, 1.69]. Against always acting unaided after direct-only practice it is +9.42 [6.68, 12.15]. The [1B advantage](../results/program/831/olmo1/effects.csv) over randomly spreading the reads is +4.79 [3.49, 6.07]. The 346 request and release pairs requiring new, nonempty calls score 33.33, 29.65 and 25.98% for the three schedules at 7B and 26.12, 23.42 and 20.72% at 1B. These subgroup means weight represented APIs within releases.

## If availability is outside the agent's control

A different question is how a single policy performs if it must answer directly whenever retrieval fails. Assume a request-independent availability probability, also independent of the phase. At 7B the always-assisted specialist trails the mixed history by 40.98 points in the absence of assistance and leads by 2.22 when it is available. Equating the two lines gives a [crossing](../results/program/831/olmo7/crossings.csv) at **94.86% availability**. Of 10,000 shared API bootstrap samples, 9,857 exhibit a crossing in this direction, with a central 95% range of 90.19–98.99% conditional on crossing. At [1B](../results/program/831/olmo1/crossings.csv) the estimate is 88.38%, with 10,000 crossings and a range of 80.68–94.73%. Those are sensitivity calculations for one release sequence and policy pair. They are not estimates of production reliability. Removing demonstrations from an index allows other examples to take their place. The independent availability model does not describe that process.

