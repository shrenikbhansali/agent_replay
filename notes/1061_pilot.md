# Credit for a successful retry changes the next failure

Development. [Design](1061_pre.md) · [Worker](../src/recover1061.py) · [Paired estimates](../src/report1061.py) · [OLMo 3 7B](../results/program/1061/o37.json) CPU 7884999 · [With Granite 8B](../results/program/1061/two.json) CPU 7885144.

## The same 305 records after four reliable waves

In a retrospective fixed comparison, an agent trained by ordinary replay suddenly gets two demonstrations written in a version incompatible with the current menu. On a signature error, offer a second attempt without demonstrations. No correctness label enters that gate. Reuse just the corresponding original and fallback generations from the [1053 readouts](1053_pilot.md). This is a simulation of a retry policy at a frozen checkpoint. Direct success is 19.18%, retries are needed on 75.08% of requests, and 50.00% of all decisions are rescued by the retry. The resulting 69.18% final success takes 2,020 tokens on average. Legal incorrect answers survive on 20.16% of all decisions.

Train on those successful token sequences, 189 for OLMo 3 and 233 for Granite. Of these, 139 and 166, respectively, are successful retries. The Actual policy credits the final prompt which elicited the answer. Original credits the prompt which required its use, with those misleading examples still present. Both process the same two rows at each approval and give each approved answer the same total weight. Both give credit to the same prompt when the first attempt was correct.

| On 730 later development requests | Actual | Original | Original minus Actual, pp |
|---|---:|---:|---:|
| Direct X | 41.16 | 56.03 | +14.86 [12.16, 17.52] |
| Matching C | 73.42 | 66.99 | −6.44 |
| Menu only F | 60.00 | 49.04 | −10.96 [−12.93, −9.03] |
| Original D | 49.79 | 36.58 | −13.22 [−15.48, −10.96] |
| X, C, D all correct | 26.51 | 25.00 | −1.51 [−3.86, 0.81] |
| X after retry | 63.63 | 58.49 | −5.14 [−7.03, −3.25] |
| X after field translation | 68.97 | 59.11 | −9.86 [−12.54, −7.24] |

Both fits gain on direct X (+20.00 and +9.73). The increase in valid proposals is 29.59 points, about twice the increase in correct ones. The gate consequently has fewer opportunities to catch a wrong action, and the fallback itself becomes less reliable. A lesson that improves the first call can make the deployed system worse. Outcomes after translation provide additional evidence of a content cost. The fixed comparison isolates the assignment of supervision. It does not describe the effect of changing later feedback in the five-subgroup stream.

## Let the feedback change with the learner

[Two five-group streams](../results/program/1061/live.json), CPU 7885398. Both use the same checkpoint from ordinary replay and retry invalid proposals with no demonstrations. The 67 first proposals from group one control the initial experience. For groups two to five (238 subsequent requests in 104 dialogues), the same feedback rule now sees the particular actions and errors of each branch. All intervals use dialogue clusters and condition on these two fits and their realized learning paths.

| Outcome | Actual | Original | Difference [95% interval] |
|---|---:|---:|---:|
| First correct, % | 51.26 | 75.63 | **+24.37 [19.66, 29.07]** |
| Final correct, % | 77.10 | 79.20 | +2.10 [−1.10, 5.15] |
| Legal first mistake, % | 8.40 | 14.92 | +6.51 [3.54, 9.66] |
| Legal final mistake, % | 19.33 | 17.02 | −2.31 [−4.83, 0.21] |
| Retries per 100 | 40.34 | 9.45 | −30.88 [−35.93, −25.83] |
| Inference tokens per request | 1,669.48 | 1,375.86 | −293.63 [−340.89, −247.03] |

Training on the returned answer in the **original difficult context** raised first-attempt success by +31.09 and +17.65 for OLMo 3 and Granite. The mean differences across groups 1 through 5 are 0, +37.70, +23.13, +25.00 and +11.21. Retrying largely closes the gap. On the later 730-turn v2/v3 transfer probe, direct X rises from 51.58 to 58.97 (+7.40 [5.12, 9.59]), X after a retry 60.21 → 61.10, C 66.64 → 69.86, D 18.36 → 41.64, F 45.21 → 52.74 and simultaneous X/C/D 10.68 → 29.79. Unlike the fixed comparison, the number of training examples and the errors that lead to them can change. Comparing the fixed and sequential results does not separately isolate how much each factor contributes. These streams use recorded dialogue context and online decisions, with the same supplied correctness feedback for taking a gradient step. The observable serving-time retry trigger only tests whether an operation is legal.

## The choice of policy

[All five streams](../results/program/1061/stream.json), CPU 7885816. The 238 requests after the first update yield 51.47% direct success, 10.29% legal mistakes and 1,291 tokens per request under ordinary learning. Removing examples from the start and crediting those reduced prompts yields 73.74%, 21.22% legal mistakes and 950 tokens. Crediting the original prompt after filtering yields 65.97%, 19.54% legal mistakes and 950 tokens. Retrying after a failed legality check and crediting the original prompt gives 79.20%, 17.02% legal mistakes and 1,376 tokens. The latter policy adds 27.73 points of success and 6.72 of legal mistakes versus ordinary direct learning. A system that treats extra silent errors as especially costly may rank these differently. These estimates include the consequences of changed feedback and later practice. For all 305 requests including the first group, corresponding success is 44.26, 71.80, 65.74 and 76.23.
