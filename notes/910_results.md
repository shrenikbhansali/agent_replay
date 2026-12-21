# Learning from a successful action changes where it works

21 December 2026 · [Study design](879_pre.md) · [7B complete tables](910_7b.md) · [1B replication](910_1b.md) · [Analysis code](../src/report910.py)

**Conclusion.** The way an agent replays successful actions can sustain a dependence on the display that elicited them. Changing which aids are paired when practicing those very same actions weakens the dependence, with a benefit to success when the pairing changes. Our evidence supports persistence. It contradicts the stronger idea that success filtering inevitably amplifies dependence over time.

## The causal comparison

For each of seven parent histories at each scale we asked the agent to try 368 fresh training-source requests in each of four displays. An exact-call verifier returned one bit per proposal. Each approved proposal contributed one unit of training credit. There was no replacement from an answer key. For every rule we evaluated the same four training inputs and the same accepted targets in the same batches. All branches started from the same weights within a history.

In the primary contrast at 7B we restricted attention to the six earlier unbalanced histories and 32 tools with an assigned partner among those with enough fresh data. The learner did not see the assignment. We measured success separately under combinations familiar from the original rehearsal and under the two other combinations. Each tool contributed ten assessment questions in each display.

| Replay of the same successful calls | Familiar | Conflicting | Difference | Mean over all 46 tools | Mean of per-fit worst displays |
|---|---:|---:|---:|---:|---:|
| Original weights | 52.76 | 43.26 | 9.51 | 50.76 | 45.11 |
| Replay the successful displays (T) | 54.95 | 48.57 | 6.38 | 52.50 | 48.08 |
| Pair the two aids independently within each request (I) | 54.40 | 52.71 | 1.69 | 54.00 | 51.52 |
| Also preserve every batch's display totals (C) | 54.56 | 52.63 | 1.93 | 53.93 | 51.27 |
| Equal credit on all displays (U) | 54.61 | 54.11 | 0.49 | 54.69 | 52.21 |

* **What follows from the intervention.** The prespecified first-wave T minus I difference in gaps is **4.69 points [2.45, 7.32]**. The three assignment blocks give 5.31, 4.22 and 4.53. Under I the conflicting-display score is 4.14 points higher [1.46, 7.16], with a −0.55 [−2.50, 0.99] change on familiar displays. Even C reduces the gap by 4.45 [2.11, 7.14]. At 1B the corresponding T minus I estimate is 7.29 [3.98, 10.86].
* **How little changed in rehearsal.** I reassigns only 5.70% of credit across all 46 APIs. Just 3.15% of total credit moves onto a failed display. The remaining reassignment is between successful displays. Among the 32 paired tools, display combinations matching the initial association receive 55.11% of T, 48.74% of I and 50.84% of C. C can move a different amount from I because it puts some mass on other records to satisfy four aggregate constraints. See the [two counts that determine T versus I](903_pre.md).
* **What is falsified.** Even T lowers the gap relative to its parent by 3.12 points [1.17, 5.34] at 7B and 2.11 [0.26, 4.09] at 1B. T also improves performance under the initially conflicting displays. The signed gap under T is still 5.34 points at 7B after two waves versus 1.09 under I. The second wave allows each method to collect its own new approvals, so that comparison includes changes in opportunity.

## The gain depends on the definition of success

On the same 460 new questions, with the same original six learners, U achieves the highest mean after two waves. It beats T by 2.19 [0.05, 4.29] points at 7B and 3.61 [1.32, 6.06] at 1B. U is close to H, which targets the displays where an otherwise correct agent failed. At 7B the advantage over H is +0.56 [−1.30, 2.65] and at 1B +1.27 [−0.44, 3.30]. It would be premature to claim a best algorithm. The gain over T for the balanced parent at 7B is only 0.71 [−1.36, 2.61] points.

| After two waves of equal credit | 7B original | 7B updated | 7B change with paired interval | 1B original | 1B updated | 1B change with paired interval |
|---|---:|---:|---:|---:|---:|---:|
| Uniformly drawn single display | 50.76 | 56.97 | +6.20 [2.93, 9.48] | 44.20 | 52.74 | +8.54 [4.82, 12.26] |
| No assistance | 45.11 | 55.22 | +10.11 [4.82, 15.36] | 36.45 | 49.67 | +13.22 [7.28, 19.20] |
| All four displays succeed | 34.82 | 51.59 | +16.78 [11.12, 22.79] | 23.55 | 46.63 | +23.08 [15.87, 30.65] |
| At least one succeeds | 61.74 | 61.96 | +0.22 [−2.46, 2.79] | 57.43 | 58.30 | +0.87 [−1.85, 3.62] |

The gain is mostly more consistent answers to already reachable requests. At 7B, of the +6.20 points in mean accuracy, +3.20 arise on requests previously missed in every display, −2.24 on requests now missed in every display and +5.24 within requests that are answered correctly at least once by each model. At 1B the decomposition is +3.50, −2.04 and +7.08. Stable aggregate coverage can mask churn in the solved set. This [decomposition](901_pre.md) uses exactly four greedy attempts. It cannot establish the entire range of potential model capabilities.

**New wording versus new actions.** The assessment questions are disjoint from earlier studies and practice. Only 100 of the 460 require a nonempty call absent from the original teaching, and 57 also exclude all practice calls. The U advantage over T after two cycles on the strict 57 is +1.38 [−1.05, 3.71] at 7B and +1.73 [−0.09, 3.50] at 1B. Both intervals cross zero. For the 37 strict cases entering the assigned diagnostic, the first-cycle T minus I gap contrast is +2.06 [0.55, 3.74] at 7B and +1.51 [−0.26, 3.26] at 1B. This distinction is important for a paper about generalizing skills.

## Audit and limits

All results use offline development probes. The verifier grades text without executing tools. The library and two-example memory are fixed after initial installation. These cycles test a change to weights using self-collected examples, not autonomous expansion of the action library. One optimizer initialization per model underlies this study. The 10,000 paired resamples vary APIs within release and preserve pairs for the signed estimate. They do not estimate variation over model seeds. Only the first-wave 7B signed T versus I difference was nominated as primary.

[7861235](../logs/ed-final8847-7861235.log) and [7861247](../logs/ed-final8841-7861247.log) accessed their keys only after all 51 histories at the corresponding model size were validated. At 7B independent numerical copies disagreed on exact correctness 67 times in 7,360 assessment decisions, with a net difference of −5. At 1B both copies agreed throughout. [The coverage checks](../src/reach902.py) independently reconstructed mean and unaided accuracy and verified all transition totals on [7B](../results/program/902/olmo7/checked.json) and [1B](../results/program/902/olmo1/checked.json). The [credit audit](../src/dose904.py) independently reconstructed certified training allocations for [7B](../results/program/904/olmo7/checked.json) and [1B](../results/program/904/olmo1/checked.json).
