# Continual dialogue learning and service selection

20 December 2026 • [Audit plan](687_pre.md) · [Script](../src/dialog687.py) · [Counts](../results/program/687/census.json) · [Enrolment](688_pre.md) · [Release code](../src/split688.py) · [Verified manifest](../results/program/688/verified.json) · [API protocol](689_pre.md)

## Why this family belongs in the comparison

Continual dialogue state tracking is a direct ACL precedent for learning many structured tasks in sequence. In [Continual Learning in Task-Oriented Dialogue Systems](https://arxiv.org/pdf/2012.15504), Section 5, the stream covers 37 domains across Taskmaster, Schema-Guided Dialogue and MultiWOZ. The rehearsal baseline keeps 50 examples per task. The later [Continual Prompt Tuning for Dialog State Tracking](https://arxiv.org/pdf/2203.06654) focuses on 15 services and five orders. Joint goal accuracy checks the full slot assignment. Later comparisons use the same family, including [example-guided QA at EMNLP 2023](https://aclanthology.org/2023.emnlp-main.235/), [TaSL at ACL 2024](https://aclanthology.org/2024.acl-long.69/) and [reason-of-select distillation at Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.422/).

We extracted training order constants without importing their code. The first five orders agree exactly between [CPT4DST](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/mytrain.py#L95-L119), [TaSL](https://github.com/WoodScene/TaSL/blob/d7a0c4fee7eeca1fc97d12f3ba3fdff4cf41bd17/utils/dataset_order.py#L1-L26) and [RoS](https://github.com/WoodScene/RoS/blob/226abd3c377d6a42a5e0307ba81902b2805a4ad7/utils/dataset_order.py#L1-L26). Repeated use argues for relevance. Reusing the same orders also limits the independence of the evidence.

## Assumptions that matter in a replay study

* **How the benchmark is split.** When no local cache is provided the [CPT4DST builder](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/data/SGD.py#L127-L158) combines the three original splits and samples a new 70/10/20 division by service set using seed 42. [Service numbers are retained](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/data/SGD.py#L14-L28). The resulting continual benchmark can be used with its own held-out data. Its training data would compromise a claim about untouched original Google evaluation examples. The distinction does not imply a flaw in either benchmark. Scripts cannot establish what was in an earlier local cache.
* **What the reader is told.** The [replay path](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/utils/dataloader.py#L114-L149) starts text history with a task identifier. That is appropriate when a service has already been chosen. It can hide failure to infer which service or tool is needed in a common agent. Report a service-supplied diagnostic if applicable. Do not use it as proof that an agent can select its own tool.
* **What an example means.** The [T5 launcher](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/baseline_scripts/run_t5_replay.sh#L1-L21) sets 50 per task in each of five schedules. In [the implementation](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/mytrain.py#L200-L226) the default is a fixed count capped by each training set. Proportional allocation needs a [separate switch](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/mytrain.py#L457). Selected rows are [appended after a task](https://github.com/thu-coai/CPT4DST/blob/2582b2943fada8ebc5508d47edbb606f26d7a6c4/mytrain.py#L311-L315) and reused with later tasks. This is a growing memory of turn-level examples. It has another exposure profile from a fixed total reservoir or a fixed new-to-old ratio.

## What we can test using only the original training data

The [original training schema](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/blob/e852981ae34990f4358979625854259302feaa78/train/schema.json) covers 26 services. Only eight match the 15. Flights_3, Homes_2, Hotels_4, Media_2, RentalCars_3, Services_4 and Trains_1 are missing. These names can be checked without looking at a single held-out record. We read only the 127 original training dialogue shards and training schema at the [Google commit](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78/train). The corresponding single-service subset comprises 2,041 dialogues and 4,172 annotated calls, 18 declarations and 16 distinct function names. Only SearchHotel and ReserveHotel occur across services in this subset. Eighteen of the 4,172 observed calls omit at least one parameter marked required. Their original targets remain in the census.

| Service | Original dialogues | Calls | Teaching calls | Probe calls | Exact repeats within service |
|---|---:|---:|---:|---:|---:|
| Flights_1 | 800 | 1,714 | 49 | 69 | 0 |
| Homes_1 | 268 | 537 | 54 | 63 | 5 |
| Hotels_1 | 115 | 219 | 48 | 58 | 9 |
| Hotels_3 | 129 | 250 | 45 | 68 | 11 |
| Music_1 | 63 | 150 | 58 | 74 | 19 |
| RentalCars_2 | 111 | 239 | 53 | 67 | 0 |
| Restaurants_1 | 367 | 718 | 48 | 69 | 0 |
| Services_3 | 188 | 345 | 45 | 52 | 7 |
| **Total** | **2,041** | **4,172** | **400** | **520** | **51** |

We excluded 168 later dialogues owing to a shared normalized opening utterance or pre-call prefix, retained 24 demonstrations and 32 disjoint probe dialogues per service and reserved 1,425 additional dialogues. Four teaching calls and one probe call omit a required argument. The 51 repeats use within-service matching. The model may see additional repetitions across the two hotel schemas. The scoring program should evaluate both definitions. The text-only view uses prior utterances. No reference response at the current turn, service ID or API result is given. Service identity is easy to infer in many dialogues. Even an oracle that always chooses the majority demonstration function of the right service identifies 294 of 520 calls.

The [experiment](689_pre.md) evaluates the exact method and argument map of an actual service invocation when a call is due. The main outcome for standard state tracking is joint goal accuracy on user turns. Results here are an **eight-service training-source API adaptation**. Comparisons to published state tracking must preserve that distinction. No service is contacted. Raw and adapted data are credited to Google Research under [CC BY-SA 4.0](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/blob/e852981ae34990f4358979625854259302feaa78/LICENSE.txt). The adaptation restricts services, removes duplicates, splits dialogues and reformats annotated calls. Future data releases must retain attribution and share-alike terms.
