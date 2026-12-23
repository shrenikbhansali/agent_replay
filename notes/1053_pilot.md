# A surprise mismatch is costly, and a reusable map changes which learner wins

Development, 22 December 2026. [Design](1053_pre.md) · [Original trajectory](1049_pilot.md) · [Readout](../src/readback1053.py) · [Analysis](../src/report1053.py). Every checkpoint faces the same next decisions with matching examples C, conflicting ones X, none F, and a warning W on X. Retain the original action as issued. Apply fallback rules one decision at a time at fixed weights. No feedback or training occurs during this audit.

## OLMo 3 7B at sudden change

[CPU 7884264](../results/program/1053/o37break.json). All 305 recorded decisions change to conflicting examples after four waves where both versions always agreed. Re-generating the actual offered form separately reproduces every issued sequence in this wave under each learner. Unconstrained calls. Numbers are percentages.

| Inference rule | Replay | Block |
|---|---:|---:|
| Direct on conflict | 16.39 | 66.89 |
| Warn on conflict | 16.39 | 67.54 |
| Discard conflicting examples | 59.67 | 52.46 |
| Retry invalid calls without examples | 61.97 | 67.54 |
| Accept complete calls in either registry | 55.74 | 66.89 |
| Repair individual fields with the known map | 75.08 | 67.54 |
| Give both examples in the correct registry | 75.74 | 67.87 |

Direct Block gains +7.21 [1.62, 12.94] over Replay with filtering and +4.92 [−0.34, 10.42] over Replay with retry. Its mean cost is 1,176 input plus generated tokens per request versus 862 for filtered Replay, 1,838 for Replay with retry. Ordinary Replay is ahead after both use field-level mapping, **Block − Replay −7.54 [−11.88, −3.30]**. Conditional on the frozen W5 policies and these particular 305 requests, if the rate of stale examples were independent of the request, direct Block crosses ordinary Replay at 13.5%, Replay with filtering at 52.2%, and Replay with invalid-call retry at 61.5%. Replay with a map wins over direct Block at both endpoints of this mixture. No deployment frequency is being estimated.

**Why two repair numbers?** The 1049 diagnostic accepts the exact requested complete call and its exact counterpart in the other registry. A correct action may have old names for some fields and new names for others. The 1053 dictionary resolves each recognized identifier individually. The emitted method chooses the first namespace to search. Unknown fields and duplicate canonical keys fail. No argument value changes. This adds 59 successes on Replay and 2 on Block in W5, and 0 and 1 respectively across W1–4. Checked per record that the flexible diagnostic retains every strict success. Over 1,038 attempts with this dictionary the difference changes from +0.87 in the strict diagnostic to **−4.53 [−6.62, −2.38]**. This comparison concerns fixed historical trajectories. Issuing repaired actions and learning from those would be a different experiment.

**Legal errors.** A signature check would reject 76.07% of Replay proposals and 4.59% of Block proposals in W5. Legal but incorrect outputs are 7.54% and 28.52%, a +20.98 [15.61, 26.78] point increase. A higher direct match rate can coexist with many more erroneous actions passing a simple gate. The legality check covers operation, required and allowed fields and string values. It cannot establish that executing an action would be appropriate.


## OLMo 3 7B under mixed versions

[CPU 7884334](../results/program/1053/o37one.json). On the 852 decisions in waves 2–5 the 7.04 direct difference falls to **+0.59 [−2.19, 3.33]** against Replay with filtering and **−2.23 [−4.83, 0.35]** against Replay with a retry. With both allowed a retry the difference is +0.47. Mapping individual fields for both gives −2.35 [−4.57, −0.12]. Direct Block uses 1,173 input plus output tokens per request, filtered Replay 1,011 and Replay with invalid-call retry 1,365. The invalidity rate decreases from 21.95 to 11.62 but the rate of legal incorrect answers increases 3.29 [1.19, 5.46]. Numerical repeats of issued responses reproduce the exact original token sequence on 99.06% of Block and 99.18% of Replay attempts. For such repeats we always retain the actual first response. On the same requests with all examples made compatible at test time, the difference is −2.82 versus +15.38 with all incompatible. Neither the resulting decision curves nor these trials estimate changes to the learning process if repaired decisions were fed back.


## Two fitted models under mixed versions

[CPU 7884554](../results/program/1053/one.json). Across OLMo 3 7B and Granite 8B, 852 decisions after wave one. The direct Block measure is **75.18%**. The same ordinary replay learner scores 69.95 direct, 74.06 with filtering, 75.70 with retry and 77.52 with field-level repair. The Block advantage is +1.12 [−0.80, 3.06] over filtering and −0.53 [−2.29, 1.19] against retry. The cheaper filtered policy uses 1,118 input plus output tokens per request and the retry policy 1,421 versus Block 1,295. Giving both a retry yields +1.64 for Block. When both use the field map, the difference falls to +0.29 [−1.23, 1.85]. Invalid outputs fall by 5.52 points, while valid incorrect answers change by +0.29 [−1.22, 1.78]. The latter average covers variation by fit. On these same requests a read with matching examples gives a −0.12 difference and a read with all examples mismatching gives +10.09 [8.19, 11.98]. The direct display contrast is much larger than the benefit over well-chosen inference rules.


## Two fitted models at sudden change

[CPU 7884647](../results/program/1053/break.json) repeats every W5 emitted sequence exactly on both models. OLMo 3 and Granite gain 50.49 and 66.23 points at this stress test. Tests below hold each learner's prior history fixed. They compare alternative deployments of the fifth-wave policy on all 305 requests.

| Rule applied to these same decisions | Replay | Block |
|---|---:|---:|
| Actual conflicting examples | 19.18 | 77.54 |
| Warning | 19.18 | 78.03 |
| Filter | 66.89 | 69.34 |
| Retry invalid | 69.18 | 77.87 |
| Repair method and fields | 81.15 | 78.20 |
| Present matching examples | 81.15 | 78.20 |
| Invalid as issued | 75.08 | 2.79 |
| Legal and wrong as issued | 5.74 | 19.67 |

Direct Block beats filtering by +10.66 [6.52, 14.88] and retry by +8.36 [4.46, 12.37]. Input plus output tokens average 1,298 for Block, 952 for filtered Replay and 2,020 for Replay with retry. The comparison after mapping **both** is −2.95 [−6.46, 0.45], with −7.54 for OLMo 3 and +1.64 for Granite. Using the same map over the entire stream gives −1.83 [−3.36, −0.29]. The fact that the two rows for repair and matching examples average to the same number in W5 does not imply that the same actions were made. The within-model scores differ.

This also shows a cost to a permissive gate. A signature check rejects far fewer proposals after Block, but **13.93 points [10.00, 18.28] more** requests would receive a legal, incorrect proposal. These are counts of full requests, not conditional chances among accepted proposals. On these fixed learners and the same W5 request mix, a random exposure to mismatches would need to exceed 4.8%, 21.7% or 26.1% for Block to beat ordinary, filtered or retrying Replay respectively. No mixture beats Replay with the field dictionary. These crossings concern an immediate change only. Future updates of the policies can change them.

[OLMo 3 with Drop](../results/program/1053/o37cost.json), CPU 7884648. Drop omits demonstrations during training. At surprise it scores 38.36 direct, 69.18 with the filter, 69.18 with retry and 73.77 with the map. Simply omitting those demonstrations both during training and on mismatching deployments **beats direct Block by 2.30** on this one fit. This policy is also cheaper at inference.


## Both agents with Drop

[Surprise](../results/program/1053/cost.json), CPU 7885050 and [mixed](../results/program/1053/mixcost.json), CPU 7885051. Without demonstrations in training, Drop at surprise scores 53.11 direct, 74.92 with filtering, 75.90 with a retry and 79.34 with a map. Block's advantage over these first two fallbacks is just +2.62 [−0.67, 6.07] and +1.64 [−1.36, 4.72]. With a map for both it trails Drop by 1.15 [−3.87, 1.59]. Mixed W2–5 Drop scores 59.62, 73.65, 74.53 and 76.64 respectively. Direct Block is +1.53 [−0.36, 3.34] over filtered Drop and +0.65 [−1.18, 2.43] over Drop plus retry. Cheap filtering after changed practice is a competitive system in both regimes.
