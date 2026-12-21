# Pairing signatures and examples on dialogue calls

21 December 2026 · [Plan](866_pre.md) · [Prompt audit](866_checks.md) · [Levels](../results/program/868/olmo7/1/levels.csv) · [Differences](../results/program/868/olmo7/1/paired.csv) · [Receipt](../logs/ed-score8687x1-7860098.log)

**This is a first-order check. The primary result requires five orders.** Use the 7B agent on the existing Schema-Guided Dialogue training-source projection. We assess complete calls on recorded histories. Exact success requires the correct method and argument map. The model has no feedback from the evaluated dialogue, and its responses do not drive successive user turns. Examples come from the approved teaching archive and can reveal the service. Service signatures list the possible methods and arguments. A learner can still generate any call when signatures are hidden.

| Group and rehearsal | Neither | Signatures | Examples | Both |
|---|---:|---:|---:|---:|
| Incoming, together | 60.75 | 49.37 | 67.34 | 70.65 |
| Incoming, separate | 2.46 | 70.28 | 67.75 | 66.59 |
| Incoming, balanced | 52.08 | 66.26 | 68.23 | 70.35 |
| Earlier, together | 43.43 | 41.76 | 55.47 | 57.58 |
| Earlier, separate | 13.07 | 53.32 | 55.56 | 58.24 |
| Earlier, balanced | 38.58 | 48.84 | 56.82 | 57.88 |

Each slot has the same signature and example exposure regardless of training history. One learner uses the two aids together for incoming services, separately for earlier ones. The second reverses these assignments. Joint counts are equal at every step. In the table the learner with the aids together therefore changes between the two groups.

The advantage of a familiar combination on the same calls is +20.92 points for incoming and +10.34 for earlier services. Their prespecified equal-weight average is **+15.63 [14.26, 16.97]**. Starting from the same preceding weights and changing only one release gives +13.35 [12.09, 14.58]. The chronological contrast on new nonempty payloads is +15.41 [13.95, 16.86]. With uniform deployment over all four displays the balanced agent scores +5.28 [4.29, 6.28] above the mean of the two chronological learners. The effect on the incoming group with neither aid warrants a separate check of format compliance, method and payload accuracy across all orders.

Weight release transitions equally. Within each, average services, then dialogues within service, then calls within dialogue. Resample 32 dialogues within each service, pairing all observations and treatments, 10,000 times. These estimates are conditional on this development projection, the fitted models and order. They cannot establish an effect on unseen services or on interactive task completion.
