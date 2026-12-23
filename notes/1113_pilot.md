# Does prompt preference matter in the entire archive?

[Protocol](1113_pre.md) · [selection](1112_pilot.md) · [training](../src/singles1113.py) · [audit](../src/report1113.py). Development. A fixed Mistral Small log. The same literal correct response can occur with two earlier prompts. Keep a single representative of each distinct (request, current client, approved response) independently of the other current client. High and Low choose using the learner's own starting likelihood. Random uses a deterministic pseudorandom choice shared across learners. Full keeps all approvals.

## Initial map test

[Granite reconstruction](../results/program/1113/geo1.json), 7893028 · [first three](../results/program/1113/geo3.json), 7893198. Percent, equal weight to Granite 8B, Phi-4 and OLMo 2 13B. All 256 practice questions are included. The first three policies keep exactly 512 answers. Full uses 1,001 successes. Each executes 64 updates over 1,024 physical trials.

| Selection | Right on agreement | Right on conflict | Exact opposite on conflict | Valid across trials | All 8 | All 16 |
|---|---:|---:|---:|---:|---:|---:|
| High | 99.88 | 80.25 | 4.54 | 94.60 | 56.83 | 46.00 |
| Random | 99.58 | 99.46 | 0.00 | 99.62 | 97.33 | 89.17 |
| Low | 99.75 | 99.83 | 0.00 | 99.92 | 99.50 | 77.17 |
| Full | 99.75 | 99.71 | 0.00 | 99.90 | 98.67 | 81.83 |

High yields 98.83% agreeing examples versus 50.59% under Random. **Random minus High on all eight is +40.50 [35.83, 45.33]** points. All three students improve, by 45, 26.5 and 50 points. The ten-point threshold and two positive signs are exceeded. Only 4.54 points of the 19.21-point difference on individual conflict calls are the exact opposite region. Other errors, including invalid outputs, matter far more here than in [the controlled pair experiment](1106_pilot.md). Low also improves on High by 42.67 [37.67, 47.83] on all eight. Retaining every success is competitive, +1.33 [0, 2.83] versus Random on that endpoint.

For all sixteen, Random exceeds Full by 7.33 and Low by 12 points. The difference from Full is driven by OLMo 2 13B (73.5 vs 48.0). Granite and Phi-4 score 95 vs 98 and 99 vs 99.5. These are fixed learners with one ordering each. This is evidence of sensitivity to selection, insufficient evidence to recommend pruning the log for better transfer.

The audit recomputes the active responses, canonical token IDs and mass in every step and checks them against all three pruned histories. The previous client's count varies by choice. The active input token histogram changes in 52 of the 64 steps for each learner between High and Random. Across the entire log the two histograms have absolute differences summing to 66 token occurrences for Granite and 40 each for Phi-4 and OLMo 2 13B. The physical input batches stay identical. The [paired likelihood comparison](1111_pilot.md) additionally controls the previous-client counts and the stepwise histograms.

## Full dialogue archive, first three learners

[7893870](../results/program/1113/dia3.json). Every successful request is eligible. The same 1,251 retained answers in each pruned history across the 733 attempted practice turns. Full credits 2,167 raw successes. The physical batches span 184 updates. The input token histogram changes between High and Random on 165 of the 184 steps for Granite, 167 for Phi-4 and OLMo 2 13B. This is deliberately less restrictive than [the paired histories](1111_pilot.md).

| Selection | Conflict correct | Conflict legal error | After translation | Agreement | Direct | All three |
|---|---:|---:|---:|---:|---:|---:|
| High | 57.85 | 12.05 | 74.70 | 81.32 | 58.77 | 39.59 |
| Random | 69.59 | 18.31 | 71.64 | 79.22 | 60.41 | 47.90 |
| Low | 72.47 | 18.31 | 74.11 | 78.95 | 50.37 | 39.50 |
| Full | 72.51 | 17.76 | 74.02 | 79.77 | 51.51 | 41.69 |

Random exceeds High on first conflict responses by **11.74 [10.00, 13.50] points**, a smaller effect than for paired responses on the selected 164 requests. Individual changes are +7.26, +6.58 and +21.37. The mean exceeds ten points. Wrong-vocabulary calls fall 11.14 while schema-legal mistakes rise 6.26 [4.85, 7.72]. With known translation, Random trails High by 3.06 [1.40, 4.74]. Full gives a better first call than Random by 2.92 [1.69, 4.19], yet loses 8.90 [6.51, 11.35] points on the original direct call and 6.21 [3.79, 8.67] when requiring all three to work. There is no single best choice across these uses. All intervals resample 320 dialogues for the same three fits.
