# The ranking of two verified histories depends on the caller

[Setup](1145_pre.md) · [implementation](../src/caller1145.py) · [report 7898538](../results/program/1145/policies.json). This is an analysis of the same cached MapServer transactions used in [1106](1106_pilot.md) and [1138](1138_pilot.md). Some aggregate rates and all sixteen presentation cells were known. Every rewritten prompt must reproduce a previous input byte for byte, under the same model and history. We use the original greedy response and the actual output registered by the verifier. This is a deterministic policy comparison using cached outputs. It gives no new evidence about the prevalence of interface conflicts.

## When conversion is available

A wrapper reads the coordinate order in the earlier and current declarations. When they differ it can transpose the old box and replace its header with the current one. This changes neither the request nor the desired map. The prompt becomes identical to the corresponding matching-client trial. All eight now requires the four distinct matching-client inputs to succeed. We also evaluate restoring the correct coordinates from the old request after the call, leaving the display settings as generated. This latter comparison checks exact fields and cannot rescue invalid responses. Percentages averaged over seven learners.

| History | Caller | Exact on conflicts | All eight exact | Valid on conflicts | Opposite image on conflicts |
|---|---|---:|---:|---:|---:|
| Agree | Unaided | 45.23 | 28.64 | 97.20 | 50.00 |
| Agree | Convert previous export | 99.79 | 99.71 | 100.00 | 0.00 |
| Agree | Restore returned box | 97.05 | 91.21 | 97.20 | — |
| One | Unaided | 74.80 | 54.00 | 92.55 | 13.11 |
| One | Convert previous export | 99.75 | 99.64 | 100.00 | 0.00 |
| One | Restore returned box | 92.16 | 79.93 | 92.55 | — |
| Coin | Unaided | 98.88 | 97.29 | 99.59 | 0.04 |
| Coin | Convert previous export | 99.52 | 99.43 | 99.98 | 0.00 |
| Coin | Restore returned box | 99.09 | 98.00 | 99.59 | — |

**Agree with the input converter beats unaided Coin by 2.43 points [1.57, 3.36]** on all eight. Every learner ties or wins. Agree with output restoration trails unaided Coin by 6.07 [4.43, 7.79]. For the comparison with a preprocessor the gains of changing training histories all but vanish. These controls have known metadata. They demonstrate why this is a study of what the model learns from verified calls. A deployment with the version information, parsing and editing capabilities in this experiment should use them.

## Reordering two sentences

Each of 1,600 named prompts per learner admits four combinations of sentence order, giving 6,400 actual trials per history. We use the five students and the three histories in 1138. E always mentions the same axis first in the two declarations. O mentions different axes first. A uses E for half the edits and O for the rest. At inference, Position puts the sentence with the lower position number first in each declaration. Name puts the sentence mentioning latitude first, without reading the names of the clients. Neither rule changes a coordinate or requires a conversion step. Vote chooses the most frequent valid transaction among the four presentations, breaking ties in recorded order starting with both position-one sentences first. The trial counts for Position, Name and Vote collapse from 32 queries to eight different decisions per geographic pair. Interpret All as the percentage succeeding on every original request under the given caller.

| History | Caller | Correct | Same client | Changed client | Opposite | Valid | All |
|---|---|---:|---:|---:|---:|---:|---:|
| E | Original | 78.88 | 63.44 | 94.31 | 18.12 | 98.44 | 6.30 |
| O | Original | 88.69 | 96.44 | 80.94 | 9.19 | 98.72 | 29.30 |
| A | Original | 91.06 | 92.66 | 89.45 | 6.65 | 98.64 | 38.30 |
| E | Position | 96.99 | 98.50 | 95.48 | 0.30 | 98.51 | 84.00 |
| O | Position | 97.16 | 98.80 | 95.53 | 0.70 | 98.93 | 85.40 |
| A | Position | 96.53 | 98.60 | 94.45 | 1.58 | 98.99 | 79.80 |
| E | Name | 96.38 | 98.20 | 94.55 | 1.49 | 98.84 | 82.20 |
| O | Name | 83.26 | 98.63 | 67.90 | 14.83 | 98.83 | 46.20 |
| A | Name | 93.93 | 98.35 | 89.50 | 4.24 | 98.90 | 67.50 |
| E | Vote | 97.40 | 97.73 | 97.08 | 1.50 | 99.69 | 86.30 |
| O | Vote | 95.45 | 98.68 | 92.23 | 3.28 | 99.46 | 78.10 |
| A | Vote | 96.10 | 98.25 | 93.95 | 2.75 | 99.45 | 78.50 |

**Sorting can reverse the apparent winner even for individual calls.** O is ahead of E by 9.81 points [9.34, 10.28] under the original prompts. Under Name, O falls behind E by 13.11 [12.44, 13.78]. The ranking reverses for every learner. The five individual O minus E differences go from 11.83, 2.84, 2.14, 20.56 and 11.69 to −0.94, −32.06, −3.38, −3.25 and −25.94. Name deliberately presents the same axis first. Sorting by position instead shrinks the O advantage to 0.17 [−0.19, 0.54]. The latter forces equal sentence orders regardless of client. E, O and A all reach at least 96.52% correct per call under this rule. This is a simple control for the constructed templates. No evidence it generalizes to unstructured instructions.

Vote uses four model calls. Across 8,000 sets per history, 2,541, 659 and 422 tie among the top valid outputs in E, O and A. Respectively 25, 43 and 44 sets have no valid call. The tie rule prioritizes exactly the Position inputs, so attributing recovery to consensus would be premature. The conditional intervals use 10,000 paired resamples of geographic pairs. The time of analysis and the development status of the data apply throughout.
