# A familiar display raises recall. Can we trust the tool it proposes?

21 December 2026 · [Plan and identity](907_pre.md) · [Prior controls](906_literature.md) · [Predictions](../src/ballot908.py) · [Scorer](../src/trust909.py) · [Primary estimates](../results/program/909/olmo7_present/effects.csv)

At 7B, if we know the **requested** API, displaying the two aids in a combination that API encountered in replay increases exact-call accuracy from [41.28% to 51.26%](835_results.md) on 36 paired tools. But if we see a **proposed** API and it encountered that combination, the proposal's overall precision is 49.86% versus 50.84% in the other displays. The two comparisons ask different questions. The former holds requests fixed. The latter conditions on what the model said.

## How often an agent actually suggests each tool

Pool the six assigned learners, so each tool has 12 familiar and 12 conflicting attempts on each of 800 requests. Count only parseable calls of declared APIs for the conditional frequencies below. For each of the 36 earlier tools, count all proposals of that tool, including on the other 49 tools' traffic. This is a fixed experimental population. More proposals of a tool can raise its recall even if the quality of its proposals is unchanged.

| Comparison | Familiar proposals | Exact | Wrong tool | Wrong arguments | Exact precision | Conflicting proposals | Exact | Wrong tool | Wrong arguments | Exact precision | APIs with greater recall but lower precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [List 7B](../results/program/909/olmo7_present/precision.csv) | 7,106 | 3,543 | 1,016 | 2,547 | 49.86 | 5,612 | 2,853 | 529 | 2,230 | 50.84 | 15 |
| [Order 7B](../results/program/909/olmo7_order/precision.csv) | 7,068 | 3,492 | 1,004 | 2,572 | 49.41 | 6,257 | 3,217 | 693 | 2,347 | 51.41 | 9 |
| [List 1B](../results/program/909/olmo1_present/precision.csv) | 6,827 | 3,152 | 1,210 | 2,465 | 46.17 | 4,966 | 2,392 | 676 | 1,898 | 48.17 | 16 |
| [Order 1B](../results/program/909/olmo1_order/precision.csv) | 7,068 | 3,148 | 1,383 | 2,537 | 44.54 | 5,875 | 2,698 | 945 | 2,232 | 45.92 | 14 |

All per-tool denominators in this table are nonzero. The reverse pattern of lower recall and higher precision occurs on one API in the last row and zero in the other three. Familiar and conflicting in this table are features of the *proposal*. On the list comparison at 7B, there are 690 extra exact calls, 487 extra calls on requests meant for another tool and 317 extra calls with the wrong arguments. These are differences of counts on all traffic. We cannot identify which extra proposals were induced from this aggregate.

## Four-call deployment

| Study | Plurality | Tie toward familiarity | Tie away | Tie toward examples | Best fixed priority | Best single display | Balanced plurality | Correct in any view | Ties | Advantage of familiar tie break |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B list | 54.51 | 54.66 | 54.53 | 54.98 | 55.52 | 53.37 | 55.39 | 61.83 | 11.98 | +0.14 [−0.03, 0.39] |
| 7B order | 53.41 | 53.44 | 53.43 | 53.76 | 53.90 | 53.12 | 52.59 | 60.67 | 14.58 | +0.03 [−0.04, 0.10] |
| 1B list | 50.67 | 50.95 | 50.65 | 50.70 | 51.15 | 48.79 | 51.48 | 57.08 | 16.50 | +0.28 [0.06, 0.52] |
| 1B order | 48.98 | 49.03 | 48.99 | 49.60 | 49.94 | 48.42 | 49.23 | 55.44 | 16.27 | +0.06 [−0.04, 0.16] |

The primary comparison on all 800 requests is inconclusive. A rule prioritizing familiarity *before* votes reaches only 53.02% on the 7B list study. Give no credit when all proposals fail to parse. Uniform randomization over tied candidate actions is integrated exactly. The hindsight columns optimize separately within each run. Intervals use 10,000 common API-cluster draws with partners in the same cluster. Training variation is limited to these assignment blocks. The scores above are descriptive development results, and only one method in the table takes a single model call.

The API frequency shift raises an important possibility. A learned preference for the names of associated tools may explain the effect without increasing the model's ability to distinguish requests for one tool from requests for another. A test using class scores can ask which evidence survives an arbitrary shift in each tool's log score, while keeping displays, histories and the set of comparison names fixed. This matters for interpreting large conditional recall gains.

## Checks

[7861397](../logs/ed-toy908-7861397.log) tested all 6,912 configurations of three valid candidates plus invalid, four displays and three possible signs per candidate. [7861412](../logs/ed-seal908-7861412.log) stopped at the required panel-size guard. The [initial version](../logs/ballot908.7861412.py) included the 100 bank probes of each readout alongside the 800 development prompts. It wrote no choices. We now verify the exact disjoint union and select only the original public assessment IDs. [7861422](../logs/ed-toy908b-7861422.log) and [7861423](../logs/ed-seal908b-7861423.log) passed before the grade join. [7861424](../logs/ed-toy909-7861424.log) tested the maxima and fixed priority enumeration. [7861425](../logs/ed-trust909-7861425.log) verified all four panels. The scorer checks the proposal-precision identity on each API, reproduces accuracy on each display, and recomputes the 24-order oracle in every resample.
