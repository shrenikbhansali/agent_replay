# Training cost changes the ranking of procedures and direct control

20 December 2026 • [Plan](607_pre.md) · [Action lottery](../src/primitives607.py) · [Fit](../src/fit608.py) · [Play and check](../src/direct609.py) · [Comparison](../src/contrast615.py)

The initial 118 and later 563 eligible ALFWorld demonstrations supply 7,450 primitive decisions. We used the same training games, order and replay lottery for the two action representations. A matched slot teaches **one** primitive command or **one** call explaining the demonstration. Repeated slots for a primitive sample further decisions. A call gets a whole working interpreter, including an authored search policy. Matching slots leaves token counts, information per target, runtime and external support unequal. We added four times as many primitive slots. The [follow-up with every command](616_pre.md) assesses the remaining evidence.

## Paired performance

Wins on 120 primary human instructions. The template training row uses one parallel template per training game. The other rows train on human descriptions. The constrained variant uses admissible action generation or all syntactically possible high-level calls. Both are greedy. A legal call can still emit an illegal command downstream.

| Training | Slots before two passes | 1B free | 1B constrained | 7B free | 7B constrained |
|---|---:|---:|---:|---:|---:|
| Initial primitive | 128 | 0 | 0 | 8 | 10 |
| Matched primitive on templates | 896 | 23 | 25 | 56 | 62 |
| Matched primitive | 896 | 20 | 18 | 60 | 63 |
| Four times primitive | 3,584 | 78 | 85 | 97 | 98 |
| Matched call on templates | 896 | 19 | 46 | 34 | 60 |
| Matched call | 896 | 88 | 89 | 94 | 94 |

[1B outcomes](../results/program/615/olmo1/both/summary.csv) · [7B outcomes](../results/program/615/olmo7/both/summary.csv) · [1B paired differences](../results/program/615/olmo1/both/effects.csv) · [7B paired differences](../results/program/615/olmo7/both/effects.csv)

For free generation, the 7B human-trained call advantage is 28.33 points [17.4, 39.3] at matched slots and −2.50 [−9.3, 4.3] after more direct training. With admissible actions and call syntax, the two differences are +25.83 [15.3, 36.4] and −3.33 [−10.0, 2.5]. This substantially weakens an accuracy-first story for procedures. These are paired descriptive intervals from 10,000 room resamples, conditional on the particular fit and stream.

The costs still differ markedly. With free generation 7B makes 120 call predictions, reads 59,210 input tokens and causes 1,472 game commands. The intensive direct agent predicts 2,218 commands and reads 1,852,803 input tokens. It spent 844 seconds inside the training phases, against 142 seconds for the call agent. This timing excludes startup and evaluation. It depends on the node. The matched human direct fit alone took 498 seconds and the matched template fit took 210 despite similar token counts. Use logged tokens, solver calls and measured timings separately.

## Why template scores matter

On canonical requests, the template-trained direct model wins 92 with free generation and 96 with admissible commands at 7B. The comparable template-trained call model wins 115 under either decoder. On the parallel human descriptions the advantage of calls shrinks and reverses in the unconstrained test. The difference between the two language effects is 46.67 points [35.2, 59.9] with free generation, 27.50 [17.1, 38.4] under both constraints. The human-trained direct policy fits too few decisions under the matched budget to exploit the extra language supervision well. Only the later evidence curve can show whether the conclusion survives a strengthened baseline.

All comparisons use the same recurring **training-source** probes. The ALFWorld held-out games and separate room reserve play no role. The first 607 and 615 attempts exposed an initialization-order conflict between the old history verifier and the runtime that installs the parser. We moved source reads before the global change. No failed attempt supplies a score. The persisted [1B receipt](../results/program/615/olmo1/both/checked.json) and [7B receipt](../results/program/615/olmo7/both/checked.json) identify the accepted files.
