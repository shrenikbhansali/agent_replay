# Learning to use a retrieval system can make its absence expensive

20 December 2026 • [Prior study](624_results.md) · [Plan](637_pre.md) · [Diagnostic](../src/diagnose637.py) · [Lottery and updates](../src/replay639.py) · [Requests](../src/apply640.py) · [Simulation](../src/roll641.py) · [Scoring](../src/effects642.py)

The same fixed set of 40 incoming requests shows a **52.5 percentage point interaction** at each model size in the main eight-arrival comparison. This is a difference of effects. It measures how much the value of the training choice changes when we switch what the agent sees. The two matched systems are close on these games. Whether retrieval pays depends on the size, the amount of history and which requests matter.

## Design

We start with the earlier four-skill translator, release the first eight or 32 demonstrations of each incoming task, add the two newly supported routines and update the translator once. M uses the expanded inventory and no examples. L uses the same inventory and three lexical neighbors. During practice omit the demonstration itself and any other with identical normalized wording. The retrieval bank is the most recent 96 translatable successes. The long update draws 48 calls per incoming task and 32 older ones, with the same examples, order, two passes and 32 optimizer steps under M and L. The short update uses 12 per incoming task and eight old, with eight optimizer steps. Deployment is independently crossed with the same two options.

All included comparisons use one grammar-constrained model call per request, an induced program and the same fixed object-location evidence. The simulator runs the selected procedure from reset for up to 50 interaction steps. The code physically executes each distinct proposal once and verifies it by replay. We score whole-game success even when the call label and reward disagree. Rooms are the clusters for 10,000 paired resamples. We have one initial fit per size, reused requests and no official evaluation data.

## Main comparison

Values are **wins on all 120 games**, with **wins on the 40 incoming games** in parentheses. Subtract to recover the number of wins on the 80 earlier games. Off and on refer to displaying three examples at deployment. The operation display is held fixed.

| Model and arrivals per incoming skill | Ordinary M, off | M, on | Retrieval L, off | L, on | Interaction, incoming games in percentage points |
|---|---:|---:|---:|---:|---:|
| [7B, 8](../results/program/642/olmo7/7850166/fixed/summary.csv) | 92 (29) | 81 (22) | 75 (13) | 89 (27) | [52.5, interval 35.1 to 70.7](../results/program/642/olmo7/7850166/fixed/effects.csv) |
| [1B, 8](../results/program/642/olmo1/7850167/fixed/summary.csv) | 82 (27) | 73 (19) | 73 (15) | 86 (28) | [52.5, interval 22.9 to 84.6](../results/program/642/olmo1/7850167/fixed/effects.csv) |
| [7B, 32](../results/program/642/olmo7/7850182/fixed/summary.csv) | 98 (32) | 86 (28) | 67 (5) | 89 (28) | [67.5, interval 50.0 to 83.7](../results/program/642/olmo7/7850182/fixed/effects.csv) |
| [1B, 32](../results/program/642/olmo1/7850183/fixed/summary.csv) | 87 (29) | 78 (26) | 70 (11) | 84 (31) | [57.5, interval 28.1 to 82.6](../results/program/642/olmo1/7850183/fixed/effects.csv) |

For example, at 7B after eight arrivals, the calculation is ((27 − 22) − (13 − 29))/40. The interaction across **all** games is +20.83 [10.5, 33.3] points at 7B and +18.33 [5.0, 35.3] at 1B. For 32 arrivals it is +28.33 [16.5, 41.9] and +19.17 [5.5, 35.3]. These are related interventions on the same games. Do not pool them as independent replications.

At 32 arrivals with 7B the large interaction on new games comes entirely from losing 27 wins when trained with retrieval and then deployed without it. With retrieval on, both models win 28. Enabling retrieval after ordinary practice also loses four wins. Matching exposure can remove a substantial handicap without making retrieval the best choice.

### Dose, order and resources

| Model and arrivals | Short M, off | Short M, on | Short L, off | Short L, on | Long mixed exposure, off / on |
|---|---:|---:|---:|---:|---:|
| 7B, 8 | 89 (25) | 79 (22) | 72 (7) | 82 (26) | 86 / 82 |
| 1B, 8 | 79 (20) | 74 (19) | 67 (10) | 81 (28) | 81 / 78 |
| 7B, 32 | 90 (24) | 84 (26) | 67 (7) | 93 (31) | 97 / 89 |
| 1B, 32 | 76 (18) | 85 (30) | 69 (12) | 86 (30) | 85 / 80 |

The mixed exposure condition shows each selected call once with no examples and once with retrieval, in that order. The smaller 1B/32 contrast is +15.0 points [−7.7, 35.3] on incoming games. At this boundary and size the matched L advantage across all games changes from ten wins under the short update to three fewer under the long update. We must include practice dose when forecasting the value of memory.

* **Repeated examples.** At eight arrivals M and L both use 16 distinct incoming examples, six times each before counting the second pass. At 32 they use 64, with at most two occurrences before the second pass. A plain update at eight uses 113,420 input and 2,358 target tokens. L uses 132,010 inputs with identical targets. At 32 the corresponding counts are 113,504 versus 132,104 and 2,412 targets. The 7B update including the logit check and saving took 18.5 / 20.1 seconds at eight and 18.2 / 19.9 at 32. At 1B these values round to 6.5 / 6.6 in both cases. Initialization and memory preparation are separate.
* **Deployment cost.** At 7B/32 ordinary M without retrieval uses 53,690 model inputs and 1,129 generated tokens across the 120 calls and 1,559 commands. L with retrieval uses 62,251 inputs, 1,091 generated tokens and 1,630 commands. The three-step skill threshold and domain-specific interpreter are real contributions to the performance of every call-based system. Primitive control has different costs.
* **Repeat and extra practice.** The separate [7B](../results/program/642/olmo7/7850240/fixed/summary.csv) and [1B](../results/program/642/olmo1/7850239/fixed/summary.csv) repetition includes the same two-pass configurations and two additional passes at eight. Identical selection and token receipts reproduce the M checkpoints byte for byte. L checkpoints differ, and matched long-run L scores in this repetition are 90 and 87 instead of 89 and 86. We use the first results above and count the repeats as a run sensitivity. Four passes of M with no retrieval yield 94 and 87. Four passes of L with retrieval yield 86 and 82. Four passes are a higher-spend control. These numbers do not match wall time exactly.
* **Updating memory alone.** Holding the L weights trained at eight fixed and supplying the 32-arrival archive changes incoming wins from 27 to 31 at 7B and 28 to 30 at 1B. Totals change from 89 to 90 and 86 to 82. Improved skill access and interference with an older request can coexist without any further parameter update.

## Prior diagnostics and comparison

At eight arrivals on [7B](../results/program/637/olmo7/7849765/checked.json), going from plain to retrieval fixes eight incoming calls out of 16 reviewed successes. It breaks 13 previously correct calls and fixes two among 96 older successes. On [1B](../results/program/637/olmo1/7849767/checked.json), the same intervention fixes eight incoming calls and changes 19 old decisions, 12 in a favorable direction. These are a reconsideration of training examples. They motivate a test of selecting errors, and do not themselves measure generalization.

[ExpRAG-LoRA](https://arxiv.org/pdf/2603.18272) studies how retrieval-aware training changes use of expert experience and includes removal and mismatch tests. The [comparison memo](646_literature.md) and [new split](647_pre.md) record the consequence. Treat these findings as evidence that matching the deployment conditions is a necessary baseline. An actionable result would be an update that remains useful as the available procedures and memory keep changing, or a reliable way of forecasting when to stop paying for a component.

## Does matching a training error to practice context pay?

For each draw, assign four times the sampling weight to an incorrect command. Use separate pools of 32 previous and 96 new slots, with replacement from eligible old and incoming records respectively. D measures the error under a plain prompt and R under retrieval. The associated controls F and G permute identities within each pool after sampling, preserving the exact multiplicities. U samples uniformly with replacement. All five conditions train without retrieval for the first pass and with retrieval for the second. H alternates plain and retrieved diagnoses across slots, training both passes of each slot in the corresponding context. S uses exactly those records in the opposite context. Z substitutes the corresponding permutations. H and Z have the same number of presentations of each kind. Their realized token counts and the mix of repeated identities can differ. See the [lottery](../src/replay639.py).

The table gives 50-step success out of 120 with the latest lexical memory. Parentheses restrict to the same 40 incoming tasks. Each value comes from one update. This is a diagnostic of error selection and the interaction with rendering.

| Size and arrivals | U | D | F | R | G | H | S | Z |
|---|---|---|---|---|---|---|---|---|
| [7B at 8](../results/program/642/olmo7/7850168/fixed/summary.csv) | 82 (25) | 82 (25) | 79 (25) | 82 (24) | 82 (25) | 91 (29) | 89 (27) | 84 (26) |
| [7B at 32](../results/program/642/olmo7/7850212/fixed/summary.csv) | 89 (30) | 84 (29) | 89 (28) | 81 (27) | 87 (27) | 92 (29) | 88 (31) | 92 (30) |
| [1B at 8](../results/program/642/olmo1/7850169/fixed/summary.csv) | 74 (25) | 73 (24) | 73 (23) | 76 (24) | 74 (24) | 82 (28) | 83 (27) | 78 (26) |
| [1B at 32](../results/program/642/olmo1/7850213/fixed/summary.csv) | 84 (29) | 83 (28) | 80 (26) | 82 (28) | 83 (27) | 85 (30) | 86 (30) | 84 (27) |

The largest H versus Z margin occurs at eight arrivals on 7B. It vanishes at 32. At 1B, S wins one more than H at both dates. The diagnostic comparison R−D on incoming requests changes by +2.5, +2.5, −5.0 and +12.5 percentage points between plain and retrieved deployment in the four rows. At 32 the 7B H policy without retrieval wins 94, as does Z. Plain M with a balanced draw and no diagnostic wins 98. A costly error selector has yet to clear simpler controls.
