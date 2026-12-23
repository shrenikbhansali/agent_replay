# What can be predicted before the first update?

[Analysis plan](1150_pre.md) · [gradients](../src/align1150.py) · [analysis](../src/report1150.py) · [frozen scores 7899997](../results/program/1150/locked.json) · [map report 7900033](../results/program/1150/maps.json). A retrospective diagnostic for maps. The dialogue forecasts were saved before running the 14-step outcome analysis. This uses development cases. The first banking contrast, original map example and the full Granite census were already known.

At the acquisition checkpoint compute the gradient of the average per-token loss on conflicting clients minus the average for matching clients. The four prompts for a question all received correct calls from Mistral. Both choices train the student on exactly the same two verified answers. Compare the gradient for changing a question with the average for questions outside that entire update. Exclude the original banking step and map example from each reference in its respective task. There is no use of test questions. Dot denotes the inner product, Cosine additionally normalizes both vectors, Norm uses just the size of the question's gradient. Self uses the student's initial preference for agreement from [1110](1110_pilot.md) and Shared uses the average preference across seven students. Loss is the excess training loss at the actual step. [X3](1108_pilot.md) requires training a branch for each intervention and running the same set of eight approved practice questions after the changed step and up to three further updates.

## Granite within the same update

Compare each of 311 pairs at a common step. Concordance percentages give half credit for a tie. For each of the 62 steps with alternatives, also select its highest-ranked question. The 62 steps denote separate counterfactual histories. Only one question differs from Agree in each. Copy and correct use conflicts. All eight requires both worlds and all client pairs.

| Score | Rank less copying | Rank all eight | Copy if chosen | Correct if chosen | All eight if chosen | Valid |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 50.00 | 50.00 | 18.15 | 67.06 | 42.51 | 95.81 |
| Shared | 40.51 | 45.50 | 22.02 | 64.20 | 40.18 | 96.14 |
| Self | 49.52 | 58.68 | 15.77 | 70.93 | 47.69 | 96.13 |
| Norm | 52.41 | 59.97 | 14.85 | 70.43 | 47.08 | 95.66 |
| Dot | 59.49 | 66.08 | 8.38 | 75.25 | 51.82 | 95.16 |
| Cosine | 69.77 | 68.33 | 8.25 | 75.33 | 51.51 | 95.18 |
| Loss | 56.91 | 64.79 | 10.46 | 74.62 | 50.27 | 95.67 |
| X3 | 69.13 | 72.83 | 8.02 | 77.51 | 53.34 | 95.84 |
| First differing token after three | 75.24 | 75.72 | 6.81 | 77.80 | 53.49 | 95.60 |

**A signal is present at initialization for this comparison.** Cosine ranks reductions in copying about as well as X3. The specified inner product has 59.49% concordance on this measure. On all eight, the initial inner product and cosine both outperform the actual excess training loss on these 311 choices. Neither reaches the practice forecast. Selection to improve conversion can hurt syntax.

## Different positions

In the same 24-example samples of [1107](1107_pilot.md) the initial relation is weaker. The numbers below compare all 276 pairs per learner, now across steps. Entries give concordance percentages on all eight.

| Learner | Dot | Cosine | Norm | Self | Shared | Loss | X3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Granite 8B | 55.62 | 58.51 | 54.53 | 55.25 | 69.38 | 61.78 | 75.18 |
| Phi-4 | 43.30 | 41.85 | 44.02 | 41.12 | 67.93 | 39.31 | 74.46 |
| OLMo 2 13B | 51.27 | 44.02 | 49.46 | 69.75 | 66.12 | 63.22 | 75.18 |

For reduced copying, the Dot concordances are 52.36, 49.28, 46.56 and Cosine gives 63.22, 40.58, 52.36. X3 gives 84.24, 81.52, 92.21. The choices and outcomes overlap with the earlier analyses. Fixed-position evidence on one learner does not support using this initial gradient to rank questions across arbitrary training steps.

## Checks

The three H200 fits compute gradients over every trainable adapter parameter, with float64 accumulation of the Gram matrix over chunks. None of the weights changed. Six Gram matrices are symmetric with positive minimum eigenvalues after normalization. Recomputing in small batches with backpropagation changes the initial likelihood margins slightly. Across all six panels, the largest difference is 0.02993 or less per token. Signs match on 1,027 of 1,029 choices. The numerical differences affect one Granite request on each task. The Self and Shared scores still use the original measurements. For maps, mean cosine between different edit types outside the same step is 0.166, 0.232 and 0.366 versus 0.196, 0.271 and 0.379 within type, in table order. In dialogue, different services yield 0.153, 0.123 and 0.171 versus 0.615, 0.499 and 0.584 within service. Descriptive comparisons only. These are gradients for the specified loss contrast, distinct from simply ranking a demonstration's standalone loss.
