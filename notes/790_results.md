# Comparing two implementations on both accelerator types

20 December 2026, 23:38 UTC · [Original observation](783_checks.md) · [Numerical control](../src/numerics790.py) · [H100](../results/program/790/olmo7/1/H100_7855942.json) · [H200](../results/program/790/olmo7/1/H200_7855934.json)

The unmodified 7B household learner did not reproduce byte for byte in the new training code. We took each of five frozen starting points from the first curriculum. We ran the original training function and the new loss-recording function with uniform weights twice on each device type. Each reset matched its saved tensors before practice. Order alternated across the five transitions. Both functions saw exactly the same token IDs in every batch. No games were scored in this control.

Measure Euclidean distance between two final adapters divided by the norm of the original update at that transition. Below are medians in percent, with the range across the five starting points and available comparisons. The original run used H200. The new uniform copy used H100. The 40 additional fits are short repeats of the 32-step updates. Comparisons share starting points and models and serve as diagnostics.

| Pair of final adapters | Repeat on H100 | Repeat on H200 |
|---|---:|---:|
| Same function twice | 0.37 [0.00, 3.80] | 0.43 [0.00, 3.21] |
| Original versus new function on same device | 0.45 [0.00, 5.79] | 0.48 [0.00, 2.83] |
| Against saved original H200 result | 5.71 [5.16, 8.14] | 0.41 [0.00, 2.68] |
| Against saved uniform H100 copy | 0.78 [0.00, 5.61] | 5.71 [5.15, 7.10] |

The difference follows the GPU type much more closely than the training function. Same-device repeats of the *same* function still vary. The results are compatible with low-precision numerical variation and nondeterminism. They do not isolate a single low-level kernel or prove a cause. All comparisons between 784 copies use H100. Keep the independent pre-update weights exactly matched. Use the original chain as a diagnostic for how often different computations change the outcome in the simulator. Report small effects accordingly.
