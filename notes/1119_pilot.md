# Which part of the checkpoint carries the exception?

[Design](1119_pre.md) · [optimizer and trajectories](../src/adam1119.py) · [independent verification](../src/report1119.py) · [original exchange](1106_pilot.md). Development. A and O denote Agree and One. At step 18 they differ only in which approved prompts contribute loss for the very same two correct responses. After step 18 a checkpoint contains both the adapter parameters used for inference and AdamW's state. Exchange these within an architecture and process the **same** remaining 45 steps. AO has A's weights with O's optimizer state. OA has O's weights with A's optimizer state.

## Granite 8B

[7894199](../results/program/1119/granite.json). Initial study, one of seven. The gradient norm of the whole batch before clipping at the changed step is 0.00242 in A and 1.07461 in O. The two complete controls regenerate the earlier trained parameters, loss trace and all 1,600 actions exactly. Each new run restores a deep copy of both moment tensors and the step counter for every trainable parameter. For each fixed set of weights both the first common loss and gradient norm after the change are identical across optimizer sources. We give percentages below.

| Time | Weights | Optimizer | Copy on conflict | Correct on conflict | Exact other image | Valid | All eight |
|---|---|---|---:|---:|---:|---:|---:|
| At step 18 | A | either | 46.50 | 41.88 | 44.13 | 97.19 | 13.5 |
| At step 18 | O | either | 33.38 | 52.38 | 31.13 | 96.63 | 22.5 |
| At step 63 | A | A | 66.00 | 27.38 | 66.00 | 98.38 | 7.5 |
| At step 63 | A | O | 6.25 | 78.63 | 6.25 | 96.63 | 49.5 |
| At step 63 | O | A | 52.38 | 38.88 | 52.38 | 97.81 | 14.5 |
| At step 63 | O | O | 5.00 | 80.13 | 5.00 | 96.69 | 52.0 |

The immediate reduction in coordinate copying is 13.13 [10.75, 15.63] points. The final one is 61.00. Starting from the exact same A language model, changing **only the optimizer state** lowers final copying by **59.75 [55.63, 63.88] points** and raises all eight by **42.00 [34.50, 49.50]**. Averaging both paths through the four combinations assigns 53.56 of the 61 points to optimizer state and 7.44 to parameters. This is an intervention at a chosen instant with responses measured later, on one specific training schedule. The two altered states can be outside a trajectory produced by ordinary training. They are not stated to be plausible defaults for users.

The primary comparison is a seven-learner mean. [Liu and Li](https://arxiv.org/abs/2608.19762) already analyze the delayed influence of a minibatch through AdamW, including explicit swaps of parameters and moments in their [paper, Tables 8 and 12](https://arxiv.org/pdf/2608.19762). Our question is whether **the pairing of two verified prompts** changes actual locations returned by an instruction model after many updates. No novelty claim for the intervention itself.

## Three learners

[7894256](../results/program/1119/three.json). Averaging Granite 8B, Phi-4 and OLMo 2 13B equally, the single change in prompt pairing reduces copying immediately by 13.63 points and after the next 45 identical updates by 45.71. AA copies on 49.13% of conflicts, AO on 3.75%, OA on 35.92%, OO on 3.42%. The optimizer-state contrast at unchanged A parameters is **45.38 [43.33, 47.38] points** less copying and **26.00 [22.33, 29.67] points** more all-eight success. Validity falls 4.56 points. Individual copying reductions are 59.75, −0.375 and 76.75. With both parameter settings weighted equally, swapping only the state accounts for 38.94 [36.92, 40.94] points, while swapping only the parameters accounts for 6.77 [6.10, 7.46]. The corresponding all-eight changes are +25.00 and +1.33.

On OLMo 2 13B, the step-18 gradient norms before clipping are 1.529 and 1.636. Both are clipped, unlike Granite. At fixed A weights, the normalized conditional log probability of selecting the correct conversion on the practice probes is −12.55 before processing the next step. After three identical updates it is −11.51 if continued under A state, −3.99 if given O state. On Phi-4 both gradient norms are near zero and the two conditional curves stay close. A [restart test](1122_pre.md) separates sensitivity to training resumption from the explicit exchange of AdamW state.
## All seven learners

[Seven-model report](../results/program/1119/seven.json) CPU 7895813, with the intermediate probes, training and adapter identities and hashes. Each cell in this table averages seven fitted models. Copy and exact opposite images are restricted to conflict, denoted X. M is correct pixels on agreement. All eight requires every image for the given region pair. Step 18 denotes immediate evaluation. AA through OO use another 45 identical training batches with the specified weights and AdamW states, respectively.

| Source | Copy X | Opposite X | M | Correct X | Valid | All eight |
|---|---:|---:|---:|---:|---:|---:|
| Step 18 Agree | 47.68 | 47.27 | 99.50 | 48.09 | 98.74 | 29.93 |
| Step 18 One | 33.43 | 33.05 | 99.52 | 60.36 | 98.02 | 38.93 |
| AA | 50.07 | 50.00 | 99.79 | 45.23 | 98.60 | 28.64 |
| AO | 13.68 | 13.57 | 99.66 | 74.71 | 96.23 | 54.64 |
| OA | 36.43 | 36.36 | 99.79 | 56.68 | 97.86 | 36.50 |
| OO | 13.21 | 13.11 | 99.75 | 74.80 | 96.28 | 54.00 |

**Primary criterion met.** Holding the Agree weights fixed at step 18, using only the other optimizer state lowers final copying by **36.39 points [35.29, 37.46]**. The change in all-eight success is +26.00 [23.64, 28.36]. In the same order as the report, copy reductions are +94.00 OLMo 3 7B, +59.75 Granite, +2.75 OLMo 2 7B, +76.75 OLMo 2 13B, −0.375 Phi-4, +20.875 Mistral Small, +1.00 OLMo 3.1 32B. Three learners drive the mean and six signs are positive. For One weights the reduction is 23.21 [21.73, 24.70]. The interaction on the reduction scale, effect at Agree weights minus effect at One weights, is 13.18 [12.16, 14.18]. The immediate reduction of 14.25 [13.41, 15.11] grows to 36.86 [35.73, 37.93] without crossing.

Averaging over both paths assigns 29.80 points [28.60, 30.98] to the moments and 7.05 [6.57, 7.54] to parameters. For all-eight success the split is 21.75 and 3.61. These interventional averages are specific to these four runs per model. The experiment is motivated by existing work on minibatch perturbations, as detailed above. No claim that learning in general resides mostly in AdamW, or that one could swap states across different models.
