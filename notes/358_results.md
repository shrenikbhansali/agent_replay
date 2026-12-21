# A list can help and hurt two students

[Design](358_transfer_pre.md) · [Linear recipient](357_results.md) · [Nonlinear recipient](../src/messagelm.py) · [Grading](../src/messagegrade.py) · [Paired analysis](../src/roleeffects.py) · [Tables](../src/repeat361.py)

A 7B collector solves TaskBench menus in four blocks, using the bit of outcome feedback on each request. At the end it can teach from the verified subset alone. The agent chooses a list of 1,536 comparisons to practice. All six lists use the same dictionary. Joint B and Joint P try to teach the parameters of all three components using the fit to both outcomes and to positives only, respectively. W targets the B model readout alone. R targets its harness alone. Uniform samples a comparison with replacement. Request samples a request uniformly then a comparison on it. All six are passed to a **different learning rule**. A fresh OLMo-2-Instruct updates LoRA weights in attention and MLP layers from all the comparisons, after paired reshuffling. It uses one fixed decoder without the teacher's learned priorities. This pilot uses seed 3581.

| Student | Joint B | Joint P | W | R | Uniform | Request | Joint B − request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/roles358_h_diff.csv) | 25.32 | 22.93 | 29.82 | 26.72 | 31.08 | 32.21 | -6.89 [-10.15, -3.70] |
| [7B HF](../results/skills/graphs/roles358_h_diff.csv) | 40.65 | 40.79 | 46.27 | 40.23 | 39.80 | 39.10 | 1.55 [-1.15, 4.28] |
| [1B MM](../results/skills/graphs/roles358_m_diff.csv) | 30.25 | 35.10 | 28.87 | 40.88 | 38.57 | 36.72 | -6.47 [-11.50, -1.35] |
| [7B MM](../results/skills/graphs/roles358_m_diff.csv) | 64.43 | 63.28 | 64.43 | 55.20 | 55.43 | 56.35 | 8.08 [3.94, 12.35] |

| Student | Tools | Links given tools | Tool share | Link share |
| --- | ---: | ---: | ---: | ---: |
| [1B HF](../results/skills/graphs/roles358_h_diff.csv) | -12.94 [-16.89, -9.04] | -1.27 [-3.73, 1.13] | -7.10 [-10.12, -4.12] | 0.21 [-1.12, 1.55] |
| [7B HF](../results/skills/graphs/roles358_h_diff.csv) | 4.08 [1.52, 6.73] | -1.83 [-4.45, 0.84] | 3.16 [1.19, 5.20] | -1.62 [-3.35, 0.07] |
| [1B MM](../results/skills/graphs/roles358_m_diff.csv) | -20.55 [-25.94, -15.22] | 8.78 [5.03, 12.56] | -12.24 [-16.28, -8.16] | 5.77 [2.84, 8.76] |
| [7B MM](../results/skills/graphs/roles358_m_diff.csv) | 0.69 [-2.31, 3.65] | 7.16 [3.24, 11.11] | 1.15 [-1.26, 3.60] | 6.93 [3.55, 10.37] |

| Domain, 7B − 1B | Whole effect | Tool share | Link share |
| --- | ---: | ---: | ---: |
| [HF](../results/skills/graphs/roles358_h_diff.csv) | 8.44 [4.39, 12.59] | 10.27 [6.78, 13.92] | -1.83 [-3.88, 0.21] |
| [MM](../results/skills/graphs/roles358_m_diff.csv) | 14.55 [8.06, 21.03] | 13.39 [8.64, 18.11] | 1.15 [-3.32, 5.67] |

The first table reports exact workflow success on development. The next table decomposes the change between Joint B and Request. The first two columns give separate changes in the incidence of selecting the correct tools and linking correctly **when given the correct tools**. The exact success indicator is their product. Multiply the paired change in each indicator by the mean of the other indicator across the two lists for each question. This splits the exact effect into the last two columns. It is an arithmetic decomposition with no counterfactual assumptions about training. The final table subtracts the effect for the smaller model from that for the larger model on the same tasks. Intervals bootstrap tool sets, conditioning on the fixed training log, list and optimizer randomness. No adjustment for exploratory contrasts. Units throughout are percentages and percentage points.

### Findings

On multimedia, the change improves conditional link judgments by 8.78 points for the 1B model and by 7.16 points for 7B. The smaller model loses 20.55 points on tool selection. Its overall change is negative while the larger model improves. On HF the Joint B change also harms 1B, with little evidence of a benefit at 7B. The size interaction remains positive. The list selected to teach only the program reaches 40.88% at 1B on multimedia. The list selected for the weights reaches 46.27% at 7B on HF. An optimized list for one recipient can give a misleading estimate of its teaching value for another recipient, even when they share a base model.

The lists have different role allocations, training tokens, unique coverage and repetition. [Study 361](361_quota_pre.md) controls the role schedule and measures sensitivity to optimizer seeds. A size change also changes the pretrained checkpoint and tokenizer behavior can differ across families. This pilot does not identify a universal size law. The two studied sizes share the same training token counts on each list.
