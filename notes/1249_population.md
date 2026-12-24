# Three interchangeable labels with the same training counts

[Design](1249_pre.md) · [Worker](../src/modes1249.py) · [Reporter](../src/report1249.py) · [Public recomputation](../src/roles1249.py)

The three-mode preflight succeeded separately on each training collection and tokenizer. Every fit uses the original [512 verified triples](1241_inventory.md), six ordered pairs and three label values in each of 512 steps. This gives 9,216 presentations. Changing the label on any training or test prompt changes exactly one token. We verified that deleting the mode line restores every original deployment input. The maximum input counts below refer to the longest of the six tagged displays, before adding the 256 or 384 decoding budget.

| Student | Training | Prompt tokens | Supervised tokens | Longest test prompts | Protocol check |
|---|---|---:|---:|---|---|
| OLMo | Spider | 3,045,888 | 259,704 | Spider 950, BIRD 1,891 | [7952439](../results/program/1249/check_o37_sql.json) |
| Qwen | Spider | 3,092,526 | 262,944 | Spider 954, BIRD 1,947 | [7952440](../results/program/1249/check_qwen3_sql.json) |
| OLMo | GSM8K | 3,182,040 | 959,916 | GSM8K 892, SVAMP 662 | [7952441](../results/program/1249/check_o37_math.json) |
| Qwen | GSM8K | 3,529,068 | 1,104,630 | GSM8K 921, SVAMP 724 | [7952463](../results/program/1249/check_qwen3_math.json) |

In all three rotations the entire set of ordered display–answer records is identical after removing the tag. Each tag occurs with each ordered display once and with each target twice, per question. Each three-way assignment is distinct. Each fit copies a displayed target 6,144 times. We enforce the same sorted sequence lengths in every step. Actual padding, initialization and fitted parameter digests will be checked in the deployment reports.

| Benchmark | All | Sole success with both present | Neither correct | Neither correct with two usable proposals | Both invalid |
|---|---:|---:|---:|---:|---:|
| Spider | 1,034 | 305 | 202 | 112 | 8 |
| BIRD | 1,534 | 457 | 816 | 228 | 275 |
| GSM8K | 1,319 | 87 | 66 | 40 | 6 |
| SVAMP | 1,000 | 42 | 34 | 21 | 5 |

Job 7952585 placed identical original responses into all cells to check for zero contrasts, along with known directional responses, a fallback test and paired interval checks. All prior prompts fit under every tag in both students. The two-invalid fallback faces a particularly low ceiling on three of the four datasets. Even correcting all eight Spider cases could add at most 0.77 points over failing on that branch. Correcting all 275 BIRD cases would add 17.93. This opportunity depends on the validity criterion and the current solver pair.
