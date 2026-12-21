# What the two aids can do before the new comparison

21 December 2026 · [Plan](886_pre.md) · [Prompt code](../src/support886.py) · [512 decisions per domain](../results/program/886/olmo7/checked.json) · [Second tokenizer](../results/program/886/olmo1/checked.json)

A command in an episode that eventually succeeds can be ineffective. [Preflight 7860535](../logs/ed-aids886-7860535.log) stopped on a check I added requiring every teacher action to appear in the current menu. That is not true of 10 of the 1,172 household commands in approved trajectories. These are location decisions. Five occur in the fixed sample of 512. Their [original simulator records](../src/record531.py) correctly preserve the menu flag. The [initial guard](../logs/support886.7860535.py) failed before writing either manifest. The revised test checks both the exact parsed command and equality to the recorded flag, including negative flags. No resampling, label changes or repairs were made. [CPU 7860546](../logs/ed-aids886v-7860546.log) passed for both model sizes.

| Domain | Episodes represented in the 512 | Rule suggests | Suggestion equals demonstrator | Maximum prompt tokens |
|---|---:|---:|---:|---:|
| ALFWorld | 115 | 265 | 255 | 1,564 |
| BabyAI | 184 | 37 | 33 | 640 |
| WebShop | 153 | 396 | 392 | 1,735 |

The advice is computed from an earlier program that never saw the goal fold. The advice and historical demonstrations come from the same four folds. Each eligible observation yields four distinct prompts. No memory truncation beyond the common 900 characters per demonstration was needed for the selected practice records. We test equality of the combined token multisets at the record level and equal support counts, positions of the example blocks and logical lengths by step. The weight learner receives 64 distinct earlier decision IDs per installed domain in direct replay. The rule programs and retrieval index use the larger external episode bank.

| Order | Logical inputs | Target tokens | Padded range across histories |
|---|---:|---:|---:|
| Household, grid, shopping | 3,386,835 | 37,914 | 3,875,362–3,879,026 |
| Grid, shopping, household | 2,651,651 | 38,066 | 3,133,784–3,138,665 |
| Shopping, household, grid | 3,346,859 | 45,146 | 3,811,414–3,815,575 |

The amount of prior practice depends on the order. Schedules give exactly the same logical cost within an order. Padding can vary because the length of an individual presentation changes. The initial release is shared within an order. No new evaluation trajectory has supplied a training action.

[Replay test 7860595](../logs/ed-fixture888-7860595.log) kept the actions from the first batch of the earlier 7B uniform reader in each domain. It changed all 1,490 prompt digests to the new rendering. All 390 household decisions (24 games), 758 grid decisions (112 games) and 342 shopping decisions (48 games) reproduced the recorded commands, legal flags, state transitions and terminal scores in two simulator passes. This checks the evaluation plumbing. None of these decisions were generated under the new prompts.

[Analysis test 7860616](../logs/ed-planted889-7860616.log) exercised a synthetic perfect crossover, variable cluster sizes, rotating best displays and all prior control files. In the synthetic design a fixed display chosen per fit in hindsight scores two thirds, while the known domain and release would permit perfect routing. This distinction is the reason to compute the extrema after averaging across domains.

The 536 control files on these exact frames give an important warning about model size.

| Domain | Hand-coded demonstrator | 7B before practice | 7B joint command practice | 1B joint command practice | Games |
|---|---:|---:|---:|---:|---:|
| ALFWorld | 117 | 5 | 101 | 4 | 120 |
| BabyAI | 192 | 158 | 203 | 196 | 336 |
| WebShop | 152 | 0 | 77 | 29 | 384 |

These are completions. Joint practice here is study 535's uniform control with one budget across three domains. It differs from the new continual program. A 1B household effect could be hard to see if most trajectories already fail. Report any floor explicitly. Room- or query-disjoint subsets contain only 12 household and 75 shopping games. The grid subset with a new exact mission has 49 games.

### Reconstructing actions

A [CPU fixture](../logs/ed-fixture888-7860595.log) passes 1,490 earlier decisions through the new renderer on the first batch in each domain. The [first active pilot](../logs/ed-live8881HRG0-7860687.log) is the 1B balanced HGS agent on BabyAI. A [separate verifier](../logs/ed-check8881HRG0-7860689.log) reproduced all 8,985 actions over 336 games played with four displays. All transitions, prompt digests, generated tokens, reward and stopping checks are required for a release. Score comparisons only after the order is complete. Slurm accepted the submission even though the local client timed out. I recovered the [command](../logs/cl_live888a_commands.txt) from scheduler accounting and verified the original job ID before continuing with the other two environments.

### Three-domain control

The history starting with household, then grid and shopping is verified across all four displays at 1B. This is the R control. Verification covers all 3,360 rollouts over 840 distinct games, one per display and game. They contain **36,968 model decisions** across [household](../logs/ed-check8881HRH0-7860693.log), [grid](../logs/ed-check8881HRG0-7860689.log) and [shopping](../logs/ed-check8881HRS0-7860694.log) environments. Household contributed 20,130, grid 8,985 and shopping 7,853. Decisions include invalid commands and paths that do not solve the task. A separate [7B grid run](../logs/ed-check8887HRG0-7860759.log) has 8,651 decisions. No comparison across treatments has been made from these control paths.
