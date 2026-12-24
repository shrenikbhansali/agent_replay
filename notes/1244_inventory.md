# External preferences, before scoring

[Design](1244_pre.md) · [Screening ledger](../results/program/1244/inventory.json) · [Independent repeat](../results/program/1244/checked.json) · [Source pins and enrollment](../src/bench1244.py) · [Student and controls](../src/audit1244.py)

## Which comparisons fit?

Two independent CPU runs 7951053 and 7951068 read the same three frozen releases. The first attempt at enrollment caught a reused nominal identifier before producing a ledger. There is one excess row over unique IDs in RewardBench and 40 in RewardBench 2. The hash for each example therefore binds the release row offset as well as the supplied ID. We remove shared normalized questions across panels, restrict to one retained row per question within each panel, and screen against all 2,991 question identities in the training and ranking data from Study 1232. Exact screening leaves paraphrases possible.

| Panel | Starting pool | Cross-panel | Repeated | Empty, reserved or identical | Token boundary | Too long | Kept | Unvisited |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RewardBench | 2,538 | 5 | 32 | 5 | 55 | 4 | 768 | 1,669 |
| RewardBench 2 | 1,865 | 8 | 0 | 0 | 0 | 98 | 768 | 991 |
| Arena, decisive | 34,297 | 70 | 1 | 4 | 0 | 26 | 768 | 33,428 |
| Arena, tied | 15,641 | 47 | 0 | 2 | 0 | 8 | 256 | 15,328 |

The first pool excludes 447 PRM comparisons. The two Arena pools omit 7,539 multi-turn or non-singleton rows from the 57,477 released entries. Of the 1,515 question identities in multiple panels, only those visited before each cap contribute to the exclusions above. The two-tokenizer maximum is 2,299 tokens, below the 2,304-token limit. Each of these **2,560** questions is used unchanged in two generative interfaces and one explicit judgment.

## Counterbalancing and checks

Candidate ID and display position vary independently, giving four judge inputs per question. The held-out response ranking gives two inputs with two continuations each per wording. The first synthetic preflight caught an indexing error when the second stored candidate was designated as the reference. This was repaired before any real student scoring. CPU tests 7951162 and 7951163 verified all 2,560 cases with artificial judges who always pick the first position, the last position, ID 1, both equally, or the designated reference. They also verified both complete targets, order invariance of target tokens and all rendering boundaries. A second implementation decodes the ID assignments directly from each pair of logits and checks the pointwise values before analysis.

These are preferences from [RewardBench](https://huggingface.co/datasets/allenai/reward-bench), [RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2), and [Arena](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k). They can measure an effect of the training rule even when neither candidate is objectively right. The pairwise subset has a different use and weighting from an official leaderboard.
