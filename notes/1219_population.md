# Training examples and evaluation populations for the tie experiment

24 December 2026 UTC · [Protocol](1219_pre.md) · [Eligibility code](../src/cohort1219.py) · [Generator](../src/ties1219.py) · [Analysis](../src/report1219.py)

The two independent CPU builds, jobs 7941278 and 7941302, agree on the complete ordered inventory. Of 1,990 training questions, 80 used the excluded Formula 1 database and one repeated a normalized evaluation question. Both proposals failed on 424 of the remainder. Three had only one complete proposal. That leaves 1,482 training questions from 58 databases. No rounding was needed.

| Result in training | Questions | Policy can change which target is used |
|---|---:|---|
| Only OLMo passes | 111 | No |
| Only Qwen passes | 448 | No |
| Both pass with identical queries | 220 | No |
| Both pass with distinct queries | 703 | Yes |

Each optimizer step includes both orders twice for each of two questions. In the 2,812 presentations of distinct ties, First always takes the first program, Last always takes the second and Equal takes each 1,406 times. OLMo and Qwen supply the same number of individual target programs **across the three policies**, including the genuine imbalance from the 559 unique winners. Every one of those unique-winner decisions is supervised in precisely the same way across policies.

CPU checks 7941312 and 7941320 verified the training inputs and order, target tokens within each question and identical unique winners across all three policies at the first seed. Every fit has 5,928 training examples and 741 steps. For OLMo there are 2,154,076 input and 171,106 supervised tokens, for Qwen 2,184,200 and 173,116. Both tokenizers fit every evaluation question under both display orders without exclusions. The precedence choice is made after the two real drafts have been checked.

* SQL uses every Spider and BIRD development question with [the same 762 conflicts](../results/program/1218/population.json) as 1217.
* For cross-task transfer the secondary analysis uses 87 GSM8K and 42 SVAMP conflicts. In 42 and 15 respectively, the correct draft came from OLMo. The last-number calculation is shown both as originally specified and with SQL-like outputs screened out in the readable-answer analysis. A strict final-line sensitivity is required before attributing a result to numerical transfer. The full raw parse is especially important for quantifying failures after changing domains.

The [independent inventory receipt](../results/program/1219/population_checked.json) commits to all training keys, decisions and both conditional subsets. The private local inventory can be reconstructed with the enrollment script from the original solver outputs. SHA-256 of the ordered training keys with their success indicators and categories is `349a65f6d7dccb09c9e6a90e9f8ca5dbd83844c61c395362a4f7b557f1a54d6f`.
