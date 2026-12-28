# Check a shuffled test

This folder includes two checks. One takes three choices per question and does not use grades. The other computes how much the evaluation procedure can change a specified model's chance of finishing first, using all its orders and every rival's correctness.

## Check one file

Use `python3 two_rechecks.py triples.json` with Python 3.10 or later. No external package is needed. Run `python3 two_rechecks.py` to verify its tail arithmetic. Run the file you received through a fixed model, or use the existing predictions. For each question draw two fresh independent uniform permutations of the original option indices **with replacement**. Keep the instruction, model, grader, precision, batching convention and answer extraction unchanged. Map the three chosen letters back to the **original indices** of the corresponding answers. Treat duplicate strings as different options with distinct indices. Save one JSON array containing one triple per question, with the original file first.

```json
[[0,0,2],[2,0,0],[0,2,1],[1,1,1]]
```

For example, questions one and two have a pair of equal responses. The second has a unique response on the received file. The last two do not enter the test. Conditional on the answer multisets, the number of original singletons on the split questions is binomial, with probability one third. The code computes two exact inclusive tails with integer arithmetic. The flag is set at the two-sided 5% level. To check all six models in a field, call `python3 two_rechecks.py my_model.json --models 6` for **each** model. Use the full field size even in the first call. This controls the chance of any false flag by the union bound.

This procedure assumes the file was supposed to sample uniformly and independently per question. It also assumes all three answers use the same response rule. Do not apply it to a hand-written test that makes no randomization claim. A flagged file can reflect a change in the response process or nonuniform draws. A non-flag cannot establish independence. The size guarantee applies to a model chosen in advance or to the corrected family of tests. Adjacent questions that share randomness can violate the null even if the dependence is innocuous. A released sampler with a recorded seed and exact file is a stronger basis for replication.

## Check the probability calculations

Use `python3 order_check.py arc_six.json --detail` with NumPy and Python 3.10 or later. `python3 order_check.py` checks every main table and archive digest. Add `--subset every` to check the unflagged and strict subsets. Run without `-O`. The terminal summary shows percentages for strict first place. The detailed output gives exact fractions delimiting the probabilities and thresholds in questions, including the leads of at least one and two percentage points. The printed bounds concern a fixed set of questions and model responses. They are not confidence intervals.

The archive contains unordered frequency and grade histograms. It provides neither question text nor coordinates for recovering a particular benchmark order. Within each question the first field of a record gives the number of permutations on which the designated model chose that answer. The second is a bit mask of binary credit, from the lowest bit in roster order. The third gives the number of permutations with that pair of values. Each group consists of a multiplicity of identical questions under this summary, a flag for potential wording issues, a flag for any tied best logit, and the unordered histogram. The label `clean` drops either flag. A change of instruction uses the original answer counts and the new grades. The clean subset always uses the flags in the grades file.

The verifier reconstructs the top two thirds by frequency, sharing mass at tied values, with the remaining third on the other branch. It checks normalization and that each choice is exactly uniform after averaging. It sums probabilities for each integer difference against a rival using a nonnegative dynamic program, rounding coefficients down at each step. All missing mass is counted against the result. A union bound below and the most restrictive pair above bound sole first place. On a common coin, combine the endpoints **after** the bounds are taken for each branch. It checks the separate integer-polynomial calculations against these enclosures for all reported precision digits. An exact variance calculation against the highest-mean rival gives the upper bound under pairwise independent questions. The verification starts from tables, not neural inference.

### Evaluate another fixed table

```python
from order_check import compress, audit
# Each element has the target's original answer identities for all orders,
# then a binary matrix with the same order index and one column per model.
data = [
    ([1,1,1,1,2,2], [[1,1],[1,0],[1,1],[1,1],[0,1],[0,1]]),
    ([0,0,1,1,1,1], [[1,1],[1,1],[0,1],[0,0],[0,0],[0,1]]),
]
hist = compress(["model A","model B"],0,data)
print(audit(hist))
```

Every order must be included once for each question, with three, four or five answer options. Every model in the field must use the same presentations. Choose the model to study in advance. The verifier does not choose a beneficiary. Use only permitted model outputs. This example illustrates the API, with no empirical claims.

## Data scope

The six-model field in order is OLMo 3 7B, Qwen3 8B, Qwen3 14B, Mistral Small 24B, Granite 3.3 8B and OLMo 3.1 32B. The ten-model field adds Qwen2.5 7B and 14B, Phi-4 and Gemma 4. The designated model is Mistral Small throughout. `arc` means ARC-Challenge, `openbook` means OpenBookQA, `csqa` means CommonsenseQA and `mmlu` means 25 questions per MMLU subject. The full MMLU file includes that subset. The original procedure and the challenge samplers have identical expected scores for every model. They differ in which model is likely to win on one test.

## Verify power or restrict the audit to a random sample

Run `python3 partial_power.py arc_six.json openbook_six.json mmlu_six.json csqa_six.json`. The program operates on frequency histograms of the same model used to design and check the file. It ignores all grade data. It integrates out the independent inclusion of each question, all fresh permutations and the shared random state. It uses the same count recurrence as the paper, with a second derivation of its inputs. It also checks all three-option answer tables. Use `--out results` to save the full records. The scale for probabilities is a trillion. Two integers enclose each probability. The column named single uses the unadjusted test of the designated model. The column named roster tests that model with a correction for the size of the roster.

For an actual partial audit, decide the budget before seeing the answers. With `n` questions and a desired average of `k` checks, keep each with probability `min(k/n,1)` using fresh independent draws. Run the original three-answer procedure only on those questions, ignoring all others. An empty sample or one with no split triples never flags. The sample size is random. With stored predictions this requires two additional model calls per retained question. A repeated audit of the same file with different subsets can increase false alarms. Prespecify one test or correct for the number attempted.
