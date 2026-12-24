# Two natural training histories and two ranking tests

[Protocol](1232_pre.md) · [First construction](../results/program/1232/inventory.json) · [Replay](../results/program/1232/enrolled.json) · [Earlier release audit](1231_results.md)

Before fitting we ran the complete enrollment twice (7948004 and 7948173) and checked both assignment rules under OLMo and Qwen tokenization (7948292 and 7948293). Both passes use the original scores and stored responses. No learner results were available for this task.

| Training population | Questions | Unique maximum | Multiple maximum texts | Different first and last maximum | Offers per record |
|---|---:|---:|---:|---:|---|
| H4 / UltraFeedback | 1,024 | 735 | 287 | 286 | 4 throughout |
| PRM800K phase 2 | 1,024 | 341 | 683 | 683 | 2 to 5, with 885 five-way |

All original H4 targets in the selected training history agree with the output of the First collector on the original list. In PRM800K none of the displayed first entries in the **original** list is top rated on the selected training tasks. The first acceptable continuation can thus occur in the middle. This makes the assignment quite different from a rule of always copying the first position. All available continuations remain in context. No grades or future steps appear there.

## Enrollment

- Normalize the question with Unicode NFKC, case folding and whitespace collapse. Exclude questions appearing in both sources on the same split. Use just one item per normalized question in the order of a hash of corpus, split, row index and PRM step number when applicable.
- Build a screen with 20,372 distinct normalized requests from the two held-out collections and all seven SQL, arithmetic and multiple-choice evaluation populations. Drop a training record for an exact normalized field match. Also check for complete test questions of 32 or more characters inside any single training field. Two H4 and eight PRM records encountered in the enrollment order triggered the screen. This does not exclude paraphrases, cross-field matches, or contamination during pretraining.
- Require complete texts, no embedded special tokens and consistent ratings for any identical text. Require both displays and all possible targets to fit the joint token budget. Stop after 1,024 eligible requests from each source. Among H4 training records visited in hash order, 296 others failed the cap, two failed the text requirement and 26 had inconsistent ratings. On PRM, 78 repeated problems were skipped. The two tie densities follow from these enrollment rules.
- Test each history on **649** held-out H4 and **294** PRM problems with a unique highest score and a lower-scoring competitor. These are selected from the test splits with one retained comparison per question. Rank both continuations under both orders, with the candidate lengths and boundaries independently checked. In stored order the preferred one comes first on 321 and 98 questions respectively. Evaluate both orders equally. Results concern these selected pairs of responses.

## Token totals

Each source contributes 4,096 supervised presentations in 512 optimizer steps per learner. Counts below are unpadded. First and Last use identical inputs per slot and exactly the same supervised token sequences as a multiset within each question and update.

| Student | Source | Input tokens | Supervised tokens |
|---|---|---:|---:|
| OLMo | H4 | 3,834,572 | 816,988 |
| OLMo | PRM | 2,087,472 | 164,964 |
| Qwen | H4 | 3,869,856 | 823,322 |
| Qwen | PRM | 2,159,880 | 170,958 |

The ranking preflight also replaced the losses with hypothetical values favoring the first position, the second position or neither, and checked direction and scale. Held-out ranking scores and free-generation success will be kept separate.
