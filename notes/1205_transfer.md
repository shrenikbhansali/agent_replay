# 1205 · Strong advice changes the value of learning to revise

[Predictions](1205_pre.md) · [Forecasts frozen before grading](../results/program/1205/forecast.json) · [Provenance and paired data](../results/program/1205/first.json) · [Analysis](../src/report1205.py). Job 7936328. Development evidence with one fit seed and fixed advisers.

We tested five new advisers on the same 1,063 Spider and 294 BIRD questions. The OLMo 3 7B and Qwen3-8B students had only seen proposals from those two smaller models in their Spider practice. The new advisers supplied no training examples. Each student reproduced the weights of [Study 1200](1200_both.md) exactly. The two complementary fits at one dose receive both solutions for each question **across fits**. The [single-student control](1208_pre.md) checks that distinction separately.

### Both students copy less. Only one improves on average.

Each entry is the change in percentage points when exchanging two successful answers on 298 of 768 questions, from the original dose of zero. Copying means exact agreement after parsing. Execution compares query results on one database, using the development guard and strict metric. Average the two complementary fits on each request and weight the five advisers equally.

| Corpus and learner | Change in copying [95% interval] | Change in accuracy [95% interval] | Rank correlation of advice accuracy with change | Slope |
|---|---:|---:|---:|---:|
| Spider, OLMo | −60.90 [−63.81, −58.10] | −2.56 [−5.22, −0.27] | −1.00 | −0.65 |
| Spider, Qwen | −28.80 [−30.56, −27.06] | +3.05 [2.05, 4.08] | −0.90 | −0.47 |
| BIRD, OLMo | −78.13 [−81.51, −74.11] | −4.52 [−6.86, −2.26] | −1.00 | −0.63 |
| BIRD, Qwen | −38.20 [−41.46, −34.61] | +2.72 [1.95, 3.53] | −1.00 | −0.44 |

The association is descriptive, with just five advisers in each row. A slope of −0.65 means ten more points of adviser accuracy goes with a 6.5-point smaller gain from changing the pairing. It does not identify a causal effect of raising accuracy. Formatting, which questions an adviser solves, and the affinity between student and adviser also change. The intervals come from 10,000 database draws conditional on these advisers, training examples and student weights.

| New adviser | Spider alone | OLMo change | Qwen change | BIRD alone | OLMo change | Qwen change |
|---|---:|---:|---:|---:|---:|---:|
| Granite 3.3 8B | 61.05 | +4.89 | +9.50 | 29.93 | +3.74 | +10.03 |
| OLMo 3.1 32B | 72.72 | −2.35 | +1.79 | 38.78 | +0.17 | +3.40 |
| Phi-4 14B | 71.31 | −2.12 | +2.78 | 47.96 | −6.97 | +0.85 |
| Mistral Small 24B | 77.14 | −4.28 | +0.38 | 52.04 | −8.16 | +0.34 |
| Gemma 4 12B | 81.00 | −8.94 | +0.80 | 52.38 | −11.39 | −1.02 |

The advisers’ standalone columns report the accuracy of executing the proposed query directly. For example, with Mistral advice on BIRD the Qwen student drops 23 points of copying. Its success rate on 153 correct drafts falls by 1.63 points, while it fixes 2.48% of 141 erroneous drafts. The net gain is only 0.34 points. Edited text alone is a poor measure of whether an agent improved.

### A partial forecasting result

The four predictors were fixed in advance. Each forecasts the accuracy change using two old advisers on Spider. The accuracy-only and conditional forecasts also use the grades of the **new draft proposals**, so neither is an online solution for unlabeled requests. The conditional predictor separates proposals by execution status and by whether the initial unaided model solved the question.

| Mean absolute error in points | All 20 | Spider | BIRD |
|---|---:|---:|---:|
| No change | 4.20 | 3.78 | 4.61 |
| Student-specific Spider mean | 5.86 | 5.35 | 6.37 |
| Adviser accuracy only | 6.72 | 3.41 | 10.03 |
| Conditional | 4.30 | 2.02 | 6.58 |

The conditional rule gets 16 of 20 directions right. Its mean absolute error is 1.56 points lower [1.05, 2.12] than the prespecified constant comparator, satisfying that specific prediction. It falls behind predicting zero change on the full comparison and behind both simple baselines on BIRD. Our current evidence supports an ordering within a corpus and a transfer limitation across corpora. It does not support a calibrated cross-task law or an intervention that always improves accuracy.

The five model manifests are [Granite](../env/gr8.json), [OLMo](../env/o332.json), [Phi](../env/phi14.json), [Mistral](../env/ms24.json) and [Gemma](../env/gemma412.json). The new comparisons use bx185–192, bx201–202 and bx206–209. No benchmark development or test request was used in this training-source comparison.
