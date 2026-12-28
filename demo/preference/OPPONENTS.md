# Would the same answers rank two scorers differently?

A test builder has four answers to a question, with recorded grades $A \ge B > C \ge D$. They need two comparisons. Two options are $M=(A>C,B>D)$ and $N=(A>D,B>C)$. Both use the two best answers as winners, the two worst as losers, and every answer exactly once. If $A=B$ or $C=D$, even the two pairs of grades are identical up to order.

For a scalar scorer, **the average signed margin is identical under M and N**. Accuracy can change by as much as 50 percentage points on this prompt. To see it, give A, B, C and D the scores 4, 2, 3 and 1, respectively. M scores two correct decisions. N scores one.

## Try it offline

From this directory, run `python3 opponents.py --demo` and `python3 -m unittest test_opponents`. No model or network is needed. Supply local scores with `python3 opponents.py --scores file.jsonl`. Each line contains four finite values for each field, in corresponding answer order. Both model scores and grades must have larger values for better answers. Lengths are positive integer token counts.

```json
{"grades":[4,4,2,1],"lengths":[3,7,5,8],"first":[8,4,1,6],"second":[4,8,1,6]}
{"grades":[3,2,1,1],"lengths":[7,3,6,8],"first":[4,8,1,6],"second":[8,4,1,6]}
```

The tool sorts by decreasing grade, breaking grade ties by input position. It rejects malformed entries and excludes lists without a strict gap in the middle. It does not expect or write text or IDs. One row should be one independently scored prompt. Do not put multiple overlapping subsets of the same question into the calculation if you want independent matching choices by question.

## Read the output

For each population `fixed_grades` (at least one tied tier), `strict` (all grades different), and their union `eligible`, the difference is method one minus method two, in points. Scoring ties earn half credit.

- `fixed` includes M, N, similar-length and opposite-length pairing, and four adversarial choices. We use relative order by token count within each tier for the two length rules, breaking ties by input index.
- `minimum` and `maximum` give the extreme possible differences over arbitrary matchings chosen after inspecting both scorers. `quota_min` and `quota_max` further require M on exactly half of the questions, rounded down. Both pairs of bounds are sharp. For a fixed quota, start at all N and change the specified number of questions with the lowest or highest M-minus-N difference.
- `fair` is the exact distribution summary under an independent fair coin per question. Integer convolution counts all wins, ties and losses. These probabilities condition on the observed questions and models. They are not confidence levels for generalization or estimates of collection behavior.
- `all_crossings` scores all four comparisons between the two groups. This exactly averages over the two matchings. It uses the same four model scores per question. Pairwise judges that read both answers together generally need more calls and do not satisfy the scalar margin identity.

## Result on public responses

[Design](../../prereg/v4_opponents.md) · [Scores and checks](../../results/v4/lists/opponents.json) · [Original HelpSteer validation lists](../../results/v4/lists/tulu_bf16_1.json)

Consider the public Tülu 2.5 13B policies tuned on UltraFeedback mean aspects and overall ratings. Among 317 complete four-answer HelpSteer validation lists, 118 have a tied tier and a strict gap between tiers. Changing opponents affects the difference in accuracy on **48** of these. The following two tests use each matching type on exactly 59 questions. Both preserve every question, answer, preference role and grade comparison.

| Test | Mean | Overall | Gap | Gap rescored in FP16 |
| --- | ---: | ---: | ---: | ---: |
| Opponents selected for the smallest BF16 gap | 48.73 | 61.44 | −12.71 | −11.44 |
| Opponents selected for the largest BF16 gap | 60.59 | 51.69 | +8.90 | +6.36 |
| All four comparisons per prompt | 55.72 | 57.63 | −1.91 | −2.54 |

The extreme tests are deliberate stress tests. None of the four prespecified choices independent of model scores changes the winner here. With random opponents the first policy finishes ahead in 9.27% of assignments and ties in 5.24% (3.52% and 2.81% under FP16). The same manipulation cannot reverse Mean versus the HelpSteer policy on this group. These are conditional results for this bank. The scoring reference is their shared supervised model.

A separate subset has 105 strictly ordered lists. Taking M on every prompt gives Mean a 1.90-point lead under both computations. Taking N instead gives Overall a 2.86-point lead in BF16 and a 0.95-point lead in FP16. The point rankings change here with no access to model scores, but grade pairings differ. These are small gaps on a small panel, and the estimate across all comparisons itself changes sign with precision.

For evaluation, retain the full relevant set of comparisons when scalar scores are already available. A fixed winner set does not by itself specify the accuracy comparison. For four responses, completing the comparisons costs no further model inference.
