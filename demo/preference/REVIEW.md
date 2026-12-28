# Which preference labels should I inspect first?

[Paper](../../paper/trace/trace.pdf) · [Design](../../prereg/v4_review_budget.md) · [Aggregate results](../../results/v4/fine/fp16/review_budget.json) · [Tests](test_review.py)

You have the same two proposed answers to a question and two tuned models. You suspect their preference files might have picked different winners. The tool orders these comparisons for human review. It works locally on response log likelihoods. It does not reconstruct missing questions or answers, or certify that a record was used during training.

## Try a five-comparison example

Run from this directory with Python 3.10 or later. No packages, network or model weights are needed to run the example.

```sh
python3 review.py --demo --count 2
python3 review.py --demo --count 2 --method reference
python3 -m unittest test_review
```

The example has two reversals among five comparisons. Both methods prioritize them in the first two reviews. One additional pair was not compared in one file. A disagreement between models on such a pair is a false alarm for this question.

## Bring your own log likelihoods

Make a private JSON Lines file with one record per comparison. In this example the first two columns are the two policies. `reference` is an optional shared starting policy.

```json
{"id":"q-01","first":[-10,-20],"second":[-19,-10],"reference":[-12,-12]}
{"id":"q-02","first":[-8,-13],"second":[-7,-12],"reference":[-12,-12]}
{"id":"q-03","first":[-6,-8],"second":[-10,-7],"reference":[-12,-12]}
```

Use opaque identifiers. Keep exactly the same prompt and order of alternatives for all scores on one row. Each array contains the **sum of response token log probabilities** for answers 0 and 1, respectively. Use natural logarithms. Score the answers separately conditioned on the question. Exclude user and template tokens from the sum. Use a shared tokenizer, chat template and end-token convention for a matched model comparison. Check answer boundaries and remove truncation or token collisions. Mixing model families, lengths or different decoding conventions can make scores incomparable. A model's average response token log probability has a different meaning.

```sh
python3 review.py scores.jsonl --count 2 --queue private-queue.jsonl
python3 review.py scores.jsonl --method reference --count 2
```

The optional queue contains the top records in priority order and does not overwrite an existing file. `first_if_opposed` gives the answer index favored by the first model **relative to the second model**, or null on an exact tie. Interpret that index as an assignment prediction only if there was a reversal. The score alone never establishes this. Tied priorities use the hash of an opaque ID. Keep the queue, inputs and individual scores private.

- `difference` uses the magnitude of the change in log odds for answer 0 over 1 between the two policies. It needs no reference. A high value can also arise if both favor the same answer with different confidence.
- `reference` subtracts the reference log odds from each policy's log odds. Positive scores mean opposite signs. The magnitude is the smaller of the two absolute margins. Strong opposite preferences come first. Scores of zero include ties.
- `raw` treats reference log odds as zero. This control tends to give the raw model preference more influence.

## Check known labels separately

Use one record per ID in a second file with `first` and `second` giving the actual preferred answer index, 0 or 1. A null means *confirmed absence of this comparison* from the corresponding file. Do not encode uncertain cases as null. Evaluate only where you can establish label status. Keep labels out of the score file. The ranking is computed before reading labels.

```json
{"id":"q-01","first":0,"second":1}
{"id":"q-02","first":0,"second":0}
{"id":"q-03","first":null,"second":1}
```

```sh
python3 review.py scores.jsonl --gold labels.jsonl --method reference --count 2
```

The first two reviews retrieve the actual reversal and one omission. Precision is 0.50. Recall is 1.0. Metrics use expected credit when a block of tied scores straddles a review budget. The chosen queue can realize a different count in that case. The direction metric conditions on true reversals. Area under the ROC curve gives ties half credit. Average precision evaluates at the end of each tied score block. Undefined metrics are null.

## What happened on real data?

On [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) the two studied files share 13,479 eligible comparisons. The two policies are [Mean](https://huggingface.co/allenai/tulu-v2.5-dpo-13b-uf-mean) and [Overall](https://huggingface.co/allenai/tulu-v2.5-dpo-13b-uf-overall). Of the shared pairs, 2,859 have opposite labels. We then add 11,484 comparisons absent from at least one file, keeping the same positive examples. This is an intentionally challenging mixture.

| Review pool | Rule | Reversals in first 1,348 | Precision |
| --- | --- | ---: | ---: |
| Shared | Two-model difference | 1,330 | 98.66% |
| Shared | With common reference | 1,348 | 100.00% |
| Expanded | Two-model difference | 1,182 | 87.69% |
| Expanded | With common reference | 1,262 | 93.62% |

Counting every sign disagreement as a reversal gives 98.75% precision on the shared pool but 43.79% on the expanded one. Strong margins help prioritize manual inspection. The review budget limits the number of comparisons you inspect **after scoring**. It does not reduce model inference. The prevalence of disagreements, eligibility rules and models matter. Do not transplant a numerical cutoff to a different setting without checking it.

The [research script](../../src/v4/review_budget.py) verifies the tool against the original arrays and a separate rank calculation. The repository intentionally omits response text and individual log probabilities. To verify all published arithmetic from aggregates in this checkout, run `python3 ../../paper/trace/audit.py`.

## When you already have one comparison file

Use [visible.py](visible.py) to ask a narrower question. The visible export chooses **W** over **L**. Does a policy associated with a second export shift likelihood toward L? Every row must put W first consistently. Supply an opaque ID and the two log probabilities under the second policy and its supervised reference. Optional `visible` scores refer to the policy trained on the visible export. All scores include the same terminal token and cover the same two complete responses.

```json
{"id":"a","hidden":[-20,-7],"reference":[-9,-15]}
{"id":"b","hidden":[-23,-20],"reference":[-10,-17]}
{"id":"c","hidden":[-10,-12],"reference":[-2,-2]}
```

Save these synthetic examples locally as `scores.jsonl` and run the following commands in this folder.

```bash
python3 visible.py scores.jsonl --count 1 --queue local-review.jsonl
python3 visible.py scores.jsonl --count 1 --method demotes
python3 -m unittest test_visible
```

`opposes` ranks the relative gain of L over W, which is largest for `a` here. `demotes` ranks the absolute loss of W relative to the reference, largest for `b`. `signed`, `difference` and `minimum` require the third pair of scores from the visible policy. Only the optional private queue contains IDs and priorities. The legacy `first_if_opposed` field of this queue is null because the input order already identifies W.

Add `--gold gold.jsonl` to evaluate the ranking when a verified second file becomes available. For each ID supply two Boolean fields. `reversal` means an exact L-over-W comparison exists under this prompt. `rejection` means that W lost to any distinct response. A reversal entails a rejection. Absence should be coded false only after actually searching the second export. Unknown truth is unsuitable for evaluation. The two events can have different error rates even when the leading scores are identical.

This tool prioritizes review of supplied pairs. Score changes can arise through generalization or the choice of reference. Inspect the original records before drawing conclusions about the underlying data or policies. See [the research design](../../prereg/v4_one_file.md) for the file population and evaluation procedure.
