# Do the same answers identify the same winner?

Two scalar reward models each score the same responses. Each test compares one correct answer with one incorrect answer. Keep the number of appearances of **every response on each side**, every label and every correct answer's place in the test. We can still vary which incorrect response it faces.

This audit measures how the resulting difference in accuracy can change. It distinguishes optimized choices of opponents from changes selected without knowing either model's scores. It examines a secondary metric of [Frick et al., Preference Proxy Evaluations](https://arxiv.org/abs/2410.14872), Section 5.2.3. Their benchmark also provides direct best-of-K evaluations, among other metrics. A scalar model has one score per answer, so we can evaluate every comparison without a new model call. A judge that reads the pair jointly needs new calls.

[Protocol](../../prereg/v4_ppe_matching.md) · [All results](../../results/v4/matching/ppe.json) · [Published archive](https://huggingface.co/datasets/lmarena-ai/ppe-result-data/tree/e12638f5e3751057068947cae94afa75a6511cbe) · [Original calculation](https://github.com/lmarena/PPE/blob/d10a92f851655d2176a1a7bf2ac7d0ca70746ccd/utils/scorers.py)

## Reproduce locally

From the repository root, with Python 3.10+ and NumPy. Optional `orjson` speeds up the first pass. Use a private scratch directory for the archive and local score arrays. No code from the archive is executed. The two SHA-256 pins, exact source URLs and missing-entry checks are in [ppe.py](ppe.py). A fresh index built in a new directory should give identical numerical results. The local index stamp includes the digest of this file.

```sh
cd demo/matching
python3 -m unittest test_matching
store="$(mktemp -d)"
python3 ppe.py "$store" --download
python3 run.py "$store" --check ../../results/v4/matching/ppe.json
python3 verify.py "$store" ../../results/v4/matching/ppe.json
```

To write the full table locally use `--output "$store/my.json"` instead of `--check`. To reproduce offline place the exact `data.zip` and `board.json` in `$store` and omit `--download`. Do not use Python's `-O` flag.

## What changed

All 70 accuracy entries for the 13 shared scalar models and length control reproduce to within 1.2 × 10⁻¹⁶ on the probability scale. The public [results table](https://huggingface.co/spaces/lmarena-ai/preference-proxy-evaluations/blob/ebb58d8d8e5927d6ca61e5a381d8ba8d9dcef9a8/results.json) includes an additional MATH score for Qwen2.5-Math-RM-72B without the corresponding archive member. Rankings below cover the shared 13 only. The length control is excluded. The last row is our equal mean of the five sampled accuracies.

| Benchmark | Gap in points | Attainable range | P(second beats first) | Reversible / strict | Expected reversals |
|---|---:|---:|---:|---:|---:|
| MATH | +6.60 | [−2.19, +15.31] | 4.96 × 10⁻⁶⁷ | 60/78 | 2.10 |
| MMLU-Pro | +7.38 | [−1.68, +17.58] | 5.76 × 10⁻⁹² | 66/78 | 3.07 |
| GPQA | +1.64 | [−9.69, +14.53] | 1.41 × 10⁻⁶ | 77/77 | 4.91 |
| MBPP+ | +6.27 | [−6.19, +18.38] | 8.94 × 10⁻⁴¹ | 50/78 | 1.51 |
| IFEval | +1.37 | [−10.08, +12.27] | 0.01166 | 78/78 | 3.21 |
| Equal-task mean | +4.96 | [−5.86, +16.05] | 7.72 × 10⁻¹⁴³ | 76/78 | 1.06 |

* The first three numerical columns compare the original leader against the original runner-up of the row. The last two concern all originally strict model pairings. GPQA also has one tie, which can be broken either way. Bounds are sharp **separately** for each contrast. Each uses the same legal test for the two models. Counting possibilities across different tests cannot show that one test reverses them all.
* Each probability describes independent uniform draws over legal opponent vectors within each released row, including the original. This conditional distribution asks about random reassignment of the published occurrences. It does not reconstruct PPE's distribution for drawing responses, or describe fresh problems or generators. The expected count sums marginal probabilities without assuming independent model contrasts.
* On the equal-task mean Athene-RM-70B scores 69.15% against Llama-3-OffsetBias-RM-8B's 64.19%. Ten challengers can each take a strict lead over Athene if allowed to optimize specifically against it. At least 337 of 2,555 rows must be changed to let any competitor pass it. Measured separately in changed slots, the minimum is 964 of 12,775. Different budgets can give different minimizing assignments. Keeping the original 32 attempts and reward scores, expected best-of-32 success for those two models stays at 64.03% and 58.34%, whatever the matching.
* The original leader on every task and on the mean stays first under both log-length rules, average accuracy over legal reassignments, comparison of all correct against incorrect slots among the 32, and best-of-32 selection with uniform top ties. The two length rules disagree on three macro orderings. Integrating over legal opponents keeps all 78 original macro orderings. Using all 32 slots with half credit for ties changes one. Changes near ties deserve separate attention from a change of winner.

## How to read the files

* [ppe.py](ppe.py) aligns all archive members by the public question and generator identifiers. Labels, pairs and available texts are checked. The published rule uses the file minimum for 64 error scores and predicts the right answer for a score tie. There are 998 ties in the 13 models' published comparisons, 1,072 including the control.
* [match.py](match.py) fixes the correct response in each of five comparisons. Only wrong occurrences can exchange places, only within their original side, preserving the profile of repeated comparisons. Some slots repeat, so deduplicate alternative vectors. The 2,555 question-generator rows admit 42,874 row choices in total. The number of complete tests is the product of the row counts. In 2,199 rows an endpoint recurs and in 146 rows at least one unordered pair recurs.
* [bounds.py](bounds.py) takes row extrema of the **difference**, constructs the sum law by discrete convolution, and combines groups of 512-row and 507-row tasks using integer weights. To count changed rows, sort the attainable reductions of the lead. For changed slots a dynamic program keeps the largest reduction attainable with at most each cost.
* [run.py](run.py) rebuilds both extremizing tests and checks scores and invariants. The file `panels[task].pairs` contains all 78 original orderings, using zero-based indices in `models`, differences in percentage points and probabilities in [0,1]. `lo_field` and `hi_field` give all scores on each test optimized for the original top two. `alt` includes separate bounds when relaxing multiplicity or side constraints, changing score ties to half credit, restricting to rows with ten distinct endpoints, and excluding any row containing two identical response texts in the original 32. `values.cross32` is a mean of per-row AUCs and differs from the authors' pooled AUC. `values.within_side` preserves side-specific occurrence frequencies and drops only the multiplicity constraint. It gives the exact same result as comparing all compatible occurrences.
* [verify.py](verify.py) independently enumerates all 120 permutations, filters duplicate vectors, reproduces all 468 contrasts' ranges and means, and checks the six top-two probabilities by counting paths with arbitrary-precision integers. Small adversarial, constant-score and exhaustive fixtures are in [test_matching.py](test_matching.py).

An optimized range is deliberately sensitive to a builder who has both evaluated models' scores. [The next test](../../prereg/v4_ppe_transfer.md) withholds those scores on the test task.
