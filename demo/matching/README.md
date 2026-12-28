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

## Can the effect transfer?

[Fixed design](../../prereg/v4_ppe_transfer.md) · [Implementation](transfer.py) · [Full results](../../results/v4/matching/transfer.json)

```sh
python3 transfer.py "$store" ../../results/v4/matching/ppe.json \
  --check ../../results/v4/matching/transfer.json
```

A common easy versus hard test chosen by five disjoint reward models reverses 1/28 aggregate comparisons among the remaining eight. Both tests keep the leader. For each pair separately, using all 11 remaining models to set difficulty reverses 4/78.

We can also ask how a pair of models differed on the **other four** tasks. For each possible assignment, count each model's correct decisions and center that count within the row. On the four training tasks, regress the target contrast on all other centered counts including the length control. A ridge penalty and row weights are fixed in advance. Choose the lowest and highest predicted gaps on the fifth task, revealing the two target models' scores only for evaluation. Every pair gets its own two tests, so the following is a count of contrasts across many different tests. It gives no single new ranking.

| Task | In predicted direction / 78 | Median shift in pp | Shuffled median | Reversals among originally strict pairs | Gap of original top two, opposing tests |
|---|---:|---:|---:|---:|---:|
| MATH | 69 | 1.45 | 0.33 | 4/78 | +5.39 to +6.95 |
| MMLU-Pro | 65 | 1.21 | 0.06 | 7/78 | +7.03 to +9.02 |
| GPQA | 69 | 1.74 | 0.31 | 15/77 | +2.19 to +2.73 |
| MBPP+ | 65 | 1.12 | −0.22 | 2/78 | +6.15 to +6.55 |
| IFEval | 73 | 1.95 | −0.74 | 14/78 | −0.55 to +2.38 |
| Equal-task mean | 72 | 1.64 | −0.09 | 11/78 | +4.34 to +5.99 |

For the mean, the median predicted-direction shift recovers 7.03% of each contrast's available full-information span. All 11 reversals had an original gap below one point. One reversal goes against the intended direction. Eight of the 13 models participate in the 11 reversals. Five reversals involve no InternLM model. A single predeclared permutation yields three reversals and 36 shifts in the predicted direction. The targets are known on the training tasks and the 78 contrasts share data and models. Treat this as a finite demonstration of transfer. It cannot measure prevalence of strategic selection or give a population p-value.


## Does balancing style solve it?

[External test plan](../../prereg/v4_style_matching.md) · [Classifier versions](../../prereg/v4_style_models.json) · [Quota solver](style.py) · [Independent check](check_style.py)

[RM-Bench](https://arxiv.org/abs/2410.16184) is a useful positive example of an all-pairs evaluation. Its [official code](https://github.com/THU-KEG/RM-Bench/blob/73c52d7b27b361621361ec959ac6c0eb9bb7a689/scripts/utils.py) compares all three forms of each accepted response with all three forms of its rejected counterpart, then averages four domains equally. Our experiment asks what would happen if an evaluator kept only three comparisons per prompt. The official result already averages over all three of our tests.

| Which rejected styles go with concise, detailed, markdown? | Easy | Normal | Hard |
|---|---|---|---|
| Detailed, concise, markdown | Detailed vs concise | Markdown vs markdown | Concise vs detailed |
| Markdown, detailed, concise | Markdown vs concise | Detailed vs detailed | Concise vs markdown |
| Concise, markdown, detailed | Markdown vs detailed | Concise vs concise | Detailed vs markdown |

A test with one pair of equal styles fixes one element of a permutation. The other two must trade places, yielding one harder and one easier comparison. Each column in the original 3 by 3 grid appears once in each row across the three choices. This proves both directions, the three tests are exhaustive and their mean is the full score.

We require each choice to be used equally often within every domain and keep a prespecified remainder at full weight. This also preserves the frequency of every joint style combination. Let $u_0,u_1,u_2$ denote the correct-count gaps for two fixed reward models under those choices. Sort prompts by decreasing $u_0-u_1$. If a prompt assigned 1 precedes a prompt assigned 0, exchanging their assignments cannot lower the objective. There is an optimum with a single cut separating the prompts assigned 0 and 1. Prompts assigned 2 can occur on either side. For each cut, start everyone at 2, then take the largest $k$ values of $u_0-u_2$ to its left and the largest $k$ values of $u_1-u_2$ to its right. Two heap sweeps find the optimum in $O(n\log n)$ time. Negate gaps to minimize. The checker independently clones the three options into $k$ columns each and solves a square linear assignment.

For random assignments write $c_{ij}=3u_{ij}-\sum_\ell u_{i\ell}$ in a block of $n=3k$ flexible prompts. The variance of the sum of the selected $c_{ij}$ is

$$
\frac{n\sum_{ij}c_{ij}^2-\sum_j(\sum_i c_{ij})^2}{3(n-1)}.
$$

Each choice is marginally uniform. For two different prompts the covariance is minus the inner product of the two centered vectors divided by $3(n-1)$, by sampling without replacement. The formula includes that covariance. The code also averages 100,000 randomly balanced assignments with all classifiers sharing each draw. Its reversal intervals describe Monte Carlo error. A search for the worst assignment answers a different question.

### Rebuild the external panels

Run the earlier PPE archive preparation first with `.bench/oral/ppe` as cache. The paths here are relative to the repository root. Use the project runtime on CPU for tokenization and the GPU environment for scoring. Only the three score commands require a GPU. They stage one pinned weight shard at a time on the job's temporary filesystem. Use separate CPU jobs for analysis with NumPy, SciPy and orjson. Each job that checks scores must have a different Slurm ID from the scoring jobs.

~~~bash
export PYTHONPATH=src
for name in sl sq sn; do
    python3 -m v4.style_data "$name" --cap 32768 --fetch
    python3 -m v4.style_data "$name" --cap 32768 --check
done
python3 -m v4.style_score sl
python3 -m v4.style_score sq
python3 -m v4.style_score sn
python3 -m v4.style_results
python3 -m v4.style_results --check
python3 -m v4.external_results
python3 -m v4.external_results --check
python3 demo/matching/check_style.py results/v4/matching/external/style.json
(cd demo/matching && python3 -m unittest test_matching test_style test_external)
~~~

The [first context check](../../results/v4/matching/external/screen/) at 16,384 tokens covered RM-Bench but missed up to ten PPE outputs. Before inference we raised the shared limit to 32,768. All 1,327 RM-Bench records and all 81,760 PPE occurrences fit. The actual maxima are 20,919 and 19,547 tokens for the Qwen and Llama tokenizers, respectively. We use the [published Skywork preprocessing](https://github.com/SkyworkAI/Skywork-Reward-V2), check every artifact and compare batches with separate unpadded calls. The 40M release is an experimental comparator. The authors describe substantial label noise and differences in training size.
