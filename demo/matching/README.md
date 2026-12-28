# Do the same answers identify the same winner?

Two scalar reward models each score the same responses. Each test compares one correct answer with one incorrect answer. Keep the number of appearances of **every response on each side**, every label and every correct answer's place in the test. We can still vary which incorrect response it faces.

This audit measures how the resulting difference in accuracy can change. It distinguishes optimized choices of opponents from changes selected without knowing either model's scores. It examines a secondary metric of [Frick et al., Preference Proxy Evaluations](https://arxiv.org/abs/2410.14872), Section 5.2.3. Their benchmark also provides direct best-of-K evaluations, among other metrics. A scalar model has one score per answer, so we can evaluate every comparison without a new model call. A judge that reads the pair jointly needs new calls.

[Protocol](../../prereg/v4_ppe_matching.md) · [All results](../../results/v4/matching/ppe.json) · [Published archive](https://huggingface.co/datasets/lmarena-ai/ppe-result-data/tree/e12638f5e3751057068947cae94afa75a6511cbe) · [Original calculation](https://github.com/lmarena/PPE/blob/d10a92f851655d2176a1a7bf2ac7d0ca70746ccd/utils/scorers.py)

## Check the two headline results

Use the [anonymous reproduction package](../../paper/matching/supplement.zip) or run the [same two commands here](GPQA.md). The first stage searches for witnesses and compares all 9,550 legal options in two enumerations. The second uses NumPy and the pinned public inputs. It verifies sharpness in integers, rejects three damaged witnesses and computes the random-order reversal bound. One timed run of the distributed ZIP took 8.19 s for search and 3.15 s for checking after staging the inputs. See the [aggregate result](../../results/v4/matching/gpqa_audit.json).

## Try any order on GPQA

For the original 13 shared scalar reward models, **every one of the 6,227,020,800 strict rankings is attainable with a five-percentage-point gap between first and second**. This guarantee is sharp. One common test per ranking, with no changes to response frequencies, order counts, labels or the histogram of pair repeats for each question-generator row. The correction for a tied model score is the one in the released code. This result concerns the supplemental pair-accuracy metric on the sampled GPQA rows in PPE. The rankings on the original file reproduce. A search using all 13 models' scores is a stress test of evaluation design.

From the repository root, using Python 3.10+, NumPy and SciPy with `scipy.optimize.milp`. The optional `orjson` package speeds up loading. Run without Python's `-O` flag. The implementation was tested using SciPy 1.10.1. All 13 integer feasibility searches are checked against fresh, exhaustive enumeration of the legal comparisons in each row. No previous solver outputs are needed.

~~~bash
scratch=$(mktemp -d)
python3 demo/matching/proof.py "$scratch" --download
python3 demo/matching/proof.py "$scratch" --order 3 8 7 11 4 9 6 12 0 2 5 10 1
~~~

The first command prints model indices and reverses the original ranking with ties resolved by index before reversing. The second requests Eurus first and Athene 70B last. Set `--summary path.json` to write the checked counts into a fresh file. For an offline run put the published `data.zip` and `board.json` in the scratch directory and omit `--download`. The proof depends only on an admissible integer solution. A timeout is inconclusive. Changing SciPy versions may change the witness without changing the guarantee.

### Proof in three steps

1. For each of the 13 possible winners the search finds a test putting that winner 139 correct decisions ahead of **all twelve others**, who are tied. It also finds 11 alternative rows per other model. Each row change gives one additional correct decision to that model alone and every row is used at most once. A common additive change would also work. None was needed.
2. Keep the requested winner fixed. Award 11, 10, ..., 0 extra correct decisions to the remaining models in the requested order. This simultaneously realizes that full order and gives the winner a lead of $(139-11)/2560=0.05$.
3. Consider a requested order with Eurus first and Athene 70B last. Summing the best attainable difference for that pair in each row gives at most 139 correct decisions in total. Strict ordering forces the runner-up at least 11 ahead of Athene. This proves a universal upper bound of 128 on the winner's lead. Individual orders can allow more.

[Implementation](proof.py) · [Independent enumeration](check_champion.py) · [Certificate checks](check_bands.py) · [Verified numbers](../../results/v4/matching/bands/check.json)

There is a different construction for separation between **every adjacent pair**. Specify the set of six leaders, leaving seven lower ranks. Their two starting levels differ by 21 correct decisions. Allow each leader 15 disjoint increments and each lower model 18. Award the leaders 15, 12, ..., 0 and the others 18, 15, ..., 0. All 1,716 choices of the leaders have been verified. The guaranteed spacing is at least 3 of 2,560. We have no proof that this is sharp. Reversing the entire released order alone permits at most eight. The exact minimum number of changed rows for that reversal is 169 of 512 at unit spacing and 396 at eight. The [symmetric tie-credit budget search](../../results/v4/matching/budget/gpqa_half.json) leaves gaps and inconclusive searches.

### Why the qualifications matter

- [Original fixed occurrences](../../results/v4/matching/ppe.json). The released GPQA winner's advantage over the runner-up changes sign with probability about 1.4 in a million under independent uniform legal row reassignments. On IFEval every model can win, but a single test reversing the entire order is [impossible](../../results/v4/matching/orders/check.json). On the five-task mean 11 of the original 13 can win.
- [Fresh draws](../../results/v4/matching/variance.json). Under a different randomization, sampling new endpoints with replacement among each row's 32 attempts and flipping sides, the 13-model GPQA leader from the full cross is selected about 99.6% of the time. This simulation does not infer PPE's hidden sampling seed or a distribution over new questions.
- [Held-out scoring models](../../results/v4/matching/external/witnesses.json). We fixed the champion tests before evaluating them on the new models. The three additional classifiers maintain their relative order on every primary fixed test. Optimizing anew with all 16 models [leaves two possible winners](../../results/v4/matching/external/expanded/) on each task and on the equal-task mean. The all-order result is specific to the earlier panel.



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

## Recheck the extended tables

The short proof above avoids any dependence on archived optimizer choices. For the extended tables we retain private assignments and public digests of the particular witnesses used in the transfer experiment. These instructions assume that the official PPE archive has been prepared as `.bench/oral/ppe`, and use the repository root. SciPy 1.10.1, NumPy 1.23 and Python 3.10 were used for mixed-integer searches. An exact replay of the published witness hashes requires matching solver choices. A new feasible assignment should be checked as a new witness. CPU searches stop at time limits. Unresolved margins, particularly with half credit, are labeled accordingly.

~~~bash
cache=.bench/oral/ppe
out=results/v4/matching
prog=demo/matching
python3 "$prog/transfer.py" "$cache" "$out/ppe.json" --check "$out/transfer.json"
for rule in official half; do
  python3 "$prog/champion.py" "$cache" "$out" all --rule "$rule"
done
python3 "$prog/check_champion.py" "$cache" "$out"
for rule in official half; do
  for task in math mmlu_pro gpqa mbpp_plus ifeval macro; do
    python3 "$prog/rank_space.py" "$cache" "$out" "$task" --rule "$rule"
    python3 "$prog/margins.py" "$cache" "$out" "$task" --rule "$rule"
  done
done
python3 "$prog/check_orders.py" "$cache" "$out"
python3 "$prog/check_margins.py" "$cache" "$out"
python3 "$prog/budget.py" "$cache" "$out" official
python3 "$prog/bands.py" "$cache" "$out" 1 1 128 --seconds 7 --workers 4
python3 "$prog/bands.py" "$cache" "$out" 6 3 3 --seconds 20 --workers 4
python3 "$prog/check_bands.py" "$cache" "$out" --check
~~~

The expanded and randomized tables also need the three classifiers' score files as described above. The first two programs intentionally depend on the winner study's archived fingerprints. They detect a change to the chosen tests between panels.

~~~bash
export PYTHONPATH=src
python3 -m v4.leader_transfer --check
for task in math mmlu_pro gpqa mbpp_plus ifeval macro; do
  python3 -m v4.leader_expand "$task" --check
done
python3 -m v4.pair_variance --check
python3 -m v4.report_swap scalar --check
(cd demo/matching && python3 -m unittest discover)
~~~

### Two distinct ways to reduce measurement noise

**Scalar scores.** If each response is scored separately, the whole set of compatible comparisons is available for free once endpoints have been scored. Averaging all observed pairs with half credit for ties gives the mean over pairs drawn from the two empirical lists. Giving each observed orientation its own pool preserves the side counts and the original tie rule. Both average away random opponents. This relaxes the extra pair-repeat constraint. The [new-draw analysis](variance.py) finds median variance reductions of 30.3% and 22.8% respectively in the equal-task mean across the original 78 model contrasts. Even exact agreement with a full cross need not improve selection of the best answer among 32.

**Joint decisions.** If a judge reads both responses at once, new comparisons cost calls. Suppose we already pay for a second pass. Under [this design](../../prereg/v4_swap.md), the same number of requests put each answer on each side once. The two passes can compare the same pairs, independent pairs, or different opponents by a uniform derangement. [The implementation](swap.py) gives the variance for each scheme from a complete grid. Changing opponents helps if residuals from the two orientations have positive covariance after removing all row and column effects within each question. A negative covariance makes the usual mirrored pass preferable. This is a statement about estimating average pool accuracy. Checking consistency on a particular pair requires asking about it twice.

To apply this calculation to your own complete comparisons use Python from `demo/matching`. Each array entry gives credit to the judge for picking the preferred answer. In the second orientation this is the answer on the right.

~~~python
import numpy as np
import swap

# questions, positive occurrences, negative occurrences, orientations, judges
rng = np.random.default_rng(73)
credit = rng.integers(0, 2, size=(30, 5, 5, 2, 3)).astype(float)
panel = swap.panel(credit, rng)
table = swap.summary(panel, [0, 1, 2])
print(table["first_pair"], table["median"])
~~~

We use the same draws for all judges. The target is the fixed grid on a fixed list of questions, conditioned on both occurrence lists. The marginal law of opponent assignment differs from the earlier occurrence-preserving experiment because both sides are now included by design.

The study's six joint judges use local checkpoints under the keys `o37 qwen3 q314 ms24 gr8 o332` in the project model directory. Tokenization, inference and independent verification are separate jobs. Run each line for each model in its designated environment. Verify the enrollment on CPU before GPU runs. The checks compare input and output digests, reconstruct the saved grids and report score drift between individual and batched calls. The first program reads the two pinned benchmarks. The analysis fits no model. It requires complete scores for all six.

~~~bash
export PYTHONPATH=src
python3 -m v4.swap_data "$model"
python3 -m v4.swap_data "$model" --check
python3 -m v4.swap_score run "$model" gpqa rmb ifeval mbpp_plus math mmlu_pro
python3 -m v4.swap_score check "$model" gpqa rmb ifeval mbpp_plus math mmlu_pro
python3 -m v4.report_swap joint
python3 -m v4.judge_orders
~~~

For a new campaign, run the last two analysis commands once after pooling all models. The optional `--check` replays them against their saved tables. Keep all per-question outputs in private scratch space. None of these programs submit information to a public leaderboard.

### Hold the committee's accuracy fixed

The [protocol](../../prereg/v4_difficulty.md) asks for the total number of correct decisions made by all 13 models on a row of five comparisons to stay the same. There are [nine possible GPQA winners and seven on IFEval](../../results/v4/matching/difficulty/check.json). The other three tasks and the mean have just one. If we additionally preserve the sorted five counts of models right on each comparison, all six leaders become unique. These are exact results for those finite constraints.

There is a complementary construction. We can change which rows are difficult compared with the original, keep the **same histogram of difficulty within every generator** and then keep the difficulty of each row unchanged across all subsequent rankings. Freeze all 37 GPQA rows with an error score, repeated pair or repeated response text. A [checked construction](../../results/v4/matching/exchanges/gpqa_within_1_12_clean.json) realizes all 13! rankings with the same unordered scores, 12 decisions between first and second. The column `changes` counts rows with a different committee total from the release. This family has a smaller lead than the separate five-point theorem.

Each of 215 rows has a choice between two legal assignments differing only in who receives one additional correct decision, $i$ or $j$. Regard the decision as an undirected edge. All other correct decisions are fixed counts $b$. The required scores $t$ can be assigned if and only if the total equals $\sum b+|E|$ and, for every subset $S$, its demand in excess of $b$ covers all internal edges. Send a unit from each edge to one endpoint with capacity $t_i-b_i$. The subset inequalities give the full cut condition, including nonnegative individual demand. Integer flow gives the orientation. Check each subset against the **smallest** $|S|$ requested scores to certify all rankings with 8,190 exact checks. The implementation also constructs orientations for 66 actual permutations. Unsuccessful searches in the other configurations give no impossibility claim.

~~~bash
export PYTHONPATH=src:demo/matching
cache=.bench/oral/ppe
out=results/v4/matching
python3 demo/matching/difficulty.py "$cache" "$out"/difficulty all row ordered sorted
python3 demo/matching/check_difficulty.py "$cache" "$out"/difficulty
python3 demo/matching/exchanges.py "$cache" "$out"/exchanges generator 1 1 --seconds 28
python3 demo/matching/exchanges.py "$cache" "$out"/exchanges within 1 1 --seconds 28
for gaps in '1 12' '1 18' '1 26' '2 2'; do
  python3 demo/matching/exchanges.py "$cache" "$out"/exchanges within $gaps --seconds 28 --clean
done
python3 demo/matching/check_exchanges.py "$cache" "$out"/exchanges
~~~

Use a fresh output directory when comparing solver versions. Timing limits can produce an incomplete search. In every successful run the verifier rebuilds legal alternatives independently of the integer solver and checks every inequality using integers. `test_exchanges.py` also compares the criterion with exhaustive orientation on small graphs.

**Joint judge data recovery.** The initial `swap_score.py` saved all unique-input logits and independent single-example checks before attempting to gather them into the joint grid. Its CPU gather indexed the wrong axis. An intermediate exporter also used a reserved key for a checksum. [The recovery script](../../src/v4/swap_finish.py) verifies the exact old source version, plan, file coverage and input indices, then independently checks the corrected last-axis gather against per-document margins. See `postprocess` in affected records. The failed exporters did not record peak memory, package versions or elapsed time there. A new reproduction uses the corrected scorer directly.

## Match all 13 published scores and check a new ranking

On each of PPE GPQA and PPE IFEval, changing only opponents can generate every strict ranking of six additional joint judges while matching all 13 scalar totals down to the last decision. Even after the change the six judges see exactly the same opponents as the 13 scalar models, with an extra reading on the opposite side. The result is conditional on the recorded score arrays. It uses access to those scores.

Use the [aggregate reports](../../results/v4/matching/swap/incumbents/margins/) from the repository root without downloading any responses or model weights.

~~~bash
python3 demo/matching/calibrate.py gpqa AFEDBC
python3 demo/matching/calibrate.py ifeval BCDAFE --rule lead
~~~

The six letters stand for OLMo 3 7B (A), Qwen3-8B (B), Qwen3-14B (C), Mistral Small 24B (D), Granite 3.3 8B (E) and OLMo 3.1 32B (F). Use each letter once in descending order of requested accuracy. The default rule requires a minimum gap between every two ranks. The `lead` rule spends most of the separation on the winner, permitting later gaps as small as one unit in 10,240. The first example reverses all 15 strict comparisons, with 88 units between each neighboring pair. All tests for one task show the same 13 reference totals. The demonstration prints the actual six scores for that request and one of two sharp guarantees across **all** orders. It checks the reported gaps and hashes. It cannot independently reconstruct assignments without raw grids.

To check the integer upper certificates against a private grid and search for a fresh legal assignment, use both `--grid private.npy` and `--cache "$cache"`. This requires NumPy, SciPy with `scipy.optimize.milp` and the public PPE files used above. Use a NumPy array of shape `(512, 5, 5, 2, 6)` containing 0, 0.5 or 1 for a loss, tie or win of the **correct** response. Dimensions give the released row, correct occurrence, incorrect occurrence, orientation (correct response first, then last), and judge A through F. Each set of five occurrences follows the order of comparisons in the release. Repeat slots exactly. A reconstructed grid can differ numerically from ours. The tool checks our saved bounds on your grid and separately tests whether one assignment witnesses the target on your grid. An unresolved search carries no conclusion about feasibility. No assignment file is emitted. Use the same local inputs in both checks.

For the evidence in the paper we kept the numerical grid fixed, verified all 720 upper bounds per goal per task and reconstructed all 2,880 complete assignments independently on both score panels. To inspect how this works, start with [alignment](joint_orders.py), [attainment and exclusion at fixed scores](fixed_scores.py), [dual certificates](ranking_bound.py) and the [second check of each assignment](ranking_witness.py). The [unit tests](test_ranking_bound.py) include a six-score example you can verify by hand, a corrupted bound, a bad order and a violation of calibration. The drivers in `src/v4` preserve experiment-specific digests of the original study. Use `calibrate.py` to check a new grid without depending on the original job receipts. Keep local arrays and assignment files private.

**Interpretation.** These are worst-case possibilities using model scores. Even our earlier model-aware assignments chosen on scalar models alone never change the six-judge winner. Requiring the original vector of 13 scores on every individual question-generator row fixes the winner to Qwen3-14B on both tasks. See [the paper](../../paper/matching/matching.pdf) for the different effects of score access, row constraints, omitted models and sampling noise.
