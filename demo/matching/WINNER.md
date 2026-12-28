# Can every model be the likely winner with every row exactly uniform?

Check the proof by evaluating the files, without solving an optimization problem. Requires Python 3.10+ and NumPy 1.24+. Unpack into an empty directory. Use `sha256sum -c SHA256SUMS` to check the archive's contents. Run Python with assertions enabled. The data come from the pinned public PPE release specified in `ppe.py`. The program checks its hashes and reproduces the original pair accuracy first.

~~~bash
python3 -m unittest test_winner test_prompt_bound
store=$(mktemp -d)
python3 verify_winner.py "$store" --download --output "$store/verified.json"
python3 winner_audit.py "$store" "$store/verified.json" "$store/equality.json"
python3 prompt_bound.py "$store" "$store/prompts.json"
~~~

The first program partitions positions by side to enumerate legal alternatives. The second uses all 120 permutations per row, checks identical supports and orders against the first enumerator, independently scores each choice by comparing correct and incorrect slots, and verifies equality in the upper bound. They share the package reader and quota decoder. The third bounds the chance of an overtake when dependence is unrestricted within a prompt and draws are independent across distinct prompts.

For a shorter check run only the first program, add `--task gpqa --quick` and change the output filename. This checks only the runner-up's strict optimum. The default checks all 31 optima, covering all 12 nonleaders on GPQA plus the released runner-up in five tasks at four required margins. The GPQA runner-up is counted once at the minimum margin. The strict probability for the original leader is one under a common score-blind uniform location. Each optimum is for a different distribution. The complete run decodes and scores 377,641 files. Processing is on a CPU and the main proof requires no simulation, training or LP solver. Use a private local data directory. To work offline put the pinned `data.zip` and `board.json` there and omit `--download`. Reuse that directory in the commands below.

## What the certificate proves

Each question–generator row contains five displayed comparisons. We keep the correct occurrence fixed in each position. We reassign the five incorrect occurrences within displayed side, keep the histogram of pair multiplicities and count identical vectors of incorrect slot indices once. Correct and incorrect are benchmark labels. Slots with equal text can be distinct. A file gives one legal assignment per row, shared by all models. The test statistic is the total number of correct decisions, using the release's right-hand choice on score ties.

Fix a target and the published winner as rival. Let $X_i$ be the difference between their correct decisions on row $i$. To beat **every** rival by $k$ decisions requires $\sum_i X_i\ge k$. Choose any thresholds $c_i$ with $\sum_i c_i<k$. Then the event probability is at most

$$
\frac{\sum_i \mathbb E[(X_i-c_i)_+]}{k-\sum_i c_i}.
$$

On the event, the sum of positive parts is at least the denominator. It is nonnegative everywhere. Compute each expectation as an ordinary uniform average within that row. No independence assumption enters this inequality. `cut_bound` uses the claimed probability to select thresholds, then checks the entire inequality by exact rational arithmetic. For each task and required lead of the runner-up and for every other GPQA target, the original leader alone gives a tight upper bound.

Every winning file in a schedule carries the given rational mass. The probability assigned to a particular alternative on row $i$ can never exceed $1/n_i$ for $n_i$ options. Subtract those used masses on each row. The unused masses on every row sum to the same remaining probability. Conditional on that remaining event, choose independently on each row in proportion to its unused masses. This completes a distribution with every row uniform. The assigned files already attain the upper bound. No additional winner on the residual is possible.

`winners/*.json` store integer quotas for the options in lexicographic order, a mass for each decoded file and a SHA-256 digest of the decoded array of zero-based option indices (unsigned byte, row-major). `balanced_files.py` decodes the quotas deterministically by sorting and matching. The verifier checks the digest, legality and use counts, scores each file, tests all twelve margins and verifies the combined capacity inequalities. The correctness of the certificate does not depend on a guarantee that this decoder can find other solutions. `test_winner.py` includes corrupted capacities, scores, probabilities and schedules.

## How much dependence would be needed?

Equality in the upper bound implies that every loss has $X_i\le c_i$ on every row and every win has $X_i\ge c_i$ throughout, with overall lead exactly $k$ against the designated rival. On GPQA the runner-up's optimum requires wins by one decision and losses by at least 325. The conditional mean loss is about 349 decisions, which accounts for its worse expected accuracy. `winner_audit.py` checks support and mean in exact arithmetic. The residual histogram assumes the product completion and is only a description of that particular distribution.

The prompt bound aligns row surplus quantiles inside each prompt, then convolves the independent groups. This gives an upper bound on the expectation of the positive part above any threshold. The program minimizes this expectation divided by the distance to the required lead and also checks a one-sided variance bound. It treats each challenger separately. Adding bounds for the 12 challengers bounds the probability that anyone strictly beats the leader. Those separate optima need not be jointly attainable. Rounding is used only for reporting. The `data` field produced by `row_draws.py` hashes a local NumPy container whose headers can vary by environment. The `law` field in `equality.json` hashes the scored legal alternatives in canonical order.

## Reconstructing the search and sensitivity analyses

These optional commands also need SciPy 1.10+ for continuous linear programming. The search can produce different witnesses across numerical libraries. To verify such a witness, point `--directory` to its output folder and rerun the checker for the corresponding tasks.

~~~bash
python3 -m unittest test_dependence
python3 row_draws.py "$store" "$store/draws.json"
python3 uniform_bound.py "$store" "$store/bounds.json" --all
python3 winner_build.py "$store" "$store/bounds.json" "$store/search" gpqa --all
for t in ifeval mbpp_plus math mmlu_pro
do
  python3 winner_build.py "$store" "$store/bounds.json" "$store/search" "$t"
done
python3 verify_winner.py "$store" --directory "$store/search" --output "$store/search_check.json"
~~~

`row_draws.py` computes exact pairwise outcomes under independent draws, sharing a uniform location across the generators for each normalized prompt, or across the whole task. It includes separate bounds on overtaking one model, which need not imply finishing first. The optima above deliberately use the model scores. They cannot establish that any actual implementation chose files this way. `uniform_bound.py` also searches for upper bounds for the other task–model combinations. Those have no accompanying first-place certificate here.
