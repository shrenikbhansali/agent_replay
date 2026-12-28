# Checking the one-bit experiment

A reviewer can recompute the public results with Python 3.10+, NumPy 1.24+ and SciPy 1.10+ on a CPU. SciPy provides both assignment solvers. No GPU, private scoring grid, training run, paper repository or credentials are required. Use a **new** temporary directory for the public inputs and local outputs. Only the two files pinned in `ppe.py` are downloaded (about 160 MiB). The scripts check their SHA-256 digests. Respect the original release terms. Assertions must be enabled.

~~~bash
sha256sum -c SHA256SUMS
python3 -m unittest test_feedback test_rectangle test_guard test_renewal test_monotone
python3 renewal.py
store=$(mktemp -d)
python3 feedback.py "$store" --download --task all --save "$store/table.json"
python3 check_feedback.py "$store" "$store/table.json"
python3 rectangle.py "$store" --task all --save "$store/proof.json"
python3 report_feedback.py "$store/table.json" "$store/proof.json"
python3 guard.py "$store" --task all --save "$store/guard.json"
python3 check_guard.py "$store" "$store/guard.json" --save "$store/verified.json"
python3 monotone.py "$store" "$store/updates.json"
python3 check_monotone.py "$store" "$store/updates.json" "$store/literal.json"
~~~

To work offline, copy `data.zip` and `board.json` from the pinned releases into `$store` and omit `--download`. The saved tables are newly computed outputs. No copy is shipped here. To inspect only GPQA, use `--task gpqa` on `feedback.py`, `rectangle.py` and `monotone.py` and omit `report_feedback.py`. Keep all five tasks for the two guard programs. The tiny counterexamples run as part of the unit tests without any data. Enabling `orjson` is optional.

## What is sampled

For each of the five tasks keep the recorded rows, answer occurrences, sides and histogram of pair repetitions. In each row draw two independent uniform legal assignments, old and proposed. Query one uniformly chosen old comparison on A. Either renew the whole row after a correct decision or do so after an error. Use the same resulting test for every model in that comparison. No outcome on the proposed pairs enters the draw. This is a hypothetical distribution over tests, **not** an account of how the original pairs were collected. Expected score differences are in percentage points. Probabilities are fractions. Strict means that the rival beats the released winner, excluding ties. A strict reversal in expectation requires opposite nonzero expected gaps. It is a different event.

* `feedback.py` uses the alternative sets from `audit_gpqa.py`. It calculates integer weights, the covariance check, strict probabilities and ties against every rival of the released winner using polynomial multiplication with integer coefficients. The labels `win` and `miss` specify which old outcome triggers a redraw. A different historical A gives a different distribution.
* `check_feedback.py` starts again from the public arrays. It enumerates the side permutations separately and tests the histogram. It explicitly enumerates **every** pair of old and proposed assignments and every queried position. It checks all expected scores and recomputes the released top two models' strict and tie probabilities with an independent integer convolution. The scripts use the same public parser and task list.
* `rectangle.py` checks a second derivation from all two-by-two rectangles without the extra repetition restriction, then counts the rows where imposing the restriction changes the support, and checks reversible single swaps. It includes an explicit four-comparison counterexample to extension of the sign proof.
* `report_feedback.py` cross-checks those tables and prints the consequences of comparing two other models on rows selected using A, with the same equal task weights as in the paper.

The report covers the 13 scalar models available for all five tasks. It excludes the length baseline. It recovers the released pair accuracy, a supplemental measurement within the larger suite. The additional scorer runs in the paper, including its controlled test starting from a fixed release, require new neural model calls and are outside this public-input demonstration.

## Dropping a position and preserving a distribution

`guard.py` measures all five positions, just the queried position and the remaining four. The effect is the difference in B minus A between a refresh on A's win and a refresh on A's miss. Dropping a position leaves other occurrences of its opponent eligible. `check_guard.py` enumerates both draws and all positions separately for these cases, then tests excluding both old response identities. The last version changes the scoring target. It keeps only old assignments and queries for which **all** new files would leave a score, and only rows with some eligible query. Coverage appears in `verified.json`.

The programs verify full assignment probability flow under conditional refresh and compute the expected number of changed opponent IDs. They use two different assignment implementations to solve the maximum-change problem. One supplies checked integer duals. The other also favors changing as many rows as possible. All percentages condition on these fixed models and answers. The numbers count edits, not utility or independence from the old release.

## Reusing the protected proposal

`renewal.FeedbackPlan` takes a matrix of legal assignments and a position fixed independently of the random old test. Each row in this matrix is one possible assignment for a single benchmark question and generator. Columns are fixed comparison positions. Entries are integer opponent identifiers. Use distinct assignment vectors. The default samples uniformly from the assignments keeping the queried opponent. Optional positive weights specify a different reference distribution. With a uniform distribution, `maximize=True` uses a deterministic permutation within each protected class. It maximizes the number of changed opponent positions and then the number of changed rows.

~~~python
from itertools import permutations
import numpy as np
from renewal import FeedbackPlan
rng = np.random.default_rng(42)
options = np.array(list(permutations([3, 4, 5])))
old = options[rng.integers(len(options))]
k = int(rng.integers(options.shape[1]))
plan = FeedbackPlan(options, k, maximize=True)
# Toy rule on the one observed comparison.
correct = old[k] != 5
new = plan.sample(old, triggered=correct, rng=rng)
assert new[k] == old[k]
~~~

Fix the policy before seeing any result. The old assignment must come from the stated distribution. The decision to refresh may depend on the selected display alone, including an independent random tie coin. Every model sees the same new assignment. This preserves the marginal law over new tests. It does not make successive releases independent, make a fixed hand-chosen historical file unbiased or cover outcomes from different positions. A singleton class cannot move. The example enumerates a finite legal set, so time and space grow quickly with the row size.

## All monotone triggers and repeated tests

The five threshold functions form a basis up to a constant. `monotone.py` checks every threshold and pair on the complete within-side support. It verifies the transposition identity with integers. It then applies the extra repeat constraint, records both directions of failure and computes scores under repeated updates with one random old comparison per row. Policies ending in `_1` through `_10` indicate how many updates have been attempted independently in each row. `_limit` is the limit for a fixed model and score table. No solver is replaced between steps.

`check_monotone.py` starts again from labeled positions and reconstructs the reported strict signs using integer numerators. It then builds a transition matrix on the six possible incumbent counts. The within-count distribution remains uniform when we start uniformly. The script verifies every mean, all strict probabilities and all tie probabilities for the two models at the top of the original release. For the specific released file it conditions on the time of first redraw and checks this against a direct update. Integer polynomial multiplication uses the opposite row order.

~~~bash
python3 - "$store/updates.json" "$store/literal.json" <<'PY'
import json, sys
x, y = [json.load(open(p)) for p in sys.argv[1:]]
for t,z in x["tasks"].items():
    print(t, y[t]["bounds"]["legal"])
    for k,r in z["tails"].items():
        a=y[t]["literal"]["original" if k=="uniform" else k]
        print(k, "random start", r["runner_gap_pp"], r["runner"], r["tie"],
              "fixed start", a["runner_gap_pp"], a["runner"], a["tie"])
PY
~~~

Each gap is in percentage points and subtracts the released leader from the released runner-up. The next numbers are probabilities in [0,1]. A strict pairwise win can occur while a third model leads both. All update procedures are hypothetical. Repeating these updates can change the distribution even when each update uses only one old decision. The random-start guarantee for the protected alternative applies at each fixed round when each new query position is independent and the decision uses only its current pair. It does not cover arbitrary use of accumulated information.

## Comparing two machines

For the same implementation and inputs, compare counts, categorical results and integer-based strict and tie probabilities exactly. Evaluate derived floating-point summaries separately. We reran the complete package on two CPU architectures. They agreed exactly on all cutoffs, signs and reported strict and tie probabilities. The largest absolute difference in the other summaries was below `5e-16`. A tolerance of `2e-11` on those summaries was ample. A difference on a discrete result requires investigation. Do not compare a hash of the printed decimals across numerical libraries as the sole check.
