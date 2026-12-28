# Checking the one-bit experiment

A reviewer can recompute the public results with Python 3.10+ and NumPy 1.24+ on a CPU. No GPU, optimizer, hidden scoring grid, training run, paper repository or private credentials are required. Use a **new** temporary directory for the public inputs and local outputs. Only the two files pinned in `ppe.py` are downloaded (about 160 MiB). The scripts check their SHA-256 digests. Respect the original release terms. Assertions must be enabled.

~~~bash
sha256sum -c SHA256SUMS
python3 -m unittest test_feedback test_rectangle
store=$(mktemp -d)
python3 feedback.py "$store" --download --task all --save "$store/table.json"
python3 check_feedback.py "$store" "$store/table.json"
python3 rectangle.py "$store" --task all --save "$store/proof.json"
python3 report_feedback.py "$store/table.json" "$store/proof.json"
~~~

To work offline, copy `data.zip` and `board.json` from the pinned releases into `$store` and omit `--download`. The two saved tables are newly computed outputs. No copy is shipped here. To inspect only GPQA, omit `--task all` in both calls and skip the last command. The tiny counterexamples run as part of the unit tests without any data. Enabling `orjson` is optional.

## What is sampled

For each of the five tasks keep the recorded rows, answer occurrences, sides and histogram of pair repetitions. In each row draw two independent uniform legal assignments, old and proposed. Query one uniformly chosen old comparison on A. Either renew the whole row after a correct decision or do so after an error. Use the same resulting test for every model in that comparison. No outcome on the proposed pairs enters the draw. This is a hypothetical distribution over tests, **not** an account of how the original pairs were collected. Expected score differences are in percentage points. Probabilities are fractions. Strict means that the rival beats the released winner, excluding ties. A strict reversal in expectation requires opposite nonzero expected gaps. It is a different event.

* `feedback.py` uses the alternative sets from `audit_gpqa.py`. It calculates integer weights, the covariance check, strict probabilities and ties against every rival of the released winner using polynomial multiplication with integer coefficients. The labels `win` and `miss` specify which old outcome triggers a redraw. A different historical A gives a different distribution.
* `check_feedback.py` starts again from the public arrays. It enumerates the side permutations separately and tests the histogram. It explicitly enumerates **every** pair of old and proposed assignments and every queried position. It checks all expected scores and recomputes the released top two models' strict and tie probabilities with an independent integer convolution. The scripts use the same public parser and task list.
* `rectangle.py` checks a second derivation from all two-by-two rectangles without the extra repetition restriction, then counts the rows where imposing the restriction changes the support, and checks reversible single swaps. It includes an explicit four-comparison counterexample to extension of the sign proof.
* `report_feedback.py` cross-checks those tables and prints the consequences of comparing two other models on rows selected using A, with the same equal task weights as in the paper.

The report covers the 13 scalar models available for all five tasks. It excludes the length baseline. It recovers the released pair accuracy, a supplemental measurement within the larger suite. The additional scorer runs in the paper, including its controlled test starting from a fixed release, require new neural model calls and are outside this public-input demonstration.
