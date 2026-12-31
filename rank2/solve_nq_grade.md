# Natural Questions direct-answer scoring

This is the scoring module for strings supplied by an authorized caller. It reads only the original HELM Lite v1.0.0 Natural Questions archive and its previously published enrollment, forecast and assessment records. It never opens a new model output file or a new study lock.

## Definitions

The [HELM software v0.4.0 release](https://github.com/stanford-crfm/helm/releases/tag/v0.4.0) identifies the launch of HELM Lite v1.0.0. Its [Natural Questions scenario](https://github.com/stanford-crfm/helm/blob/v0.4.0/src/helm/benchmark/scenarios/natural_qa_scenario.py#L234-L246) represents answers as references with the [correct tag](https://github.com/stanford-crfm/helm/blob/v0.4.0/src/helm/benchmark/scenarios/scenario.py#L92-L106). The [metric driver](https://github.com/stanford-crfm/helm/blob/v0.4.0/src/helm/benchmark/metrics/basic_metrics.py#L425-L528) strips the completion and maximizes each measure separately over correct references. We use this source as the specification and check all outputs against the actual archived marks.

The three [HELM metrics](https://github.com/stanford-crfm/helm/blob/v0.4.0/src/helm/benchmark/metrics/basic_metrics.py#L109-L175) return values on the unit scale. A present empty or whitespace-only completion receives zero on all three. A missing completion is an invalid input.

* `exact_match` compares outer-stripped strings with case, punctuation and interior whitespace retained.
* `quasi_exact_match` uses lowercase, deletes ASCII punctuation, removes standalone English articles and collapses whitespace. It uses no NFKC transformation or case folding. A nonblank prediction such as “the” can normalize to empty and match a similarly normalized reference. A raw blank still scores zero. Use `normalize(text)` for normalized comparisons and account for this blank distinction in any inferred grade equivalence.
* `f1_score` uses sets of distinct normalized whitespace tokens, so repetition does not count twice. Compute set precision and recall and take their equally weighted harmonic mean following [NLTK's set measure](https://www.nltk.org/_modules/nltk/metrics/scores.html#f_measure). An empty token set or zero overlap gives zero. There is no special rule for yes/no answers.

## Calling convention

~~~python
from rank2.solve_nq_grade import check_archived, grades

validation = check_archived()
# The caller authenticates the new prediction file and authorized split.
out = grades(indices, answers)
~~~

`check_archived()` verifies the old forecast/assessment pair, stage and enrollment hashes, 1,000 original positions, 333 history rows, and the closed and open banks in roster order. For all 31 generators in both modes, it joins the original instance, prediction and unperturbed trial-zero metric records by ID. It checks the full multiset of correct reference strings on each row across all 62 inputs, then checks the archived grades against both original split digests. It recomputes 62,000 predictions times three metrics. Exact and quasi-exact values must agree exactly and set F1 must agree within $10^{-12}$. A discrepancy raises an exception. The return value contains aggregate counts, numerical agreement diagnostics and old release hashes.

`grades(indices, answers)` expects distinct zero-based positions in the original sorted-ID stage, in the caller's desired order, plus an aligned nonempty rectangular matrix of strings. It authenticates the old release again and compares correct references from the first generator in both views. Each of the three result arrays is float64 with the same dimensions as `answers`. The caller is responsible for running the full archive audit first, preserving the generation trim and authorizing each split. Call `grade_strings(answers, references)` for an entirely in-memory calculation with one list of correct strings per row.

Run `OPENBLAS_NUM_THREADS=1 python3 -B -m unittest rank2.test_solve_nq_grade` for the synthetic suite. It uses simulated ID permutations, two views, multiple correct and incorrect reference tags, blank and normalized-empty edge cases, and tests for drift in archived grades and source alignment. No actual benchmark files are required.
