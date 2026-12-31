# HotpotQA answer-only grades

The [pinned official evaluator, lines 8–54](https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py#L8-L54) defines both answer metrics. The [evaluation loop](https://github.com/hotpotqa/hotpot/blob/3635853403a8735609ee997664e1528f4480762a/hotpot_evaluate_v1.py#L76-L114) treats missing predictions separately from present strings. This implementation independently computes per-answer grades. It does no parsing, source extraction from model text, supporting-fact evaluation, joint scoring or averaging.

## Contract

The caller enforces the forecast lock before assessment and verifies the answer bank and its row order. Supply original zero-based Parquet indices from `hotpot_enroll.read()[1]["indices"]`, restricted to the appropriate side. Reorder the response rows identically. Each question appears once. To grade multiple generators or arms, concatenate columns in a documented order and split results accordingly.

~~~python
from rank2.hotpot_grade import grades

# After authorization. The split flag is mandatory.
out = grades(indices, answers, history=True)
em, f1 = out["em"], out["f1"]
~~~

`history=True` accepts only enrolled history rows. `history=False` accepts only enrolled assessment rows. A subset in arbitrary order is valid. Both arrays retain the supplied n × k shape, use float64 and have range [0, 1]. A present empty response is an answer. Missing values, ragged rows, repeated question indices and mixed sides fail. An empty request needs no source access. Pure functions `normalize(text)`, `score(prediction, reference)` and `grade_strings(answers, references)` take caller-supplied strings only.

The source is the single [pinned validation file](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet). Only `hotpot_enroll.read()` authorizes membership. The masked stage supplies the source path and integrity checks and, if needed, the original index-to-question mapping. Its earlier split never authorizes a request. Only after validating membership does [Arrow Dataset.take](https://arrow.apache.org/docs/python/generated/pyarrow.dataset.Dataset.html#pyarrow.dataset.Dataset.take) receive the requested row numbers and the two projected field names. Arrow may decode shared Parquet pages in native memory. Only selected rows convert to Python, with question order checked against enrollment and source integrity rechecked before converting answers. The module logs and stores nothing. Selecting a side cannot establish that forecast authorization occurred. That remains a caller responsibility.

## Metric details

1. Lowercase, delete ASCII punctuation without introducing spaces, remove the English articles at word boundaries, then collapse whitespace. Retain Unicode punctuation and accents. Use neither Unicode compatibility folding nor casefolding.
2. EM tests equality of the normalized strings. F1 uses multiset token intersection and the evaluator's precision, recall and harmonic-mean operation order, against the single reference. Token reordering can yield F1 one with EM zero. Two normalized empty strings yield EM one and F1 zero.
3. If either normalized answer is exactly `yes`, `no` or `noanswer`, unequal normalized strings always give F1 zero. Thus `no-answer` is atomic and `no answer` is two tokens. An explanatory suffix can matter even when a string starts with the right verdict.

Run `python3 -B -m unittest -v rank2.test_hotpot_grade`. Tests use invented strings and an intercepted scanner. The extra in-memory Arrow projection test runs if PyArrow is installed. No external evaluator is executed.

## Proposed sensitivity for grade error

Keep the official EM/F1 tables, actions, fitting, ties and question weights frozen. For each prespecified **linear assessment contrast**, pool identical normalized responses within a question across all generators, direct solves and conditions. A single disputed grade must affect all occurrences identically. For question `i` and class `c`, let `d_ic` be the component-weighted difference in probabilities of selecting that class, after averaging any judges or randomization. The observed contrast is `sum d_ic g_ic`. Opposing decisions on the same class cancel.

As a one-sided stress test for missing aliases, allow at most one previously rejected, nonempty candidate class per question to be a false negative. Use at most `m` affected assessment questions. For the lower endpoint, each question's largest adverse EM change is the maximum of zero and `-d_ic` over its eligible zero-EM classes. Subtract the sum of the largest `m` such changes. For the upper endpoint replace `-d_ic` with `d_ic` and add. This is exact under the stated independent class-change budget since each question can contribute only its largest eligible change. Include all nonempty responses for the conservative version. Also report the narrower subset with positive official F1, which probes partial matches and excludes atomic mismatches. Neither restriction asserts that any response is a true alias.

Report endpoints at 0.5%, 1% and 2% of assessment questions, rounded down, plus the smallest number of disputed questions sufficient to reach zero, or unattainability. As a broader check allowing false positives and negatives, use per-class adverse loss `max(d_ic,0) g_ic + max(-d_ic,0) (1-g_ic)` before the same maxima and sort. For F1 this yields a bounded-grade envelope. These are hypothetical grade-corruption bounds, with no replacement of the official metric or semantic relabeling. They do not cover historical mismeasurement changing the fitted policy, and a defective reference affecting many distinct answers in the same question would require a separate budget.
