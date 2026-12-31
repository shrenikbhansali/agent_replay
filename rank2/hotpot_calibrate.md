# Historical calibration for HotpotQA

This is the [NQ](veto_nq.py) and [SQuAD](span_calibrate.py) menu selector adapted to the [HotpotQA scoring design](../prereg/rank2_hotpot_scoring.md). The question is whether giving a single judge more informative evidence improves *what a trained selector can extract* beyond agreement, historical reliability and cheap use of the retrieved passages. The primary raw maxima remain separate.

## Caller contract

~~~python
from rank2 import hotpot_calibrate as hc

receipt, actions = hc.fit(train, test, history_em, tags)
# Freeze the receipt. Independently authenticate sources and replay before assessment.
# After authorization only
em_rows = hc.values(actions, assessment_em)
f1_rows = hc.values(actions, assessment_f1)
~~~

The two dictionaries have identical keys and their respective row counts. Keep **original generator roster order** throughout. An array of shape `(n,8,2)` indexes a question, a generator and a generation mode (C then O). C uses no passage to generate the answer. O uses the retrieved pair.

| Input | Required contents |
|---|---|
| `groups` | One aligned linked component ID per row, disjoint across history and assessment |
| `order` | Same eight original integer indices on both sides. Sort by decreasing history EM hit totals summed across questions and both modes, breaking ties by lower roster index |
| `answers` | Present raw answer strings of shape `(n,8,2)`, including blanks |
| `passages` | One joined BM25 pair R per row, including titles and bodies as rendered in the [enrollment](../prereg/rank2_hotpot_enrollment.md) |
| `scores` | Dictionary keyed by `(arm, tag)` for all nine combinations, each a finite array of shape `(n,8,2)`. Use the frozen log odds, arms `q`, `r`, `e` and the three distinct judge names in `tags` order |

Supply historical binary EM with the same three axes. The code recomputes the order using integer sums and verifies both supplied copies. The [HotpotQA answer normalizer](hotpot_grade.py) determines answer equality, word boundaries and passage occurrences. The code uses only the supplied history grades. The calling study handles source hashes, side authorization, answer alignment and grade access.

Pin `rank2/{hotpot_calibrate,hotpot_grade,veto_nq,helm_controls}.py` along with the upstream scorer and data reader. The JSON receipt includes aggregate counts, priorities, held-fold hits, selected rules, historical EM digest and an SHA-256 digest of **all** held-out choices, including intermediate choices. Recompute and require identical receipts before opening assessment grades. Fix numerical libraries and use single-threaded BLAS for replay. The digest alone cannot detect changes in inputs that leave actions unchanged. Keep the `Actions` object and per-question arrays private.

## Rules fixed before assessment

Training and portfolio scoring weight each question equally. All comparisons use the same priority and its first four and first eight generators. A tie in any slot decision goes to the highest-priority tied slot. There is no test-time mixing of modes or judges.

* `H` picks the historical leader. `plurality` picks the most frequent normalized answer, counting normalized-empty answers as a class. `weighted_vote` uses pooled integer history hit totals as vote weights.
* `containment` picks the first nonempty normalized answer appearing contiguously in normalized R, falling back to H. `supported_plurality` restricts plurality to these supported slots if any. Repeated matches, including overlapping ones, count in the lexical features. Text across the joined passage boundary can match.
* `learned` uses 28 features. Eleven describe answer length, emptiness, number content, lexical occurrence, position, overlap and passage length. The other 17 measure historical reliability and priority, agreement within the menu, support and their interactions. As in NQ, normalized-empty answers contribute no agreement to these learned features. The common reliability input is pooled history hits divided by twice the number of history questions.
* `cheap` chooses among the preceding six controls in the fixed tie order `H, plurality, containment, supported_plurality, weighted_vote, learned`. Select once **per generation mode**, maximizing total held-fold history EM hits at eight. Keep the same choice at four. Sort history components by SHA-256 of `rank2-forecast-0` concatenated with the component ID and assign cyclically to five folds. Every fold recomputes priorities, reliabilities and model training on the remaining folds. With two to four components leave one out. A single component falls back to `learned`. Refit for final predictions on all history. Held-fold totals are selection inputs and may overstate the performance of the chosen control.
* `max/r`, `max/q` and `max/e` pick the largest raw verdict. `full/r`, `full/q` and `full/e` add seven features to `learned` and fit separately for each mode, judge and arm. For score $s$, these are the score clipped to $[-15,15]$, $\tanh(s/6)$, positivity, the interaction of $\tanh(s/6)$ with support, the fraction of all menu slots scoring strictly below $s$, a maximum flag, and $\tanh((s-\max s)/6)$.

Use the original `veto_nq.logistic` fit with historical EM as the target, separate by generation mode. The unit weight per question is spread equally over the slots. Training-weighted centering and scaling use a scale floor of 0.1 and clip standardized inputs to $[-5,5]$. The quadratic penalty is $(4\|\beta\|^2+0.2b^2)/2$ for slopes $\beta$ and intercept $b$. Choose the largest fitted probability. Fit at eight and reuse that model at four, recomputing all features using only the four available answers and scores. `refit/learned` and `refit/{q,r,e}` instead train locally at four as a sensitivity check. They coincide with the original rules at eight. There is no tuning of thresholds, features, ridge or judges.

Every learned rule can use the lexical information from R, including for Q and E. Consequently `full/r-full/q` measures the incremental value of changing the **judge** input and retraining under common lexical access to R. E relies on privileged supporting titles. Differences between fitted policies include changes to their coefficients. A utility gain does not establish probability calibration or isolate a causal effect on judge reasoning. The learned selectors require historical labels. The verdict features additionally require all available slots to be judged.

## Private outputs and diagnostics

`actions.picks[mode][k][name]` contains original generator indices, with mode `c` or `o` and integer width 4 or 8. Each value has shape `(n,)` for a cheap policy or `(n,3)` for judge-dependent policies, columns in `tags` order. At eight the additional `core/learned` and `core/full/{q,r,e}` actions use all eight slots for feature construction but release one of the first four.

`values` accepts any aligned grade array of shape `(n,8,2)` in $[0,1]$. It verifies the action digest and returns a flat dictionary of vectors, one entry per question in grade units. Average the three realized judge-specific payoffs equally within the question. Multiply by 100 outside this module for percentage points. The following are representative keys.

| Key | Per-question quantity |
|---|---|
| `c/8/full/r` | Mean realized utility with C answers and the R verdict features |
| `o/4/full/e-cheap` | E calibrated utility less the history-selected cheap policy with four O answers |
| `c/8/oracle` | Best grade among available C answers, a hindsight ceiling |
| `o/delta/full/e-full/r` | The eight-minus-four change with E verdicts less the corresponding change with R verdicts |
| `c/release/full/r` | Utility of releasing any of eight minus utility restricted to the core, both using eight-slot features |
| `c/rerank/full/r` | Utility with eight-slot features restricted to the core minus ordinary four-slot utility |

Let $W_{4|8}$ denote the core payoff with eight-slot features. For `learned` and each `full` rule the exact item identity is
\[
 W_8-W_4=(W_8-W_{4|8})+(W_{4|8}-W_4).
\]
The first term isolates permission to release an entrant. The second isolates changed decisions among incumbents after seeing the extra answers and scores. Both may be negative. Subtract the same identity across arms to inspect the source of an expansion interaction. The intermediate decision still pays for eight slots.

For inference retain paired rows and resample entire linked components, taking the ratio of resampled utility sums to resampled question counts. Apply the same component draw to both modes, all judges, widths and policies. Separately report the equal-component sensitivity. This targets conditional performance of the frozen fit. It omits variability in fitting a new history and in generating new responses.

Run the synthetic checks with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m unittest rank2.test_hotpot_calibrate` from the project root.
