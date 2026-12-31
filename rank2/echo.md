# Checkpoint reuse for solving and checking

[echo.py](echo.py) takes only in-memory panels. It separates historical fitting and held-out action construction from the later assessment of those actions. The [design note](alternative_discovery.md) motivates the question. The final quota policy below fills any shortfall. This is a change from the initial proposal.

## API and safeguards

~~~python
from rank2 import echo

train = echo.Panel(train_scores, train_direct, train_answers, train_fallback, train_groups,
                   passages=train_passages, related=family_mask)
test = echo.Panel(scores, direct, answers, fallback, groups,
                  passages=passages, related=family_mask)
actions = echo.fit(train, test, train_direct_y, train_y, normalize=normalize,
                   tags=tags, weighting="item", quota=.25)
receipt = actions.receipt
# Save and seal receipt, hashes of data, links, priorities, normalizer and code externally.

# Only after verifying seals and reconstructing the identical receipt
per_question = echo.values(actions, direct_y, y)
report = echo.analyze(actions, direct_y, y, draws=16384, seed=2026123243)
~~~

* Run separately per bank and information condition. Provide \(n\times3\times k\) finite higher-is-better checker scores, \(n\times3\) raw direct strings, \(n\times k\) raw candidate strings, \(n\) zero-based candidate indices for a single cheap fallback \(B_i\), and \(n\) component IDs. Use the same checkpoint order in both roles and a fixed ordering of \(k\) candidates from highest to lowest historical priority. The earliest candidate wins an exact score tie. Each checker \(t\) returns an original candidate \(V_{it}\). It never receives the solver's response \(D_{ij}\) as another candidate.
* Use three distinct checkpoint tags without slashes. Group IDs must be globally stable and disjoint across history and assessment. Supply ordinary one-dimensional arrays of homogeneous IDs. Use "item" for equal question mass with linked components (HotpotQA). Use "group" for equal component mass then equal question mass inside each component (SQuAD and NQ). Weights apply to history as well. The caller owns enrollment, normalization, historical order, and cheap selection. Fix priority using only history, and preferably use out-of-fold \(B\) choices in history whenever its construction involves historical outcomes.
* Optional passages are \(n\) aligned strings for cheap lexical features. Omit them on both sides of a question-only run. Optional "related" is the same length-\(k\) Boolean vector on both sides. True entries identify generators to remove in a raw secondary rerank. At least one generator must remain.
* Supply the study's EM normalizer. Whitespace-only normalized answers are empty. Nonempty normalized equality defines confirmation even if the archive grades two matching strings differently. For NQ, lock strict stripped equality and use the actual archived grade of the selected candidate unless an independently justified different protocol was registered. Supply binary candidate EM grades \(n\times k\) and direct EM grades \(n\times3\) in exactly the panel order. Pass None in both direct-grade arguments when no trustworthy direct EM is available. Solver inputs still participate in verification, but policies returning a direct answer and diagnostics requiring direct grades are omitted.
* Keep the Actions object private. Only its JSON receipt is intended for promotion before assessment. Its "actions" SHA256 binds effective test choices, confidence ranks, labels, groups, votes, support flags and receipt fields. The caller must authenticate the input files, tags, split, normalization and code including [veto_nq.py](veto_nq.py) and its import [helm_controls.py](helm_controls.py), and check the prior receipt before supplying assessment grades. An in-memory digest check cannot replace that gate. Pin NumPy, SciPy and single-threaded BLAS for replay.

## Assignment and quotas

Let \(A_{ijt}\) indicate confirmation. "same" averages all three \(j=t\) pairs, "cross" all six \(j\ne t\) pairs. Both laws integrate all their cells on every question. Both preserve the solver and checker marginal assignments exactly. The off-diagonal pairs can still share training data, architecture, evidence and systematic errors.

For selective release, serve mass \(\alpha\) in **each** ordered cell. In a raw cell with agreement rate \(m\), serve each confirmation with probability \(\alpha/m\) if \(m\ge\alpha\), and serve no disagreements. If \(m<\alpha\), serve every confirmation and each disagreement with probability \((\alpha-m)/(1-m)\). Both paths release the same actual checker candidate. Probabilities are integrated. No rows, grades, models or draws are removed. The shortfall rule remains defined for \(m=0\). It does not support an interpretation as confirmation alone. Report "cells" in the receipt, "shortfall_draws", "cluster/slack" (nested), and "metrics" entries for each "cell/solver/checker/..." before interpreting the primary contrast. For confidence-ranked gates, sort descending and fractionally serve the whole cutoff tie at a common probability.

"metrics" maps each key to point, lower and upper in fractions. Its principal key "quota/gain" is crossed minus same **correct releases per submitted question**, equivalently the reduction in incorrect releases at fixed quota. "quota/precision_gain" divides by the quota. The two cyclic permutations have separate "quota/cycle1_gain" and "quota/cycle2_gain" entries. Base "quota/" payoffs for all controls count correct releases per submitted question. Contrast keys include "quota/fit_gain", "quota/first_gain" and "quota/cross_minus_v". The analogous "full/" keys cover serving everyone.

| Policy suffix | Fixed quota | Full service |
| --- | --- | --- |
| same, cross | Confirm \(V\) against \(D\), uniform thinning and fill | \(V\) on confirmation, \(B\) otherwise |
| first_same, first_cross | Confirmations first, then disagreements, ranked by checker confidence within each stratum | — |
| fit_same, fit_cross | Learned probability that \(V\) passes, given both outputs | \(V\) on confirmation, otherwise a learned choice of \(V\) or \(B\) |
| v | Learned checker-only confidence | Raw checker \(V\) |
| b | Learned cheap confidence | Cheap \(B\) |
| db | Confirm \(B\) against \(D\), release \(B\) | — |
| d | Learned confidence in \(D\) with no candidate bank or checker | Standalone \(D\) |
| dd | Confirm the first solution against a second direct solver, return the first | — |
| fit_dd | Learned confidence in first solution given both | Learned choice between two direct solutions |
| dd_history | — | Return historically more accurate of two direct solvers, tie within \(10^{-12}\) weighted hit totals favors earlier tag |

Direct pairs always average the six ordered distinct checkpoints. "db", "v" and "d" use three cells, "b" one. All have the same quota. Only the same and cross laws also match both role marginals. Two direct calls, one direct call plus a cheap selector, and a full candidate bank plus verdicts are different resource commitments. The full policy's fallback is a predetermined cheap bank member. Report the separate direct-only policies even when an expensive slate is already available.

### Calibration

All fits use historical EM only. The shared ridge-logistic primitive standardizes by weighted training mean and SD with SD floor 0.1, clips standardized features to ±5, and penalizes slopes at 4 and intercept at 0.2. Historical sample weights sum to the historical question count, split equally across ordered role cells per question. Predicted scores are rounded to integer billionths for exact ties. Confidence fits target the grade of the designated output. A route fit uses only historical disagreements where the choices have unequal grades, preserving prefilter weights. The verdict route trains only on non-confirmations. A tied route favors \(B\) or the second direct solver. With no eligible training rows, the route prediction is one half.

* Text features are padded normalized passage occurrence, normalized empty, log raw character and normalized token lengths, digit, yes/no, newline, relative first match position, log occurrence count including overlaps and fraction of normalized tokens in passage vocabulary. These are lexical diagnostics, never correctness tests. Candidate features add vote share across the original slate, share × support, repeated-class flag and reciprocal priority rank. Empty strings have zero votes.
* Checker confidence adds checker indicators, clipped and tanh-transformed top score, clipped margin to the best different normalized class, rival existence and margin × vote share. Direct confidence uses only direct text features and checkpoint indicators. Direct-pair models concatenate the two direct feature vectors and confirmation.
* Separate fits for same and cross add solver features to checker features, agreement, solver vote share and presence, score gap to its best matching candidate, agreement × share and agreement × margin. Full-service routing adds \(B\)'s features and \(D\)-\(B\) confirmation. Calibration can absorb some assignment effects. A raw agreement advantage need not generalize to these stronger procedures.

## Mechanism and bounds

"natural/same/" and "natural/cross/" include agreement, wrong release, correct release, both wrong (cofail), both right, agreement while both wrong (cofail_agree), conditional matching among both wrong, oracle success, conflicting matched grades, and both-right disagreements when defined. The corresponding "_excess" entries use **same minus cross**. In particular "wrong_excess" measures extra wrong releases without equalizing coverage. "full/.../repair", "damage" and "change" measure gains, losses and class changes relative to \(B\) in the simple full policy.

For the wrong-verdict pool \(W_i\), "mechanism/echo" is the item mean of

\[
 \tfrac13\sum_{j\in W_i}\left(A_{ijj}
       - |W_i|^{-1}\sum_{t\in W_i} A_{ijt}\right).
\]

Empty pools contribute zero. This compares the observed assignment to a uniform permutation within the failed positions. "mechanism/cofailure" restricts \(W_i\) to positions with both roles incorrect. The variants "stratified" and "cofailure_stratified" also preserve checker passage support and whether the selected class has repeated votes. The "_opportunity" flag requires an eligible pool with at least two distinct checker classes and at least one direct match within that pool. "reduced/" repeats mechanisms and natural rates after the specified family removal and recomputes votes on retained candidates. These are hindsight decompositions. Their validity requires no exchangeability claim. They concern recorded EM failures, which can reflect aliasing.

The receipt's "caps" aggregate signed cross-minus-same mass at each question before maximizing. "slot" allows any binary grades on candidates. "class" merges equal normalized strings first. The attainable extremes are the respective sums of all positive or all negative coefficients. "single" instead uses each row's most positive or negative class coefficient or zero, since at most one class can pass. These bounds are sharp over their stated grade sets with fixed actions. "diagnostic/class_conflict" and "diagnostic/multiple_positive_classes" check the two extra restrictions. A nonzero conflict invalidates both restricted envelopes for that archive. Several positive classes invalidate the single-reference envelope alone.

## Uncertainty

"values" returns individual contributions before weighting. "analyze" additionally computes conditional ratios, ordered cell statistics and two cyclic gains. It resamples paired linked components with the same draw for every method in a run. Item weighting defaults to multinomial draws of as many components as observed, using all their member rows. Group weighting defaults to independent unit-mean exponential multipliers on equal group masses. Both renormalize after weighting. Override "bootstrap" with "multinomial" or "exponential". Reuse the same seed and complete ordered component set across paired runs. This alone does not give an interval for a difference across runs. Compute paired differences using common draws for that purpose. The bootstrap conditions on history, all fitted choices and model roster. It recomputes cutoffs and all tie probabilities, including fill, within every replicate. Intervals are the 2.5th and 97.5th percentiles. Undefined ratios have no interval if any draw has zero denominator, and "undefined_draws" records the count.

"cluster" supplies a second calculation with component-summed influence terms, finite component correction \(G/(G-1)\) and \(t_{G-1}\) quantiles. For \(m>\alpha\) the raw cell influence is \((\alpha/m)A(Y-p_1)\), where \(p_1\) is checker success conditional on confirmation. Below quota it is \(Y-EY-[(1-\alpha)/(1-m)](1-A)(Y-p_0)\), with \(p_0\) conditional on disagreement. Combine signed cell influences before clustering. At a quota kink the linearized test is omitted. "slack" requires every simultaneous one-sided Bonferroni lower bound at family error 0.025 to exceed the quota. Near a kink neither a simple smooth approximation nor ordinary resampling is automatically reliable. Treat a claim about pure confirmation as unsupported without slack. The directional "p_greater" is absent at zero estimated variance. The harness does not implement multiplicity or inferential gatekeeping across hypotheses. Those must be fixed by the caller.

Synthetic checks run with

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m unittest -v rank2.test_echo
~~~
