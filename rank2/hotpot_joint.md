# Assignments indistinguishable on every triple

[The audit](reading_audit.md) proposes a stronger constraint on [the cohort experiment](hotpot_coord.md). Both cohorts draw uniform two-of-four retrieval masks and exactly four of eight generators receive evidence on each question. Relative to independent cohort masks, preserve the joint distribution of the generation modes of **every three named systems**. As before, each question has fixed answers and scores for both generation modes. The selector sees one answer per system. Within a ranking, exact score ties prefer the smaller historical index.

## Six laws suffice

The masks in order are `0011, 0101, 0110, 1001, 1010, 1100`. Group the complementary masks into classes `(0,5), (1,4), (2,3)`. Assign one of the three classes uniformly to the incumbents. Map it through a permutation of three classes to the entrants. Draw each orientation independently and fairly. These six laws each put mass 1/12 on twelve cells.

Given a complete mask on either side, every opposing bit is fair. Any mixed triple has just one bit from one side, proving agreement. Conversely, observing two specific exposures on a side identifies its entire mask. Triple agreement therefore implies fairness of every opposing bit conditional on that mask. Fairness of two binary bits implies equal probabilities for both-one and both-zero. In a two-of-four mask those two events identify complementary masks. Applying the reasoning in both directions forces every 2 × 2 class block to be constant. The remaining coupling of uniform classes is doubly stochastic after scaling by three. Decomposition into permutations proves that the six-law optimization is exact for every linear utility. A mixed quartet can identify both full masks by its all-ones event.

The identity class assignment `balanced` is the fair mixture of `same` and `complement`. It is a fixed history-free comparator. Its constituents individually fail even cross-pair agreement. The six legal laws average to `uniform`, independent cohort masks. The unrestricted 720-way optimization and the cross-pair-only constraint are different studies. This module uses neither for its fitted policy.

## Pure Python API

~~~python
from rank2 import hotpot_joint as joint

f = joint.fit(R_history, em_history, weights=None)
receipt, actions = joint.seal({"R": R_test, "Q": Q_test}, f,
                              normalized_answers=classes, weights=None)
# Caller seals f, receipt and source/alignment provenance before grading.
r = joint.assess(R_test, em_test, f)
q = joint.assess(Q_test, em_test, f)
interaction = r["history_gain"] - q["history_gain"]
fixed_interaction = r["balanced_gain"] - q["balanced_gain"]
f1 = joint.assess(R_test, f1_test, f)
~~~

* Each score bank is a list of J arrays or one array of shape `(J,n,8,2)`. The final axes are historical system index and mode (cold, retrieved). Grades and optional normalized answer strings have shape `(n,8,2)`. Equal question weights are the default. Use the same item ordering, judge ordering, system priorities, answers, retrieval versions and slot meanings throughout a panel. The caller authenticates these alignments, freezes the historical EM fit on R and runs all analysis gates. No file access, random draws or grading occur here.
* `fit` pools utility across judges before optimizing **one common permutation**. Its JSON fields include `pi`, `pi_low`, maximizing and minimizing tie counts, `high`, `low`, `spread`, `gain` and all six objectives in `values` under `p012` through `p210`. The digits are the three zero-based image classes. Exact integer comparisons preserve the supplied binary64 grades and weights, with rational weights supported. Lexicographically earliest assignments resolve objective ties. The historical minimum is a stress control. An optimized historical gain is an in-sample statistic.
* `policies(X,f)` returns a JSON receipt and private arrays for one condition. `seal` accepts either an ordered mapping or one score bank (key `single`), and returns a JSON receipt and a private dictionary of these arrays **by condition**. The private `slots` array gives the ID `2*system+mode` of the winning slot for each judge, question and mask pair. The other arrays are integer slot counts of shape `(n,8,2)` pooled over judges with denominator `36*J` per question. SHA-256 receipts use little-endian int32 action arrays and float64 scores. Keep all question-level arrays and strings private.
* `assess` produces per-question grade vectors pooled over a uniform single judge. Keys include `incumbent`, `entrant`, `uniform`, `history`, `history_low`, `balanced`, `same`, `complement` and the six `p...` laws. Suffixes `_gain`, `_expansion`, `_oracle`, `_oracle_gain` and `_loss` give the difference from independent, gain over the incumbent four, best available grade, its difference from independent and its gap above the realized grade. The law effect on full-menu level equals the law effect on expansion since the full incumbent law is fixed. `item_high`, `item_low`, `item_span` and their `_oracle` versions allow hindsight per item, still requiring one common permutation across judges. Do not choose a policy from assessment rows. Use the intended paired question-level inference.
* The sharp single-condition departure and diameter for legal triple assignments are 1/12 and 1/6 for realized selection and 1/18 and 1/12 for oracle coverage. Given the two classes, only the orientation pair missing both cohort leaders can contribute a two-class interaction. This reduces the effect to one quarter of a three-by-three backup matching effect. The [audit](reading_audit.md) gives the bounds and witnesses. The module checks these limits for bounded grades. Opposite signs on the same answers under two judge prompts can attain twice the departure bound.

## Exact fixed-policy grade-free caps

For each law `L`, inspect `receipt["caps"]["R"][L]` and `receipt["caps"]["R-Q"][L]`. Pair keys follow insertion order. These bound the fixed law's gain against uniform and the **difference of the two gains**, respectively. They are conditional on the supplied actions. Thresholds or historical selection cannot change after seeing these caps.

For a contrast let $d_{is}$ be its signed pooled mass on slot $s$ of item $i$. Compute it by adding signed integer counts across all judges and conditions first, dividing once by $36J$. The sum within each item is zero. For arbitrary fixed grades in [0,1], the sharp upper endpoint is $\sum_s\max(d_{is},0)$, half the absolute sum. Assign one to positive coefficients and zero to the rest to attain it. The lower endpoint is its negative. For an interaction this is the half-norm of a signed contrast, potentially involving four laws.

* `slot_tv` uses a separate unknown grade per slot, shared across judges and conditions.
* With `normalized_answers`, `class_tv` first adds signed masses of identical normalized answers within each item across both generation modes. It is sharp for arbitrary grades shared by class. Use the official normalizer, including its empty string class. This bounds F1 but need not be attainable under actual token overlap.
* For one-reference EM, at most one class can be correct. The minimum and maximum class coefficients, also allowing zero for an unmatched reference, give the sharp endpoints `em_low` and `em_high`. These may be asymmetric. All aggregate endpoints allow independently varying reference strings across questions. A common class appearing in different questions is not tied across questions.

Each summary returns exact decimal integer strings `numerator` and `denominator`, normalized values in grade units, and counts of nonzero item contributions. For another fixed linear contrast or private itemwise diagnostics, pass a zero-total signed integer array to `tv_caps(coefficients, denominator, normalized_answers=classes, weights=None)`. It returns the aggregate summary and item vectors. For example, coefficients for a single balanced gain are `actions["R"]["balanced"] - actions["R"]["uniform"]`, with denominator `receipt["denominator"]`. Summing separate TV caps instead of signed counts can lose exact cancellations.

Run `python3 -B -m unittest -v rank2.test_hotpot_joint`. Synthetic tests check every named triple, distinguishing quartets, exact fitting, direct eight-system rankings, tied decisions, class collapse, cancellation and sharp witnesses.
