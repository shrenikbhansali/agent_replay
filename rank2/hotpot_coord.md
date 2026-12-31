# Crossed HotpotQA assignments

This library implements the fixed cohort experiment in [the reading proposal](reading_proposal.md). The module performs no file access or random sampling. Applications must enforce the splits, source and forecast locks. Run `python3 -B -m unittest -v rank2.test_hotpot_coord` for synthetic checks.

## Intervention and estimands

The eight systems are in frozen historical priority order. The first four form the incumbent cohort and the last four the entrants. Evaluate one judge at a time, on the same question and with the same judge prompt for every cell in a given comparison. Each system produces exactly one of its two fixed responses, cold (0) or with the BM25 pair (1). Each cohort receives one of the six two-retrieval masks, ordered `0011, 0101, 0110, 1001, 1010, 1100`. Each of these six masks must have probability 1/6 **in each cohort on each question**.

An admissible deployment always uses four contextualized generations, eight generator calls and eight verdicts. The incumbent and entrant *standalone* answer arrays, winners, grades and every statistic of those within-cohort objects have exactly the same marginal distribution across laws. Their joint dependence can change. Priorities, stored outputs and scoring must be independent of the realized pairing. A judge comparing several candidates in one prompt would require a different analysis. Equal exposure counts do not guarantee equal token or compute costs.

Use `history_gain` on R as the deployable contrast, paired with `history_gain` on Q using the **same learned permutation**. The sign of the R-minus-Q difference describes a change in utility from coordination when the judge sees evidence. Any level gain in these comparisons is exactly the expansion gain difference because the incumbent lottery is common. The selector's loss and the available grade coverage may both change. The raw gain alone cannot attribute the mechanism. For F1 reuse the same EM-trained permutation.

## Integration

~~~python
from rank2 import hotpot_coord as co

# Histories, questions and columns already aligned by caller.
f = co.fit(x_history_R, y_history_em, question_weights)
receipt_R, private_R = co.policies(x_R, f)
receipt_Q, private_Q = co.policies(x_Q, f)
# Seal the fit and receipts before opening assessment labels.
z_R = co.assess(x_R, y_em, f)
z_Q = co.assess(x_Q, y_em, f)
paired = z_R["history_gain"] - z_Q["history_gain"]
z_f1 = co.assess(x_R, y_f1, f)
~~~

All numeric banks have shape `(n,8,2)`, with historical system index followed by mode. Finite scores are higher-is-better. Exact model ties favor lower historical index, including every between-cohort tie. Grades are in [0,1]. Answer strings, generator ordering and passage retrieval are outside this library.

* `fit` returns JSONable fields `pi`, `pi_low`, `ties`, `ties_low`, `F` (6 × 6 mean utility), `high`, `low`, `uniform`, `gain`, `spread` and exact integer table metadata. Permutations are zero-based, mapping incumbent mask to entrant mask. The historical best is the first lexicographic maximizing permutation. `pi_low` is a historical stress control. All 720 objectives are compared as integers. The stored scores and grades are read as binary64. Float weights retain their supplied binary values and are normalized by their exact sum. For exact equal-component weights supply a list of `Fraction(1, component_size)` from `fractions`. A displayed float tie need not be an objective tie.
* `policies` has no grade argument. Its receipt records masks, law numerators out of 36, exact between-cohort score tie count across all cells, score digest and action digests. Private integer arrays `inc_slots` and `ent_slots` have shape `(n,6)`, and `slots` has shape `(n,6,6)`. Slot ID is `2 * historical_index + mode`. All other arrays have shape `(n,8,2)`. These are integer selection masses out of 36, including `incumbent`, `entrant`, `uniform` (independent), `history`, `history_low`, `same` and `complement`. The latter two pair masks by relative position in each cohort, with equality or bitwise complement. Only receipts and aggregate summaries are suitable for public logs.
* `assess` returns a flat dictionary of per-question vectors in grade units. Each law name alone is its expected eight-reader grade. Suffixes `_gain`, `_expansion`, `_oracle`, `_loss`, `_opportunity`, `_switch`, `_repair` and `_damage` give the difference from independent, difference from the incumbent, best available grade, oracle regret, new oracle coverage over incumbent, probability an entrant wins, positive grade change and absolute negative change. For EM the last two equal the repair and damage probabilities. Also available are `incumbent`, `entrant`, `incumbent_oracle` and `entrant_oracle`.
* `item_high`, `item_low` and `item_span` describe per-question clairvoyance. `item_headroom` is high minus independent, `history_regret` high minus historical. `sharp(scores,y)` returns these endpoints as `high` and `low` along with private `pi_high` and `pi_low` permutation witnesses of shape `(n,6)`. A separate `global_fit(x_R,y_em,w_assessment)` produces the best and worst **common** law in hindsight. Pass it to `assess(..., global_result=g)` for `global_high`, `global_low`, their usual suffixes, and `global_span`. These fitted hindsight rows can be negative in the span contrast for particular questions. Their weighted aggregate is nonnegative. A history forecast cannot use this object.
* With a uniformly chosen judge, integrate **payoffs** using paired judges. Per-judge fits allow the permutation to depend on judge identity. To require one common permutation, call `fit_shared([x1_R,x2_R,x3_R], y_em, w)` on historical scores, then use that same object in all six R/Q policy calls. The retrospective counterpart is `global_shared`. These optimize the mean utility tables. Averaging the per-judge hindsight maxima permits more information. Fix the intended scope in advance. Never maximize the realized assessment utility over scope choices.

Aggregate paired vectors using the intended question weights and linked question uncertainty. Keep the 36 cells and the judges within each question. Common hindsight fits are descriptive upper bounds. Their in-sample selected values have optimization bias. Conditional intervals for frozen historical decisions and apparent historical high–low spreads answer different questions.

## Proof of optimality and sharp diagnostics

For a fixed judge let $F_{ab}$ denote the mean utility for mask pair $(a,b)$ with the target weights. Multiplying any admissible joint probability table by six gives a doubly stochastic matrix. Each permutation matrix has six nonzero entries. By the Birkhoff–von Neumann decomposition, linear utility attains both extrema at such matrices. Exhaustive optimization of $\sum_a F_{a,\pi(a)}/6$ therefore solves the common-law problem over **all** couplings with the stated marginals. Independent allocation averages every cell with mass 1/36.

### Per-item endpoints, including fractional F1

Rank the twelve cohort winners (six copies from each cohort) by the fixed score order. Resolve remaining copy ties by mask ID. They cannot affect a cross-cohort meeting. In prefix $r$ let $h_r$ be the greater cohort count. A six-copy set of match winners is attainable exactly when it contains at least $h_r$ members in every prefix. Indeed, each loser requires a distinct earlier winner of the opposite cohort. For either side, the count of available opposite winners less previous same-side losers is nonnegative by the prefix inequality. Scanning from the front and matching each loser to an unused earlier opposite winner constructs a witness.

For binary grades let $c_r$ count successes in prefix $r$. Among six-element sets with $s$ successes, taking the earliest $s$ successes and earliest $6-s$ failures maximizes every prefix count simultaneously at $\min(s,c_r)+\min(6-s,r-c_r)$. Requiring these counts to be at least $h_r$ gives the exact interval

$$
\frac16\left[\max_r\{h_r-(r-c_r)\},\quad 6-\max_r\{h_r-c_r\}\right]
$$

including the empty and full prefixes. Randomizing the endpoint matchings fills all intermediate mean grades.

For arbitrary bounded grades rewrite each constraint as a capacity $6-h_r$ on the suffix after $r$. The feasible partial sets form a matroid. They are hereditary. If independent sets $I,J$ satisfy $|I|<|J|$ and no element of $J\setminus I$ augments $I$, each such element lies in a suffix saturated by $I$. The largest of these nested saturated suffixes contains all of $J\setminus I$. Inside it $J$ cannot be larger than $I$, and outside it $J$ is contained in $I$, a contradiction. A matching exhibits rank six. Greedy acceptance in descending or ascending grade order thus produces optimal bases. The code constructs each matching, checks that the actual winning slots are the chosen multiset and also checks the binary formula whenever applicable. Synthetic tests compare greedy to all permutations across all 924 cohort interleavings and test repeated winning slots and tied scores.

### Two sharp caps

For grades in [0,1] any two admissible laws differ by at most **1/2**, and any law differs from independent by at most **1/3**, per question and judge. The strongest slot among all sixteen wins whenever exposed. This happens in exactly three rows (or columns) whose contribution to utility is identical under every law. This proves the first bound. When both modes of one generator tie for strongest, fix either as the distinguished slot.

For the second bound first take binary grades and a permutation. Delete those three invariant rows, transposing if needed. Suppose $k\le3$ remaining matched cells succeed. For every two such successes, at least one of their two crossed cells succeeds. If the winners belong to the same cohort, the stronger beats the other's loser. Otherwise the winners meet in one crossed cell. These crossed pairs are disjoint as cell sets. Hence the independent grid outside the deleted rows contains at least $k(k+1)/2$ successes. The advantage over independent is at most $k/6-k(k+1)/72\le1/3$. Complementing the grades gives the opposite bound, threshold integration handles [0,1] grades, and mixtures cover all couplings.

Both bounds are attained together. Rank the first incumbent's cold slot highest, then the first entrant's cold slot. Next rank the retrieved slots of the other three systems on each side, alternating incumbent then entrant by relative index. All remaining slots rank lower. Only the three retrieved incumbent slots among those six are correct. Same masks give $3/6$, complement gives zero, and independent gives $6/36$. This is a synthetic configuration, with no implication for the observed effect size.

## Separate sensitivity questions

* Before grading, `em_bounds(normalized_answers, coefficients)` computes a sharp itemwise range over arbitrary single reference strings. For example use `(private_R["history"] - private_R["uniform"]) / 36.` as coefficients. Sum signed masses across all judges and treatments of a contrast before calling, with the intended averaging weights. Supply identically shaped strings from the official answer normalizer. Only one normalized answer class can match. The attainable endpoints are the extremes of the class sums and zero, including the empty normalized answer class and an unmatched reference. This is an EM bound only.
* `coin(scores,y)` compares split versus synchronized fair coins over whole-cohort retrieval, with four contextualized generations only **in expectation**. It returns `split`, `synchronized` and `gain` and their oracle counterparts. For binary cohort coverage $C_g,D_g$, expanding the OR gives split-minus-synchronized oracle gain $(C_1-C_0)(D_1-D_0)/2$. This is a larger exposure intervention.
* `marginal_bounds(scores,y,two_each=False)` weakens the law to half exposure per system and exactly four contextualized generations. Setting `two_each=True` also imposes two per cohort. Neither preserves uniform mask probabilities within cohorts. Conditional on the strongest slot being absent, any remaining attainable winner can receive the entire residual half mass by pairing its realizing mask with the complement. Thus averaging the strongest grade with the best or worst backup grade gives sharp endpoints for this weaker question.
