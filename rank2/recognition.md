# Can passage verdicts help among answers the same judge did not propose?

[Registration](../prereg/rank2_recognition.md) · [Pure implementation](recognition.py) · [Synthetic checks](test_recognition.py)

The direct proposals are two observed strings generated without the menu. Write Q for question only and E for the evidence arm, including the retrieved R arm where appropriate. Work separately for each question, generator bank and judge. Mark **all** candidates whose normalized answer equals either direct proposal, whether correct or wrong. The controlled comparison removes those slots from release under both verdict orders.

## Usage and units

```python
from rank2 import recognition as r

a = r.fit(scores_q, scores_e, answers, direct_q, direct_e, fallback,
          normalize=normalize, tags=tags)
receipt = a.receipt
# Grade only after the experiment's authorization and seal checks.
rows = r.values(a, y, y_direct_q, y_direct_e)
primary = rows[f"{a.k}/nonmatch"]
one_judge = rows[f"{a.k}/nonmatch:{tags[0]}"]
conditional = r.conditional(rows, a.k, weights)
joint = r.compatibility(rows, a.k, weights)
```

Use one fixed order of `n` questions, three distinct ordered judge tags and `k` candidate slots sorted by historical priority, best first. Scores have shape `(n,3,k)`, candidates and their grades `(n,k)`, direct strings and their grades `(n,3)`. Supply finite floating point verdicts, larger preferred, ties to the earliest column. Use `fallback={4: ids4, k: ids_full}` with two integer vectors of length `n` giving **zero-based priority-column indices**, in the allowed prefix. These are already frozen learned choices for each width. The function does no training or input loading. The caller authenticates the source files, order, alignment, code, normalizer and historical choices.

`a.picks[w]` contains private `(n,3)` indices for each policy at width `w`. Missing actions have ID −1. `a.marked` stores the union mask. Only `a.receipt` is intended for publication. Its digest covers policy IDs, masks, prefix diagnostics and matching statistics. Counts under each string width sum over **3n** judge–question pairs, without study weights. Counts of slots sum over **3nw** possible slots. Keep item-level outputs private.

`values` returns one vector in [grade units](../prereg/rank2_hotpot_trial.md) per key, averaging three paired judges **within** each question. Each key also has a `:tag` version with a single judge. Preserve the parent study's weights and linked groups. For example, combine question weights proportional to inverse article size for equal-article evaluation. Use one linked interval on the paired difference. Never count judges as independent clusters. `conditional` and `compatibility` normalize supplied nonnegative question weights and allow `tag=...`. Uniform question weights are the default. They return descriptive aggregates. For uncertainty on a conditional ratio, resample numerator and denominator jointly with the original linked units.

## Reading the contrasts

For `w` equal to 4 or `k` prefix the following keys by `f"{w}/"`.

| Keys | Meaning before averaging |
|---|---|
| `q`, `e` | Raw top verdict's candidate grade |
| `solve_q`, `solve_e` | Directly generated answer's own grade |
| `H`, `learned` | Highest historical system or frozen cheap learned fallback |
| `match_e`, `match_eq` | Release the earliest candidate matching E. The second policy tries Q on failure. Both use the learned choice if still unmatched |
| `nonmatch_q`, `nonmatch_e` | Highest verdict among unmarked slots, common zero grade if none remain |
| `nonmatch` | E minus Q under this exclusion, **unconditional** |
| `eligible`, `eligible_slots` | At least one remaining slot and their count |
| `union`, `union_slots` | At least one marked slot and their count |
| `matched_q`, `matched_e`, `matched_both` | The specified direct answers occur in the menu, possibly in different slots |
| `q_slots`, `e_slots`, `overlap_slots` | Number matching each proposal or both at once |
| `q_marked`, `e_marked`, `e_matches_own`, `q_matches_own` | Raw winner matches either proposal, or specifically its own |
| `nonmatch_changed`, `nonmatch_class_changed` | Restricted winner changes slot, or normalized answer |
| `e_reachable` | Actual E winner is attainable by repositioning marked slots |
| `lower`, `upper`, `augmented_upper` | Hindsight level bounds and the upper bound also admitting both direct answers as virtual slots |

`e-` followed by any of `q`, `solve_q`, `solve_e`, `H`, `learned`, `match_e`, `match_eq`, `upper` or `augmented_upper` gives the paired difference. Let $V_b$ be ordinary selected grade and $V_b^-$ the grade after removing marks for $b\in\{Q,E\}$. For each item and judge,
\[
 V_E-V_Q =
 \underbrace{V_E^--V_Q^-}_{\text{nonmatch}}+
 \underbrace{(V_E-V_E^-)-(V_Q-V_Q^-)}_{\text{restoration}} .
\]
The two terms in the second bracket are `restore_e` and `restore_q`. A positive first term measures a decision on a restricted menu. It need not imply a higher ordinary score or superiority to a direct solver. `conditional` divides the weighted unconditional means by the eligible mass, yielding `None` for an empty denominator.

For EM with one normalized reference, a successful direct proposal forces all remaining grades to zero if every success belongs to that reference class. Thus `nonmatch` equals `nonmatch_both_wrong` on every judge–question pair. The latter is the unconditional contribution multiplied by the indicator `both_wrong` *before* averaging. Multiple valid aliases break the implication. HELM NQ additionally forces a raw whitespace-only answer to grade zero, even when a nonblank answer such as “the” normalizes to the same empty string and receives credit. Include normalized empty matches, record `marked_empty` and `blank_collision` (any matching pair differing in raw blank status), and grade the **released candidate**. Recompute all marks with `str.strip` and use strict EM for the NQ sensitivity.

## What can moving only marked slots explain?

Fix the strict Q order of the **unmarked** slots. Let the marked slots move anywhere, independently, in a single strict ranking applied at every width. Even identical strings can move separately. This gives the explanation the benefit of hindsight grades and permissive treatment of ties. It is a test of observed choices and says nothing about a model's latent proposals.

On a menu $S$, the reachable set $R(S)$ consists of its marked slots and the best unmarked slot, when present. Only those can win, and each can win by putting the chosen mark first or hiding all marks. Minimum and maximum grade on that set give exact level bounds. For EM, putting marked successes above the fixed order and marked failures below attains every upper level simultaneously. Reversing the two blocks attains every lower level. Let $U$ denote the level maximum. Then `e-upper` splits into
\[
   V_E-U = (V_E-U)_+ - (U-V_E)_+ .
\]
`unreachable_gain` is the first term, `avoidable_loss` the second. For EM these count inaccessible successes and avoidable failures. `augmented_upper` additionally takes the maximum with the two direct grades, even when absent.

**Expansion and the entire ranking path.** For nested $S\subset T$, the possible pairs of winners are exactly
\[
 \{(u,u):u\in R(T)\cap S\} \ \cup\
 R(S)\times(R(T)\setminus S).
\]
More generally a feasible trajectory must visit $R$ at each width and either keep its winner or choose a fresh entrant. These conditions suffice. List the distinct winners in order of first selection. Every later selected fixed winner outranks every previously available fixed slot. Insert each consecutive run of selected marked winners just below the next selected fixed winner, in reverse chronological order. Put a terminal run above all fixed slots. Put unused marks last. Each inserted run beats all fixed rivals available during that run, and its next selected fixed winner arrives only when the run ends. The resulting one order realizes the whole path.

`delta/e` and `delta/q` measure full minus four, and `delta/e-q` measures their difference. `delta/lower` and `delta/upper` optimize expansion over the **pair set**, allowing either no change or a fresh winner against any feasible short winner. Subtract `delta/q` for `delta/interaction_lower` and `delta/interaction_upper`. Subtracting upper levels would miss cases where deliberately losing on the shortlist permits a larger expansion. `joint_slot` and `joint_grade` test exact E slot and grade compatibility at the two endpoints. `path_slot` and `path_grade` require every prefix from four through full width. The raw E prefix winners already obey the fresh-entrant rule, so slot compatibility reduces to checking membership at each width.

For one question and judge, `chain_bounds(scores_q, marked, y, coefficients, widths=None)` returns sharp extrema for any prespecified linear contrast on increasing widths, by default all prefixes from one. Track the minimum and maximum cumulative objective ending at the fixed leader and at a marked winner of each distinct grade. A fresh winner can follow any predecessor. Otherwise keep the same winner. Marked winners of the same grade share identical future options. Add the current weighted grade to each eligible transition and retain the extrema. This proves the recurrence by induction. With EM there are at most three states, giving linear time. No inference is supplied for searching contrasts after seeing assessment grades.

**Aggregate compatibility.** For binary EM, `compatibility` checks the two levels and expansion against their three intervals, using $10^{-12}$ numerical slack. Together they are necessary and sufficient when arbitrary mixtures of rankings per judge–question are permitted. A row's set of binary grade pairs containing both $(1,0)$ and $(0,1)$ must contain the entire square, since both unequal pairs come from the product above. Thus all boundary directions of its hull are horizontal, vertical or along $(1,1)$. An exposed face of the weighted sum is the sum of exposed faces, so no other directions appear. The six inequalities characterize it, including degenerate cases. For equally weighted observations and integer target totals one can realize the pair deterministically. Intersect the first row polygon with target minus the sum of remaining polygons. Its bounding lines have integer offsets and every nonparallel pair of normals has determinant $\pm1$. A vertex is integral and hence an attainable binary pair. Recurse. Unequal weights can require mixing. Feasibility of an aggregate allows errors that cancel across rows.

Set `binary=False` for F1. Level bounds separately, trajectory membership by exact grade equality and linear contrast extrema remain valid. The simultaneous binary level construction, direct-miss identity and six-inequality aggregate test do not transfer in general. The shared-order argument requires frozen pointwise rankings. A selector recomputing menu-dependent features at each width needs separate analysis.

## Costs and checks

`costs(a, weights=..., tag=...)` returns per-question means by string width and policy. Optional `refs_q`, `refs_e` and `lengths_q`, `lengths_e` have score shape and hold actual token-sequence IDs and raw verdict input lengths. Count distinct eligible IDs within each item, judge and arm. Clip verdict inputs to 8192 tokens. Direct `input_q`, `input_e`, `output_q` and `output_e` have direct answer shape. Cap direct inputs at 8160 and supply measured generated lengths. Optional `bank_input`, `bank_output` have candidate shape and use measured generator tokens. Missing fields are omitted. `match_eq` pays for Q generation only if no E answer matches. Restricted actions pay both solves and only verdicts on remaining slots. The learned fallback assumes zero neural verdicts. Costs describe a standalone policy per judge, with no cross-question caching, training, retrieval, feature CPU cost or token-price equivalence.

Run `OPENBLAS_NUM_THREADS=1 python3 -B -m unittest rank2.test_recognition`. The suite enumerates all 414 configurations of marked positions and fixed relative orders up to five slots and compares entire path sets to legal permutations. Further checks cover tied priorities, continuous grades, signed contrasts, the failure of proper subcurves to certify the whole path, the integer aggregate criterion, empty menus after exclusion, NQ blanks and token costs.
