# Two independent rankings on one GPQA panel

**For any two permutations of 13 reward models, there is a common legal pairing and a compatible scalar table on the same answers giving the first permutation by pair accuracy and the second by best-of-32. Both first-place leads can be at least five percentage points.** The scalar table need only exchange at most 43 pairs of numbers per model. These score swaps are between answers of equal grade. Every rematching of PPE's original occurrences gives **the same individual pair outcomes as it would on the publicly archived scores**. In addition, every full-pool test with equal exposures within grade gives the same pooled total per pass count, including tests never run.

This is a statement about information in specified summaries. The [PPE](https://proceedings.iclr.cc/paper_files/paper/2025/file/2e01083b381b4865919b4915ef32e3d2-Paper-Conference.pdf) release actually includes the scores. A user with those files can compute the answer. Compatible scalar tables are hypothetical. Trainability under a given parameterization and probability of such changes during training are separate questions. The score changes are sparse but extreme, crossing all 31 competing answers in their respective rows.

## Replay from the public sources

Use the Python standard library with Python 3.10 or later. No search file, optimizer or response identifiers are needed for the second check. The first check uses the 32,862-byte [ordinal certificate](evidence/gpqa_certificate.json).

~~~bash
cd rank2
store=$(mktemp -d)
python3 verify_gpqa.py "$store" --download
python3 verify_joint.py "$store" --within-generator
~~~

Offline, put the two [pinned files](verify_gpqa.md) into the same folder and omit the download flag. The [pair check](evidence/gpqa_replay.json), [scalar swap check](evidence/verify_joint.json), and [second implementation](evidence/joint_result.json) use the same data and ordering convention. The second implementation requires NumPy, the private PPE cache prepared as in [the original reproduction guide](../demo/matching/GPQA.md), and the environment in rank2/cpu.sh. Run python3 -B -m rank2.joint_result with fresh RANK_PRIVATE and SLURM_JOB_ID values. The [synthetic tests](test_verify_joint.py) and [analytic examples](test_joint_general.py) include small exhaustive checks.

## What is fixed?

There are 512 question–generator rows, 32 answer slots apiece, and five reported comparisons per row. Each of the 13 pointwise reward models has a scalar for every slot after filling errors as in the original scorer. Freeze every slot in those comparisons, every occurrence of a whitespace-normalized prompt and answer that repeats, and every row containing a score error. The verifier freezes 4,445 slots including 4,330 that occur in comparisons. All within-row score ties are preserved, including ties between grades.

An additional full-pool report fixes $p$, the number of passes. In every row with this $p$ it uses the same positive number $L_p$ of comparisons, exposing each pass $L_p/p$ times and each failure $L_p/(32-p)$ times. Assignments may vary independently by row. Disclose one sum for each $p$ for every such file. Any fixed orientations and tie credit are allowed. Individual outcomes on these **additional** files and row-specific sums are outside this disclosure. The original PPE comparisons need not have equal exposure.

## Why the two choices are independent

1. Keep the archived scores. For any requested pair order, the [original construction](verify_gpqa.md) realizes it with a lead of 128 in 2,560 and one-decision gaps in the tail. All models see the same pairing. Only the original occurrences appear.
2. Separately for each model, find two rows of equal pass count. Exchange an eligible uniquely highest score on one row with an eligible uniquely lowest on the other. They must belong to the same grade, and each must now be strictly beyond the other row's opposite endpoint. Both score values remain in their original grade and pass-count group. Thus their multiset and the entire empirical score distribution conditional on these two labels remain identical. Any calibration summary computed from a model's score and that binary grade alone is fixed.
3. On the full-pool tests, a moved pass loses every comparison after falling from first to last. The other pass gains exactly the same number, $L_p/p$. For a moved failure the signs reverse and the denominator becomes $32-p$. Every indexed total is unchanged within $p$. Neither change touches a PPE endpoint, so every original legal pairing has the very same scores on all of its comparisons.
4. Best-of-32 averages the grade of the highest-scoring slot, uniformly over tied maxima. Retain switches where precisely one row changes the winning grade by a full unit and the other leaves it unchanged. Use disjoint rows within each scoring variant. With increasing absolute score difference, then increasing row and slot indices, greedy packing yields at least 48 available gains and 50 losses per model in separate packs. A user can apply any prefix of either pack.
5. Let $c_j$ be the sum of expected correct selections over 512 rows. Assign the bottom through runner-up the distinct target integer parts $203,204,\ldots,214$, and the leader 241. For each model apply the needed integer difference to $\lfloor c_j\rfloor$. Checking 13 models at all 13 ranks suffices for all permutations because their columns are independently variable. The least first-place gap is $157/6$ in the totals, **5.111 points**. The smallest tail gap is $1/6$, about 0.033 points. The maximum number of exchanges needed is 43, affecting 86 of 16,384 entries per model (0.525%). The guarantee concerns first place. No claim is made that every adjacent difference is practically important.

With an additional same-generator restriction the verifier obtains integer parts 210–221 and 231 with at most 36 swaps, guaranteeing a 1.790-point lead. The general all-file statement uses the same number of comparisons in each row of a pass-count group. In the same-generator variant, the number may vary by generator too.

## What is sharp?

**43 swaps suffice and are necessary to guarantee a five-point lead for every order under the integer-change constraint.** Allow any same-grade transposition, but require each model's final total to differ from the original by an integer. A transposition moves one score up and the other down, so for the same grade it can change the total by at most one in either direction, even with tied maxima. Consider the order from last to first with zero-based indices
$1,9,3,2,12,11,10,6,5,4,7,0,8$.
Fix bottom at its original value. Going up the order, take each next total as small as possible in its original fractional class while strictly increasing, with at least $25.6$ between the top two. The top now needs 85 more than its original value. With at most $q$ exchanges, the bottom may fall by at most $q$, reducing the required top by at most $q$. Hence $2q\ge85$. This [independent arithmetic](joint_result.py) uses the same public totals. Fractional changes are outside this sharpness result. The separate 43-row replacement result concerns changing row weights with the scores fixed. The equality of the two numbers is coincidental.

## How far does this travel?

Using the same deterministic search and the whole roster of 13 judges, the deployment ladder also works on IFEval. The common integer parts found there range from 286 through 308. The same sufficient check falls short on MATH, MBPP+ and MMLU-Pro. These failures do not exclude other swaps. The statement about all pair rankings uses GPQA only. A [general construction](joint_general.md) makes the mechanism explicit even under **row-by-row** disclosure in strict, balanced synthetic panels. A [related literature review](joint_prior.md) separates this problem from rank reversal, regret at fixed agreement, and finite-sample AUC identities.
