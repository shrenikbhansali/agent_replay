# Sharp first-place lead for GPQA with half credit on ties

[Solver and verifier](half_lead.py) · [Synthetic tests](test_half_lead.py) · [Original right-side rule](verify_gpqa.md)

For every strict order of the 13 scalar models, there is a common legal assignment with a first-place lead of at least **267 half-decisions out of 5,120**, or **5.21484375 percentage points**. No larger guarantee holds for all orders. The original right-side rule gave 5 points. This calculation allows strict gaps of one half-decision among the trailing models. Requiring a full decision between every two ranks changes the optimization problem.

## Units and inputs

For a correct answer with scalar score $x$ and an incorrect opponent scored $y$, award $2{\bf1}\{x>y\}+{\bf1}\{x=y\}$. Each row has five pairs. Preserve every correct occurrence, both display sides and the multiplicity profile of repeated slot pairs. Use the pinned [GPQA reader](verify_gpqa.py) to validate model alignment, fill four error entries by the respective model's minimum valid scalar and reproduce the official right-side board before changing the tie rule. Model IDs start at zero in sorted file order excluding the verbosity baseline.

There are 9,550 legal assignments summed over 512 rows. They give 5,837 distinct joint credit vectors after deduplicating within each row. Every vector contains the scores for all 13 models on a single assignment. Selection of one vector per row is therefore sufficient for existence. No sampling probability is estimated.

## Why 268 is impossible

Require model 3 first, model 12 penultimate and model 1 last. Maximizing the difference of 3 and 1 separately in each row and summing gives 279. On the maximizing alternatives of any single row, the difference of 12 and 1 has fixed parity. Summed over the rows this parity is even. Both assertions are direct integer checks over the legal support.

If the endpoint 279 is attained, every row maximizes that pair difference. The penultimate gap must then be at least two. The runner-up leads last place by at least $10+2=12$, leaving at most $279-12=267$ for first place. If the endpoint is missed, the lead is at most $278-11=267$ by integrality.

## How to certify every order

For a proposed winner $\ell$ write $d_j$ for its total score minus model $j$'s total. A double switch on a row changes one rival's $d_j$ by $-2$ while preserving all other gaps to the winner. The actual row scores may have an additional common shift. Each switch uses its own row. Write $c_j$ for the supply belonging to $j$. With a fixed starting assignment the attainable gaps thus contain the entire product of lists
\[
 \{ d_j,d_j-2,\ldots,d_j-2c_j\},\qquad j\ne\ell .
\]

**All winners except 3.** The verifier checks $d_j\ge289$ and $d_j-2c_j\le268$ for every rival. For the runner-up use whichever of 267 and 268 has the starting parity. For subsequent rivals use the analogous choices from $(269,270),\ldots,(289,290)$. Every pair of consecutive integers contains a reachable gap, and the pairs are strictly separated.

**Winner 3.** The certificate reserves ten additional rows for changing parities. These rows are disjoint from every double switch. Their alternatives may change *several* models' gaps simultaneously. Compute the parity changes of the ten gaps outside indices 1, 3 and 12. Enumerate all XOR combinations, choosing one alternative per row. All $2^{10}=1,024$ patterns occur. The gaps to 1 and 12 remain odd. For every rival, the sum of the rowwise minimum starting gaps is at least 279. The sum of the rowwise maximum starting gaps minus $2c_j$ is at most 268. These checks cover every combination of collateral changes.

Use the offset $t_j=279-d_j$. A model with even offset can reach $0,2,\ldots,12$ by double switches. One with odd offset can reach $-1,1,\ldots,11$. The endpoints follow from the two inequalities and parity. Assign offsets from last place upward, starting at $-1$, using the next available integer and skipping one if necessary to give models 1 and 12 even offsets. Twelve places require eleven increments and at most two skips. The runner-up offset is at most $-1+11+2=12$. Choose the parity rows to match the ten flexible offsets, then use each model's own double switches to reach the prescribed offset. The top gap is at least $279-12=267$.

Together the records cover $13\cdot12!=6,227,020,800$ orders. The upper argument uses one required tail pattern, so the guaranteed margin is sharp without solving a separate optimization for each order.

## Reproduction and disclosure

From the repository root, the search command for a CPU allocation is

~~~sh
rank2/cpu.sh python3 -B -m rank2.half_lead
~~~

The default local source directory is `.bench/oral/ppe`. Override it with `--store`. There is no download mode. SciPy's integer solver proposes a finite witness per leader. A positive claim requires every exact check. An unsuccessful search alone gives no negative claim. The search run 8148999 reported all 13 verified records. The limiting record used 132 double switches and ten parity rows.

Only `half_lead.json` contains the aggregate summary. Keep `half_lead.private*.json` and individual row choices private. A separate CPU invocation with `--check PATH_TO_PRIVATE_WITNESS` rechecks all records without the optimizer. Each record gives `palette`, one list of allowed starting ordinals per row, and `double`, one alternative ordinal or −1. Index the distinct joint vectors in lexicographic order, then sort the rows lexicographically by their lists of vectors. All ordinals start at zero. The exact proof uses this reconstruction and the integer checks above. The replayed permutations are additional implementation checks.

Run `OPENBLAS_NUM_THREADS=1 python3 -B -m unittest rank2.test_half_lead` on synthetic inputs. The tests cover ties on both display sides, the endpoint parity restriction, all 132 placements of the two exceptional ranks, multi-coordinate parity effects, missing switches, invalid ordinals and tiny optimization examples.

## Independent verification from the public files

The [compact certificate](evidence/half_certificate.json) has only a support digest and pairs of anonymous vector ordinals on the sorted joint supports. Each pair encodes two possible starting values (equal for a fixed row) or, when the second is negative, a starting value and the negative of one plus a switch ordinal. As in the [original certificate](verify_gpqa.md), it carries no identifiers, raw labels, scores, texts or opponent permutations. A holder of the public inputs can recompute a representative of each vector.

The [second checker](check_half.py) uses a different proof. For the upper bound, dynamic programming tracks the largest possible first-to-last gap at each parity of the last gap. For the lower bound, enumerate the ten binary choices where needed. Verify their parity vectors fill a Cartesian product. Intersect each rival's attainable gap lists within each parity, then take the union over parities for that rival. Every combination from the resulting lists is simultaneously attainable. Choose matching parities, then use disjoint two-unit changes.

For a fixed order of rivals, the least possible gap for the next rival is its smallest available number strictly greater than the previous gap. Start at 266. This monotone rule can only help later choices. For each subset of rivals store the **largest** such final gap over all orders of that subset. Try every possible last rival against the value for the smaller subset. Monotonicity makes that test necessary and sufficient. If every extension exists, every order is possible. This certifies all $12!$ tails for each leader using 4,096 subset states. Slurm 8149039 independently reconstructed every row support using the original array implementation and checked corruption rejection for each leader. [Aggregate record](evidence/check_half.json)

With the two pinned [public files](verify_gpqa.md) in STORE, verification needs only the Python standard library.

~~~sh
python3 -B rank2/check_half.py verify STORE
~~~
