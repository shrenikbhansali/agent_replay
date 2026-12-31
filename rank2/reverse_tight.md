# Minimum replacements for the reversed GPQA order

The exact minimum is **43 replacements** of the 512 released rows. A replacement deletes one original row and adds one extra copy of a different original row. Every final multiplicity lies in $\{0,1,2\}$, and the total stays 512. Thus the minimum changes 86 multiplicities. Display sides, opponents, answers and grades *inside* each row stay fixed. A row is a question–generator combination. This calculation imposes no constraint on total multiplicities by question or generator.

The target is the reverse of the published 13-model order with the original right-side tie rule. Resolve equal released totals by stable file order before reversing, as in [the initial search](reverse_cost.py). In zero-based model indices the required order is $(8,5,9,3,11,4,2,6,12,7,0,10,1)$. In particular, the released equality of 7 and 0 must become a strict preference for 7.

[Exact search](reverse_tight.py) · [Synthetic tests](test_reverse_tight.py) · [Initial bound and witness summary](evidence/reverse_cost.json)

## From a linear bound to seven finite targets

Write $d_i\in\mathbb Z^{12}$ for row $i$'s differences in correct counts between adjacent models in the required order. For a histogram $h$ the target is $\sum_i h_i d_i=\mathbf1+e$ with all entries of $e$ nonnegative integers. Use the twelve positive integer weights $w$ in the initial replacement report and assign price $p_i=w^\top d_i$ to each row. Every feasible histogram has total price at least $\sum_j w_j$.

At exactly $k$ replacements, deleting the $k$ lowest prices and duplicating the $k$ highest maximizes total price. Call this histogram $h^0$. At $k=41$ it falls short by 7,447,332,657 integer price units. All smaller budgets also fall short. At $k=42$ its surplus is $R=2,552,667,344$. Thus the only possible extra gaps satisfy $w^\top e\le R$. There are exactly seven choices. Using **one-based gap numbers**, they are zero, a single extra unit at gap 1, 2, 3, 11 or 12, or two extra units at gap 1. No floating point LP assumptions enter the bound.

Fix a choice $e$. The remaining problem is to change the extremal histogram by gap vector
\[
 t=\mathbf1+e-\sum_i h_i^0 d_i
\]
at total price loss exactly $B=R-w^\top e$.

## Four nonnegative costs

Let $D$ be the initially deleted set, $C$ the initially duplicated set, $\ell=\max_{i\in D}p_i$ and $u=\min_{i\in C}p_i$. Each change from the extremal histogram lies in one of four parts.

| Part | Change | Row domain | Vector | Cost |
|---|---|---|---:|---:|
| 0 | Undo deletion | $D$ | $+d_i$ | $\ell-p_i$ |
| 1 | Delete instead | Outside $D$ | $-d_i$ | $p_i-\ell$ |
| 2 | Undo duplication | $C$ | $-d_i$ | $p_i-u$ |
| 3 | Duplicate instead | Outside $C$ | $+d_i$ | $u-p_i$ |

The numbers of rows in 0 and 1 must agree, as must those in 2 and 3. Therefore the shifts by $\ell$ and $u$ cancel, leaving the exact total price loss. Each term is nonnegative. A final overlap between deletion and duplication would cancel a replacement and violate the 41 bound. More directly, since $u-\ell=10^{10}+1>R$, changing both deletion and duplication membership of one row would alone exceed the budget.

The program constructs all four subset lists with the size of each subset. Prune if a subset plus the cheapest opposite subset of the same size costs more than $R$. As size grows this lower bound never decreases. Rows with identical change and cost inside a part are interchangeable, so one representative per multiplicity suffices. The numbers of retained subsets in the four parts were 53,229, 216,235, 9,747 and 29,130.

## Complete search by two small joins

For a fixed target, four costs must sum to $B$.

* If the largest cost is at most $B/2$, order the costs as $a\ge b\ge c\ge d$. Pair $a$ with $d$ and $b$ with $c$. Then $a+d\le a+(B-a)/3\le 2B/3$ and $b+c\le 2B/3$ since $a\ge(b+c)/2$. Both pair sums are consequently at least $B/3$. Try all three ways to partition the four parts into two pairs, restricting each sum to this interval. For $(0,1)$ against $(2,3)$ enforce equal sizes inside each pair. For the two crossed partitions fix both sizes first and enforce them on both sides.
* Otherwise a single part costs more than $B/2$. Try every part in that role and match its possibilities against the other three together costing strictly less than $B/2$. Two of the three must have the same size. The last must match the expensive part in size.

In both searches store one side by its summed gap vector, looking up the difference from $t$ on the other side. Equality of vectors and equal sizes already imply the stipulated total loss. Keeping one representative for an equal key is safe under the row disjointness argument above. The program encodes vectors linearly in a single Python integer in radix 850, derived by adding one to an upper bound on the absolute error of any single coordinate. The four parts contribute at most $4k\max_{ij}|d_{ij}|$ in absolute value. Add the largest absolute component of $\mathbf1-\sum_i h_i^0 d_i$ and $\lfloor R/\min_j w_j\rfloor$ to bound the error. If the encoded difference is zero, reduction modulo the radix forces the last component to vanish. Dividing by the radix and repeating proves exact equality in every component.

No match existed for any of the seven profiles in run 8149111. The program authenticated the 43-replacement histogram from run 8148965, rechecked the multiplicity restrictions and recomputed the strict order, giving the matching upper bound. The JSON join counts are implementation diagnostics. The lower-bound proof depends on the complete finite search and can be regenerated without a private histogram.

## Replay

In the project CPU environment use `rank2/cpu.sh python3 -B -m rank2.reverse_tight`. The script expects the pinned local PPE inputs, the preceding aggregate report and its private upper witness. The search itself uses Python integer arithmetic. For a separate lower-bound replay with the pinned public release staged as in [the GPQA verifier](verify_gpqa.md), call `solve(rc.gains(y), weights, 42)` with `y, order = rc.release()`, `rc` the `rank2.reverse_cost` module, and the reported positive integer weights. Verify the reported target order first. The exhaustive outcome is `proof["exhausted"] == True` with no witness. The private row choices are excluded from the aggregate file.

For a synthetic check use `python3 -B -m unittest rank2.test_reverse_tight`. It compares to direct enumeration of small row histograms and verifies coverage of all 4,096 cost quadruples with entries from 0 to 7.
