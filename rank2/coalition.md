# What does testing challengers one by one establish?

Fix a base set of answers on each prompt. The judge has frozen strict priorities, including tie priority, and there is one labeled answer from each of $m$ additional systems. In the top-four experiment, challenger identities are fixed across prompts and tied entrants always lose to the base. For a random prompt let $Y_0$ be the grade of the base winner, $Y_j$ the grade of challenger $j$, and $a$ the highest-priority challenger if it beats the base, or $0$ otherwise. Grades lie in $[0,1]$. For any subset $D$ of challengers define $g(D)$ to be the expected grade change when only $D$ is added. Let $B=\mathbb E Y_0$, $g_j=g(\{j\})$, $G=g([m])$.

## Individual tests can miss a large collective loss

Suppose every subset of up to $k$ entrants gives at least $\delta$ gain, where $1\le k\le m$ and $0\le\delta\le1$. With $\delta=0$ the largest hidden deterioration is **exactly $1-k/m$**. In general the smallest possible signed change $G$ is at least $\delta-(1-k/m)$. These statements also hold for randomized priorities drawn once before choosing a subset.

To prove the bound, sample a uniform $k$-subset. On each prompt where an entrant wins jointly, the subset winner agrees if the best entrant is retained, which has probability $k/m$. If the base wins jointly it wins under every restriction. The decrease from restricting a menu can have either sign, but the increase is at most one when the action differs. In particular, writing $p=\Pr(a\ne0)$,
$$
G\ge\mathbb E_{|D|=k}g(D)-(1-k/m)p .
$$
A sharper inequality using the **actual full grade** is $B+\mathbb E g(D)\le (k/m)(B+G)+1-k/m$. When $B$ is known, also require $G\ge-B$. When it is unknown, combining gives $G\ge-(1-k/m)+\delta$.

For sharpness at zero use two kinds of prompts. On mass $1-k/m$ the base is correct. Exactly one uniformly chosen entrant beats it, incorrectly. On the remaining mass $k/m$ the base is wrong, all entrants beat it, and all are correct except the top entrant whose identity is uniform. At each nonempty size $d$, every named committee gains $(k-d)/m$. All committees of sizes $1,\ldots,k$ pass their standalone test. Admitting everyone loses $1-k/m$. The committee can harm quality even though an all-good alternative nearly always exists among the added answers when $m>1$. The [synthetic replay](coalition.py) enumerates the named committees in 13 finite examples. This construction does not impose a historical quality ordering or a distributional relation between past and future.

The exact bound at positive slack follows too. Write $c=k/m$. For $0\le\delta\le1-c$ replace the two masses above by $1-c-\delta$ and $c+\delta$. Every nonempty size $d$ has gain $c+\delta-d/m$, attaining $G=\delta-(1-c)$. For $1-c<\delta\le1$, the sharper inequality and $B\ge0$ force $G\ge(\delta-1+c)/c$. Give that much mass to prompts where all entrants are correct and the base is wrong. Give the rest to the second kind of prompt. Each $d$ gives gain $1-(d/m)(1-G)$, which is at least $\delta$ through $k$. The lowest joint gain is therefore continuous and piecewise linear as a function of the required audit margin.

## The exact interaction

Let $h_j$ indicate that $j$ beats the base. Let $r_j={\bf1}\{a=j\}$. The masked event $e_j=h_j-r_j$ occurs when a different challenger beats $j$ under the joint menu. Then
$$
\sum_j g_j - G
 =\sum_j \mathbb E[e_j(Y_j-Y_0)_+]
 -\sum_j \mathbb E[e_j(Y_0-Y_j)_+] .
$$
In particular a negative joint result despite every positive singleton requires overlap of the singleton wins. If at most one outsider beats the base on every row then $G=\sum g_j$ exactly. For binary grades the first sum partitions into rescues made redundant by another rescue and rescues lost to a bad final winner. Redundant improvements reduce the sum even when competition never undoes the original rescue. These totals count candidate–prompt occurrences and can exceed the number of prompts. Uniform random challenger value is $\sum_j g_j/m$, with an empty admission set defined to have change zero.

## Sharp identification with frozen scores

Record weights $w_i>0$ summing to one and all $h_{ij},r_{ij}$ but retain just the signed individual mean gains $g_j$ from the human judgments. Write $a_j=\sum_iw_i e_{ij}$ and $q_j=\sum_iw_i r_{ij}$. Direct support bounds are
$$
\sum_j\max(-q_j,g_j-a_j)\le G\le\sum_j\min(q_j,g_j+a_j).
$$
If the measured gains and harms $P_j=\mathbb E[h_j(Y_j-Y_0)_+]$ and $N_j=\mathbb E[h_j(Y_0-Y_j)_+]$ are separate, replace $a_j$ in the lower expression by $\min(a_j,P_j)$ and in the upper by $\min(a_j,N_j)$.

Those bounds allow incompatible grades for the same base winner. With $b_i$ its unknown grade and $v_j$ the unknown mass of challenger grade on its joint wins, the **sharp interval given signed means and all masks** follows by minimizing and maximizing
$$
\sum_j v_j-\sum_{ij}w_i r_{ij} b_i
$$
subject to
$$
0\le b_i\le1,\quad 0\le v_j\le q_j,\quad
0\le g_j+\sum_i w_i h_{ij} b_i-v_j\le a_j.
$$
Indeed the middle expression in the last constraint is precisely the grade mass on masked wins. Each feasible pair of masses can be distributed separately on the two supports, using constant grades where necessary. No other restrictions couple rows. This is exact for bounded continuous grades, or for conditional mean grades. For deterministic binary grades on a finite support it is a valid relaxation. It is **not** an ordinary confidence interval.

If the $b_i$ are known, $v_j$ lies independently in
$[\max(0,z_j-a_j),\min(q_j,z_j)]$, where $z_j=g_j+\sum_iw_i h_{ij} b_i$. Subtract the fixed baseline mass on all jointly switched items from the sum. These endpoints are sharp even for binary data when all item weights are equal and input grades are compatible. The required number of one grades in each cell is then integral. Retaining separate signed totals and the base grades gives a still narrower bound. In each winning or masked stratum the capacity for improvement is the mass of $1-b_i$ and the capacity for harm is the mass of $b_i$. Maximize harm and minimize improvement on the actual joint wins for the lower endpoint, and reverse for the upper. For deterministic binary baseline grades the two capacities are on disjoint sets. In other cases the check is only an outer bound.

The [implementation](coalition.py) verifies both LP endpoints against the dual, compares nested intervals and checks coverage using the actual combined decision on each fixed table. A common-base interval narrow enough to fix the sign would make summaries useful. A wide interval does not imply the audit itself is expensive. If item-level labeled logs were kept, a direct replay would need at most the base winner and the one highest-scoring entrant where it strictly wins. All those labels are already in complete singleton logs.
