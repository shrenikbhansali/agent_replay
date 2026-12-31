# Monotone envelopes given the actual pass counts

Fix a prompt distribution over labeled pools with $T$ slots. Let $c_i$ be the mass of prompts with at least $i$ passing slots. Let $x_i$ be the average grade at rank $i$, and assume $x$ is nonincreasing. This assumption can fail even if the deployment curve rises. We give a sensitivity analysis conditional on the counts and exact $F_2$. We do not condition on indexed assignment files.

## Sharp solution

Write $Z_i=\sum_{j\le i}x_j$ and $C_i=\sum_{j\le i}c_j$, with zeros at the origin. Feasibility in the convex hull is equivalent to concavity of $Z$, $Z_i\le C_i$, and equality at $T$. Indeed the support of the feasible profile set in direction $v$ is $v^\downarrow\cdot c$ by placing the passing slots at the largest entries on each prompt. Majorization gives the stated constraints. Equivalently the set is the convex hull of permutations of $c$. See [the general calculation](majorization.md) for finite prompt counts.

The exact $F_2$ fixes $\sum_{i<T}Z_i=\binom T2 F_2$. Its smallest feasible value is given by the constant profile $\bar c$, and its largest by $c$. If it lies between them, there is **one pair of profiles giving the sharp upper and lower accuracies simultaneously for every budget**.

For the upper solution let $b_h$ keep $c_1,\ldots,c_h$ and flatten the remaining coordinates to their average, $0\le h\le T-1$. Each is feasible before imposing the area. Its cumulative polygon follows $C$ to $h$ and joins $C_T$ by a line. The areas are nondecreasing from the minimum to the maximum. Interpolate between two consecutive profiles $b_{h-1}$ and $b_h$ to meet the desired area. Use either endpoint on a plateau. For the lower solution keep the final $h$ entries instead and flatten the initial block. Interpolate the same way.

For the upper choice, $D_i=Z^+_i-Z_i$ is nonnegative through $h-1$ for any competing profile. From $h$ to $T$ it is convex, with $D_T=0$. After the first negative entry all remaining entries are nonpositive by the chord inequality. Since its sum vanishes, all prefix sums of $D$ are nonnegative. For the lower choice $Z-Z^-$ is concave on $[0,T-h]$, starts at zero and is nonpositive after $T-h$. Again its prefix sums are nonnegative. Two summations by parts pair these prefix sums with the nonnegative second differences of the weights $w_{ki}=\binom{T-i}{k-1}/\binom Tk$. Both boundary terms vanish by equal mass and area. This proves the simultaneous claim.

All constructions use finite mixtures. With rational data, each flat block is obtained by permuting only its own ranks uniformly and the interpolation weight is rational. Replication gives attainable endpoints with strict scores and fixed grades. Integrality can shrink the range if the exact number of prompts is also fixed. The analysis uses no information from the actual score order beyond the supplied moments. It does not give a shape guarantee under resampling.

## Checks

The [small exhaustive test](test_histogram.py) also compares against [the unconstrained-count formula](shape.md) for a common integral pass count. The [panel study](histogram.py) checks every feasibility condition and extremal curve with rational arithmetic. A separate [linear program](histogram_check.py) solves both ends at each budget, using floating-point primal and dual tolerances. See [endpoints](evidence/shape/histogram.json).
