# Exact sensitivity to the requested shares for arbitrary availability

Let a state $r$ (prompt and realized menu) have mass $m_r>0$, with $\sum_r m_r=1$. Its nonempty menu $M_r$ is a subset of $T$ systems. A coupling $x$ is a nonnegative array supported on the allowed cells with row sums $m$ and column sums $q$. Write $F(q)$ for this fiber. Let $\mathrm{TV}$ denote half the entrywise $\ell_1$ distance on equal-mass arrays. All sets are finite.

Define $h$ as the largest number of edges in a sequence of **distinct** systems $s_0,\ldots,s_h$ for which there are states $r_i$, $0\le i<h$, satisfying
$$
\{s_i,s_{i+1}\}\subseteq M_{r_i},\qquad
M_{r_i}\cap\{s_0,\ldots,s_{i-1}\}=\varnothing .
$$
Equivalently, maximize the longest directed path over strict priority orders, drawing arcs from the first alternative in each menu to its other members. Put the displayed sequence first to see the reverse implication. These are the usual acyclic single-winner hypergraph orientations. For nonnegative weights $c_r$, let $h_c$ maximize $\sum_i c_{r_i}$ over such sequences of any length.

* Every menu of size at least $k$ gives $h\le T-k+1$ by the last edge. For complete $k$-uniform support, $2\le k\le T$, equality follows by appending $k-2$ fixed fillers to each consecutive pair on $T-k+2$ other systems. Singleton-only support gives $h=0$.
* With only pair menus, $h$ is exactly the ordinary longest simple path length in the availability graph. Computing it for arbitrary support contains Hamiltonian path. The cardinality bound is always available.

## Feasible repair

For every $x\in F(q)$ and every feasible $q'$, a **single** $x'\in F(q')$ satisfies
$$
\mathrm{TV}(x,x')\le h\,\mathrm{TV}(q,q'),\qquad
\sum_r c_r\,\mathrm{TV}(x_r,x'_r)\le h_c\,\mathrm{TV}(q,q')
$$
simultaneously for all $c\ge0$. In fact, for all $1\le p\le\infty$ and $h>0$,
$$
\|x-x'\|_p\le (2h)^{1/p}\mathrm{TV}(q,q').
$$
These norms are of joint masses, so the first bound is also a bound on the average conditional TV between policies. The $\ell_p$ bounds survive aggregation of states into prompts, retaining system columns.

**Proof.** Choose $x'$ minimizing $\mathrm{TV}(x,x')$, which exists by compactness. Within each state, pair losses in $x'-x$ with gains to obtain weighted moves $a\to b$, labeled by the state. Their total weight equals the TV, and the net outflow on systems is $q-q'$. No directed cycle occurs. Subtracting a small positive weight on a cycle would preserve all margins and decrease the TV.

Take any path $v_0\to\cdots\to v_\ell$ of positive moves, the $i$th move in state $r_i$. If $v_j\in M_{r_i}$ with $j>i+1$, subtract $\epsilon>0$ along the segment $i$ to $j$ and replace it by one move $v_i\to v_j$ of size $\epsilon$ in $r_i$. This preserves all net flows, each state sum, nonnegativity and support. The new TV is at most the total weight of the modified moves, strictly less than before. Thus every **reversed** path is a chain as defined above.

Decompose the acyclic flow into source-to-sink paths of total path weight $\mathrm{TV}(q,q')$. Each path costs at most $h$ moves or $h_c$ weighted moves. A unit path changes at most $2h$ cells by one in magnitude. Each system appears once along the path, so after aggregation the only additional possibility is cancellation at internal vertices. The norm inequality follows by the triangle inequality. $\square$

## Value and price span

Let $A(q)=\max_{x\in F(q)}\langle x,y\rangle$ and take $c_r=\max_{s\in M_r}y_{rs}-\min_{s\in M_r}y_{rs}\le\Delta$. Applying feasible repair in both directions gives
$$
|A(q)-A(q')|\le h_c\,\mathrm{TV}(q,q')\le h\Delta\,\mathrm{TV}(q,q').
$$
In particular a supported policy with **exact state masses** at a slightly different share vector $\tilde q$ certifies $A(q)\ge\langle \tilde x,y\rangle-h\Delta\,\mathrm{TV}(q,\tilde q)$. This inequality alone does not account for violations of support, row sums, row permutahedra or arithmetic rounding.

There exists a dual optimizer with price span at most $h_c$. Prices need not all obey the bound. To see existence directly, fix an optimal $x$ and require
$$
p_b\ge p_a+y_{rb}-y_{ra}\qquad (x_{ra}>0,\ b\in M_r).
$$
There is no positive cycle since sending a small amount around it would strictly improve $x$. Add a source with zero-weight edges to all systems and let $p$ be longest path weights. These satisfy all inequalities, have minimum zero, and are dual optimal since each supported choice maximizes $y_{ra}-p_a$. Pick a simple longest path to a maximum-price system. All its prefixes are tight. At the last step $a\to b$ in state $r$, every $u\in M_r$ satisfies $p_u\ge p_b+y_{ru}-y_{rb}\ge p_b-c_r$. Jump backward from $b$ to the earliest vertex of the preceding prefix in $M_r$. Repeat on the original path up to that vertex. The resulting subsequence in forward order is a chain because every jump excluded all earlier retained vertices. Each increment is at most the weight of its witnessing state. Summing from the zero-price start gives $\max p\le h_c$. No monotonicity of the original tight path is needed.

## Sharpness and limits

Fix any menu support and positive masses. Take a maximizing chain, order its systems first in sequence, and let $x^0$ always choose the highest priority available. Its shares $q^0$ force $F(q^0)=\{x^0\}$. Indeed a distinct strict utility vector respecting this priority has a unique statewise optimizer, and its average depends only on the shares.

For each edge $s_i\to s_{i+1}$ move $\epsilon$ in its state from $s_i$ to $s_{i+1}$, with $0<\epsilon\le\min_i m_{r_i}$. Witnessing menus are distinct because each later one excludes every earlier source. Call the new coupling $x^1$. Only the first and last shares change. Repairing **from $x^1$ back to $q^0$** requires exactly $h\epsilon$ TV, or $h_c\epsilon$ weighted TV using a chain maximizing the weighted sum. For a longest chain all $2h$ affected cells have magnitude $\epsilon$, attaining every norm bound. This gives the exact relative Hoffman constant $h$ for the stated TV repair problem at the given support and masses.

Set each witnessing state's chosen grade to zero, the indicated successor's grade to $c_r$, all remaining grades there to zero. The value gain from $x^0$ to $x^1$ meets the upper bound, and supporting $x^0$ forces $p_{s_{i+1}}-p_{s_i}\ge c_{r_i}$. For the uniform bound $h\Delta$ one can require **menu-independent grades** if each menu occurs on the same two distinct prompts. Use the first prompt to witness even-index edges with odd-index systems worth $\Delta$ and even systems worth zero. Use the opposite grades on the second prompt for odd-index edges. Internal moves then survive aggregation by prompt without cancellation. The construction allows arbitrary additional prompts. Under state-dependent availability without repeated menu support across prompts, sharpness of the value bound with menu-independent grades is not asserted.

**Optimal-plan caution.** With two equally weighted prompts, all three systems always available, let grades be $(1,1,0)$ and $(0,1,1)$. At $q=(1/2,1/2,0)$ the unique optimizer picks systems 1 then 2. Shift $\epsilon\le1/2$ of share from 1 to 3. Every optimum still achieves value one, so must move $\epsilon$ from 1 to 2 in the first prompt and from 2 to 3 in the second. The distance is $2\epsilon$ although $h=1$. A feasible single move from 1 to 3 costs only $\epsilon$ in TV but sacrifices grade.

## Priority and attribution

* [Peña, Vera & Zuluaga, Prop. 5](https://arxiv.org/pdf/1905.02894) characterize relative Hoffman constants generally. Here the reference polyhedron is the product of supported mass simplices and the varying equality is the column-sum map.
* [Ene, Nguyen & Végh, Lemma 4.1](https://proceedings.neurips.cc/paper/2017/file/c1fea270c48e8079d8ddf7d06d26ab52-Paper.pdf#page=6) use shortest augmenting paths to repair the sum of points in submodular base polytopes. Each state simplex is a base polytope. [Li & Milenkovic, Lemma 3.1 and Appendix](https://arxiv.org/pdf/1803.03851) count two possible changed cells per vertex and give a weighted Euclidean bound that yields $\sqrt{2T}\,\mathrm{TV}$ for unit weights. Use the latter for constants. The earlier displayed $\sqrt T\,\mathrm{TV}$ estimate appears to count only one cell per vertex. For two states with menus $\{1,2\},\{2,3\}$, the chain above forces Euclidean displacement $2\epsilon>\sqrt3\epsilon$ back to the vertex. The distinction concerns the constant, with the same dimension order.
* [Ball & Kattwinkel, Lemmas 2–3 and Appendix C](https://arxiv.org/pdf/2309.07363) use cancellation of cycles and bound the TV displacement of **optimal** couplings under marginal perturbations by a sharp dimension factor. Our shortcut exploits freedom to sacrifice optimality. [Altschuler, Niles-Weed & Rigollet, Algorithm 2 and Lemma 7](https://proceedings.neurips.cc/paper/2017/file/491442df5f88c6aa018e86dac21d3606-Paper.pdf#page=7) round nearly feasible plans for unrestricted transport, where a dense correction is permitted.
* [Benedetti, Bergeron & Machacek](https://arxiv.org/pdf/1712.08848) develop acyclic hypergraph orientations and the faces of sums of coordinate simplices. The specific claim worth emphasizing is the exact chain constant for changing the requested shares, linked to the value and to bounded supporting prices. The algorithms of path augmentation and cycle cancellation are established.
