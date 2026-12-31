# Exact disagreement on the same subset with the same tie priority

One judge per column of fixed scalar scores. The response slots have externally known binary grades. Draw a uniform subset of $K$ from the $T$ slots. Draw a uniform order of those slots for score ties and share the slate and the order across judges. [Code](utility.py) and [exhaustive checks](test_utility.py) include duplicates as distinct slots. The resulting joint distribution can differ from that with independent tie breaking.

Let $p(d)=\binom dK/\binom TK$. The marginal success probability for a group of tied scores occupying ascending ranks $l+1,\ldots,r$ contributes $[p(r)-p(l)]$ times that group's success fraction. The group supplies the maximum exactly when the slate lies below or within the group but is not entirely below it. This is a tie-aware finite rank weighting.

For two judges, consider every pair of attained score levels as a possible pair of maximum scores. Retain the $d$ slots weakly below both levels. Among them let $A$ be those exactly at the first level and $B$ those exactly at the second. Write $X=A\setminus B$, $Z=B\setminus A$, $H=A\cap B$, $U=A\cup B$. Use lower case for counts. Skip terms with $A$ or $B$ empty. A slate yields those maxima precisely when contained in the $d$ and hitting both $A,B$.

The event that the first selected element of $U$ by the common priority belongs to $X$ and both maxima are attained has mass
$$
m_X=\frac{x}{u}\{p(d)-p(d-u)\}-\{p(d-|B|)-p(d-u)\}.
$$
The first term counts all slates in the allowed region hitting the union, with a uniform first boundary element in $X$. The second subtracts those missing $B$. Conditional on this event, the respective choices are independent uniform slots of $X$ and $B$. Permutations acting within the two disjoint sets preserve the conditioning and act transitively on their Cartesian product. Its contribution to disagreement is $m_X[f(X)(1-f(B))+(1-f(X))f(B)]$, with $f$ denoting the passing fraction and a zero contribution for empty $X$. Add the symmetric term for $Z$. A first element in $H$ means the two models return the very same slot. The three masses sum to the probability of this pair of maxima. Sum over level pairs. All counts follow from a pair of two-dimensional prefix tables of total slots and passing slots, giving $O(T^2)$ time per row and model pair after sorting. Marginal differences and disagreement together also determine both directions of grade change.

This integrates deployment randomness conditional on a panel. It does not integrate over the experiment that selects the judges, establish generalization to new generators, or correct grading errors.
