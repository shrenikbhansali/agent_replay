# Secondary checks for the judge information intervention

31 December 2026 UTC. Specified before inspecting numerical grades. These exploratory checks leave the [primary design](rank2_helm_design.md), eligibility, historical fits, endpoints, tests and error allocations unchanged. Use the closed answer bank, paired Q and E scores, and the true passage under the [fixed scoring and containment rules](rank2_helm_scoring.md). Apply to each judge separately. Average contributions for the direct family with the existing equal weighting. Use the same component weights and shared resampling draws for descriptive intervals. Keep any extension to open answers or swapped passages separate.

## Actions and comparisons

Let S be the historical first four, T the remaining systems and A their union. Ties always favor historical priority. For each menu S and A, choose the highest Q score among supported candidates, falling back to ordinary Q when none qualify. Support means the nonempty normalized answer occurs as contiguous normalized tokens in the supplied passage. On clipped rows the flag describes the original passage and may differ from what the judge sees. Include the planned fully fitting sensitivity. Also record the analogous unsupported leader, with the same fallback.

For each question, let $s_r,t_r$ be the best S and T choices under $r\in\{Q,E\}$. Have $j\in\{Q,E\}$ decide between these two finalists, admitting $t_r$ only on a strict win. Fingerprint all these original column indices on assessment before assessment grades. [Implementation](../rank2/helm_lexical.py) returns one vector per action and supports SHA-256 over each vector in row order as little-endian signed 64-bit integers. No grades enter these choices given the locked order and judge.

With binary acceptance $Y$, define $d_{rj}={\bf1}\{Z_j(t_r)>Z_j(s_r)\}[Y(t_r)-Y(s_r)]$. Report the effect of evidence on the contest holding Q finalists fixed, $d_{QE}-d_{QQ}$, and the remaining effect from changing finalists, $d_{EE}-d_{QE}$. Also report the reverse path through $d_{EQ}$. Both sum to the row interaction. These are comparisons of policies, with path dependence allowed. Show full and shortlist acceptance changes separately and compare full E with shortlist Q, the historical winner and support-restricted Q. Give the frequency and unconditional contribution to the interaction of rows where all of S fails and T contains an acceptable answer.

## How much can containment explain?

Allow any single ranking per judge and question preserving Q's total order inside each support class, including the priority at ties. For menu $M$, let $H_M$ contain the Q leader of each nonempty class. Record how often E selects outside $H_M$. Compare full E acceptance with $\max_{a\in H_A}Y(a)$, reporting successes beyond both leaders and missed opportunities separately. This ceiling grants hindsight.

For the sharp expansion bounds take the minimum and maximum over the following possible row changes.

* If some $a\in H_A$ belongs to S, include zero. Placing that incumbent first wins both menus.
* For each $a\in H_A$ outside S and each $s\in H_S$, include $Y(a)-Y(s)$. Put $a$ first, then the predecessors of $s$ in its class in Q order, skipping $a$ if already placed. All these predecessors are outsiders. Put $s$ next and complete both class orders.

Every feasible full and shortlist choice has one of these forms. The constructions attain both bounds, independently by row and judge. Subtract $d_{QQ}$ from each endpoint for the interaction bounds. A gap above the upper bound excludes this family of containment-based rankings. Richer lexical heuristics and artifacts of reference matching remain possible. These hindsight envelopes and diagnostics cannot establish factual understanding or real retrieval performance.
