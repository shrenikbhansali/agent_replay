# What partial human grades can identify

The [clean audit](menu_audit.md) tests a threshold. Anchoring on the winner improves that test while sometimes worsening the fundamental ambiguity of estimation. Here is the exact tradeoff at uniform winner shares, and a finite characterization for arbitrary shares.

## First ask which decision is needed

Let grades lie in $[0,1]$. At full deployment write $V_j$ for expected utility, $q_j$ for system shares and $L_j=A(q_j)-V_j$ for targeting regret. Here $A(q)$ is the best expected utility of any reassignment with shares $q$, allowed to read true grades.

* Utility comparisons are linear when rankings are known. With per-row winner probabilities $w_{js}$ known from scores and ties, inclusion probabilities $\pi_s$ and observed set $S$, the row estimate $\sum_{s\in S}(w_{1s}-w_{2s})(Y_s-1/2)/\pi_s$ is unbiased whenever positive inclusion holds for the nonzero coefficients and the sampling law is independent of the grades conditional on the scores. If a nonzero coefficient is never covered, changing only that unobserved grade shows the obstruction. For fresh samples this refers to a positive-mass set of missing comparisons.
* If both winners are known and different, one random grade suffices for an unbiased contrast in $[-1,1]$. Choose either winner uniformly and return $2(Y-1/2)$ for the first or $-2(Y-1/2)$ for the second. Return zero at agreements. If scores on the target population are known, sample only disagreements and multiply by their known frequency. Grading both winners removes the within-row randomization. See [label_theory.md](label_theory.md) for the stronger multi-contrast problem.
* **Targeting comparisons can be much easier than targeting levels.** At equal shares, $L_1-L_2=V_2-V_1$ exactly. At differing shares,
$$
\left|(L_1-L_2)-(V_2-V_1)\right|\le \mathrm{TV}(q_1,q_2).
$$
Indeed, change the winning system on a mass $\mathrm{TV}(q_1,q_2)$ from surplus to deficit columns in an optimal full-pool assignment. This costs at most that mass in grade. Reverse the argument for the other direction. The constant is sharp with fixed identity grades marking precisely the systems where $q_1>q_2$. Thus an honest utility-difference interval broadened by this known amount can settle a targeting comparison. A sign decision still needs uncertainty control.
* The same observations can certify a **lower** bound on the share cost $M=O-A(q)$ without estimating either ceiling. Any competing rule of value $V'$ obeys $M\ge V'-V-L$. Combine a lower confidence bound for the signed utility improvement with an upper certificate on $L$, allocating error across both. The competing rule must be fixed independently or covered by a simultaneous procedure.

## What even infinite observations leave open

Assume fresh prompts, a strict known judge winner $a$ with known positive shares $q_a$ on $r$ systems, and an observation channel that grades one menu $S$ from a family $\mathcal S_a$ at every prompt. All listed menus have positive probability given the winner. The channel is independent of grades and other scores given the winner. The winner itself must be observable with positive probability in each stratum. Extra score information may be retained. Worst-case witnesses can use identical strict scores within each winner stratum. Knowing the channel distribution exactly means knowing every conditional marginal of $Y_S$ given $a$. A single fixed panel sampled **repeatedly by prompt ID** can eventually reveal the whole table and falls outside this impossibility statement.

Consider the largest possible difference in $L$ between any two populations with identical observation laws, at these same shares. Call this identification diameter $\Delta(q,\mathcal S)$. Since $V$ is identified, it is also the diameter for $A(q)$.

**Exact binary LP.** Use nonnegative masses $X_{a,H,b}$ for the first population, recording winner $a$, good set $H\subseteq[r]$ and reassignment $b$. Use $D_{a,H}$ for the other. Constrain the $a$ and $b$ marginals of $X$ both to be $q$, and impose, for every $a$, $S\in\mathcal S_a$ and $C\subseteq S$,
$$
 \sum_{H:H\cap S=C}\sum_b X_{a,H,b}
 =
 \sum_{H:H\cap S=C} D_{a,H}.
$$
Then the exact diameter, even for arbitrary real grades in $[0,1]$, is the maximum of
$$
 \sum_{a,H,b}X_{a,H,b}{\bf1}_{b\in H}
 -
 \sum_{a,H}D_{a,H}{\bf1}_{H\ne\varnothing}.
$$
This has exponentially many columns and is intended for small active portfolios. It computes the **worst observational law** at given shares. When the channel is common to all winners, pool $a$ and condition neither world on the winner. This relaxation is exact because an independent winner with the required shares attains every pooled construction.

**Proof.** Every LP solution gives binary populations with equal observation laws. The first ceiling is at least its feasible assigned utility. The second ceiling is at most the unrestricted maximum in the objective.

Conversely take any indistinguishable populations $P^+,P^-$. Choose an optimal assignment $B$ in $P^+$ and minimizing prices $p$ for $A^-(q)=p\cdot q+\mathbb E_-\max_s(Y_s-p_s)$. Normalize $\min_s p_s=0$. The adjusted maximum is in $[0,1]$. Thus
$$
A^+(q)-A^-(q)
\le \mathbb E_+(Y_B-p_B)_+
    -\mathbb E_-\max_s(Y_s-p_s).
$$
In both worlds threshold adjusted grades at an independent common-within-row uniform $U\in[0,1]$, forming $H=\{s:Y_s-p_s>U\}$. Every observed marginal remains equal because this uses only its observed coordinates and shared randomness. The resulting masses are feasible in the LP and achieve the right-hand side exactly. This proves sharpness. $\square$

**Missing full support.** If some stratum $a$ of positive mass never observes the whole active set, then the diameter is positive when $r\ge2$. Give that stratum a small mass $\epsilon\le\min_s q_s$ of uniformly random odd-parity binary vectors in one world, even-parity in the other. Set every other row to zero. Every proper marginal is identical. All the informative mass can be assigned to available good systems, if any, and the zero rows fill the residual shares. The two ceilings differ by $\epsilon/2^{r-1}$. If every stratum observes the full set with positive probability, the whole conditional joint law is identified. This does not make a finite-sample LP minimum unbiased.

## Exact uniform-share tradeoff

Write
$$
 \delta(t,k)=2\min_{\deg f\le k}\ \max_{j=0,\ldots,t}
      |{\bf1}_{j>0}-f(j)|.
$$
For $q_a=1/r$ the sharp diameters are

| Graded menus, all supported in each applicable stratum | Diameter of $L$ |
|---|---|
| Every $k$-subset | $\delta(r,k)$ |
| Winner and any $k-1$ other systems | $\delta(r-1,k-1)$ |

These are worst cases over populations at the specified shares. Including the winner on every row costs one general-purpose observation. At $r=8,k=2$ the respective diameters are $3/5$ and $6/7$. The [clean test](menu_audit.md) moves the other way, improving the worst detection probability by a factor $r/k=4$ at these parameters. Each task has a different worst case.

**A concrete indistinguishable pair.** Take eight equally frequent, strict winner identities. The winner always has grade zero. In one population exactly one of the seven challengers, chosen uniformly, has grade one. In the other, all seven have grade one together with probability $1/7$ and all are zero otherwise. Any particular challenger paired with the winner has exactly the same observable distribution. A symmetric reassignment preserves shares and collects $1$ versus $1/7$. With two uniformly sampled slots, two challengers can be observed jointly, distinguishing these populations. Thus selecting the winner every time can remove precisely the observation needed to determine if missed opportunities cluster on the same prompts.

**Proof.** The classical approximate inclusion-exclusion problem asks how far union probabilities can differ once all $k$-wise marginals agree. Symmetrize the binary vector. If it has $j$ ones, the probability that a fixed $\ell$-set is all ones is $\binom j\ell/\binom t\ell$. These moments, $\ell=0,\ldots,k$, determine every $k$-marginal by ordinary inclusion-exclusion and span degree-$k$ polynomials on the grid. For two count laws matching these moments, a best polynomial bounds the union gap by twice its uniform error. Conversely the distance to that polynomial span in the sup norm has a dual signed measure of unit $\ell_1$ norm annihilating the span. Its positive and negative masses are equal by the constant moment. Doubling those parts gives matching count laws attaining the diameter. When the error is zero the conclusion is immediate. This is the result behind [Sherstov, Thm. 1.4](https://www.cs.utexas.edu/ftp/techreports/tr07-34.pdf), following [Linial & Nisan](https://research.ibm.com/publications/approximate-inclusion-exclusion--1).

In the binary LP, first upper bound assigned utility by unrestricted maximum. With all $k$-subsets available this gives at most $\delta(r,k)$ in each winner stratum. With an anchor, condition on its grade. If good the union is certain. If bad the $r-1$ other systems have matching $(k-1)$-marginals. This gives the second upper bound. For sharpness in the first case take exchangeable extremal binary vectors independent of the winner. In the second case make the winner always bad and assign extremal exchangeable vectors on the other $r-1$ systems. In both cases symmetry makes a uniformly tie-broken human oracle use uniform shares, attaining the unrestricted maximum. The same witnesses defeat arbitrary adaptive protocols capped at $k$ grades on each fresh prompt in their respective classes. Every possible transcript path uses just one allowed set or a subset of it.

For nonuniform shares the same upper bounds apply. Lower bounds multiply them by $r\min_s q_s$, by embedding that mass of uniform-share witnesses and filling the remainder with all-zero rows with the required winner shares. A useful upper bound for all $k$-subsets is $1-Q_k$ for $Q_k$ the total of the largest $k$ shares. Indeed, a feasible binary assignment can exceed the observed union on those $k$ systems only on the mass sent elsewhere. For singleton observations the exact answer is $1-q_{\max}$. Take exclusive good systems with probabilities $q_s$ versus nested indicators $\mathbf1\{U\le q_s\}$, independently of the winner. The unrestricted maxima differ by $1-q_{\max}$ and are achievable at the required shares.

**Consequence.** A positive diameter rules out any universally unbiased estimator of $L$ under these fresh-prompt channels, even with arbitrary cross-prompt processing. An honest confidence interval simultaneously covering each of two indistinguishable values with marginal confidence $1-\alpha$ has width at least their separation with probability at least $1-2\alpha$ under their common observations. Unlimited prompts cannot repair the absence of joint grades. A mean-only grading budget permits grading all systems on a random fraction of prompts, removing the identification barrier. A hard cap below $r$ does not.

**Verification.** [menu_audit.py](menu_audit.py) solves the binary LP and independently computes $\delta$ by the hypergeometric count channel. It checks equality by rational primal and dual witnesses, including both acquisition protocols for small portfolios. The polynomial identity is classical. The quantity requiring the additional argument here is the optimized same-share ceiling with real grades and a price vector chosen by the worse population.
