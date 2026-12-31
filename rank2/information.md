# Does evidence make a larger answer bank more useful?

This note concerns the [HELM intervention](../prereg/rank2_helm_design.md) and its [scoring rules](../prereg/rank2_helm_scoring.md). The results below use algebra and synthetic examples only. The main recommendations are to check whether the larger menu **uses new opportunities**, whether the observed interaction exceeds a **common repair-rate benchmark**, and whether passage scoring can beat the **best smaller policy that could have been kept**. None changes the preregistered tests.

Let \(S\) contain the first four answers, \(A\) all 31 and \(B=A\setminus S\). Use \(Q\) for the original selector, \(E\) for the same selector given the annotated passage and \(W\) for the wrong passage. Keep grades \(Y_j\in\{0,1\}\), candidate strings, generator identities and historical priority fixed. For a menu \(M\), let \(V_z(M)=E[Y_{w_z(M)}]\), where the expectation includes the specified linked-component weights and, for the direct family, a uniform draw of a judge shared across conditions. Compute nonlinear diagnostics per judge, then average payoffs or contrasts. Pooled conditional rates instead require ratios of pooled weighted totals. Never average logits for this family endpoint. Use fractions below, multiplying effects by 100 for percentage points.

Write \(D_z=V_z(A)-V_z(S)\), \(I=D_E-D_Q\). One can have \(I>0\) while both menus become less accurate. Even a genuine reversal \(D_Q<0<D_E\) is compatible with \(V_E(A)<V_Q(A)\). At the opposite extreme, perfect additional information can improve both menus while *reducing* the value of expansion. The ordinary value-of-information theorem has no sign implication for this interaction.

## 1. Two observable explanations with different predictions

### Which items benefited?

Let \(O_M=\max_{j\in M}Y_j\) and \(U_M=E O_M\). Define
\[
C=U_A-U_S=\Pr(O_S=0,O_A=1),\quad
L_z(M)=U_M-V_z(M).
\]
Only \(C\) measures the new binary questions that become answerable. Every selector satisfies
\[
D_z=C+L_z(S)-L_z(A),\qquad
I=[L_Q(A)-L_E(A)]-[L_Q(S)-L_E(S)].
\tag{1}
\]
So \(C\) caps the gain from **new answerability alone**. It need not cap \(D_z\). Differences larger than \(C\) necessarily exploit mistakes on answerable shortlists. The passage cannot change \(C\).

For a direct diagnostic split \(D_z=N_z+F_z-P_z\), with **unconditional** masses
\[
\begin{aligned}
N_z&=\Pr(O_S=0,\ Y_{w_z(A)}=1),\\
F_z&=\Pr(O_S=1,\ Y_{w_z(S)}=0,\ Y_{w_z(A)}=1),\\
P_z&=\Pr(Y_{w_z(S)}=1,\ Y_{w_z(A)}=0).
\end{aligned}
\]
These are newly answerable successes, repairs on already answerable shortlists, and losses of a correct selection. Then \(I=(N_E-N_Q)+(F_E-F_Q)+(P_Q-P_E)\). The first term lies in \([-C,C]\). If the claim is that the passage unlocked *questions the shortlist could never solve*, look for \(N_E-N_Q>0\) and \(N_E-N_W>0\) separately. More safety against distracting challengers can produce a useful result even if these are zero. For a fixed scalar ranking, a nonzero \(D_z\) contribution requires an entrant to win by a strictly higher score, by the historical tie rule. The same accounting applies to context-dependent voting, but a change there can also be between two old candidates.

### Did the selector get better specifically at the larger menu?

A passage can help the larger menu more simply because it initially made more reparable errors. For each \(M\), put \(v_M=V_Q(M)\), \(\ell_M=U_M-v_M\) and define
\[
r_M=\Pr(E\text{ correct}\mid Q\text{ wrong},O_M=1),\qquad
d_M=\Pr(E\text{ wrong}\mid Q\text{ correct}).
\]
Here "correct" always means the selected answer passes the **recorded** endpoint. The exact flow identity is \(V_E(M)=(1-d_M)v_M+r_M\ell_M\). Applying **only the shortlist's** repair and damage rates to the larger menu's baseline gives the prediction
\[
\boxed{\quad D_E^{\rm transfer}=(1-r_S-d_S)D_Q+r_S C.\quad}
\tag{2}
\]
The error and the implied interaction are
\[
\begin{aligned}
D_E-D_E^{\rm transfer}
&=(r_A-r_S)\ell_A-(d_A-d_S)v_A,\\
I^{\rm transfer}&=r_SC-(r_S+d_S)D_Q .
\end{aligned}
\tag{3}
\]
These equalities follow by adding and subtracting \((1-d_S)v_A+r_S\ell_A\). They need no independence of scores, candidate grades or error types. A positive residual means the larger menu gains more than transporting the smaller menu's rates would predict after accounting for different starting opportunities. Show the two terms separately. They include composition changes across conditional groups and cannot alone establish a cognitive mechanism.

**A testable reversal threshold.** When \(D_Q<0\), the common-rate prediction of \(I\) is nonnegative even when the only change is damaging initially correct answers at the same rate. Positive \(D_E^{\rm transfer}\) is more demanding. It requires precisely
\[
r_S>(1-d_S)\frac{-D_Q}{C-D_Q}.
\]
If \(C=0\) and \(r_S+d_S\le1\), the common rates cannot reverse a negative expansion effect. A positive observed \(D_E\) then implies a positive residual. With \(C>0\), the reversal can be predicted entirely by different starting opportunities.

For a **prospective forecast**, freeze (2) with all four inputs from history, including \(r_S,d_S\) computed without any full-menu evidence outcomes. Compare against the historical \(D_Q\) carried forward unchanged. For a **paired assessment diagnostic**, recompute the right side on assessment from \(Q\), grades and the evidence shortlist, holding out the evidence full-menu action as the predicted selector. This decomposition uses the assessment bank's grades and cannot be presented as a blind forecast. If a source rate's denominator vanishes, report the attainable prediction interval using \([0,1]\) for that rate. A rate with zero target mass does not matter. Provide the actual denominators and use the shared component replicates for all paired summaries. If a replicate loses a necessary denominator, mark its rate undefined. Repeat with \(W\) replacing \(Q\) to distinguish passage relevance from generic formatting effects.

**Why both checks matter.** A 16-item synthetic bank in [information.py](information.py) has \(U_S=12/16,\ U_A=1\), \(v_S=10/16,\ v_A=8/16\). Under either of two evidence selectors the shortlist gets \(11/16\), the full menu gets \(12/16\), both repair exactly half their reparable misses and damage none. Thus \(D_Q=-2/16,\ D_E=1/16\), and the residual in (3) is zero. One evidence selector makes **all four** full-menu repairs on newly answerable questions. The other makes **none** there. Their candidate bank, grades, Q actions and E shortlist actions are identical.

## 2. What literal support alone can explain

Use exactly the prespecified contiguous normalized token-sequence indicator \(c_j\) for the relevant passage, recomputed separately for the wrong passage. Empty normalized candidates never match. Always include the actual historical-first containment, plurality, and restricted-plurality fallbacks. They use different information from a question-only judge.

### Match the winner's containment status

For \(M\) write \(q_M=w_Q(M),\ e_M=w_E(M)\). Form \(t_M\), the highest Q-ranked answer among those in \(M\) with the same \(c\) as \(e_M\). This is always defined. For each item we have
\[
Y_{e_M}-Y_{q_M}
=\underbrace{Y_{t_M}-Y_{q_M}}_{\text{switching support class}}
+\underbrace{Y_{e_M}-Y_{t_M}}_{\text{changing order inside that class}}.
\tag{4}
\]
Subtract \(S\) from \(A\) in each term. A gain in the second term at \(A\) requires beating Q *among answers equally supported under literal containment*. Report covered and uncovered winners separately. A positive interaction in that term could also arise by getting worse inside classes at \(S\). Show the two levels. The status is taken from E and may encode much more than a binary heuristic. This comparator is descriptive. Its two menu actions need not be implementable by one fixed ranking.

### A sharp, grade-free test of a broad containment explanation

Take the Q order including historical priority. Allow the evidence scorer to interleave the list of matches and the list of nonmatches arbitrarily on each question while preserving Q's order inside each list. Initially also require that a previously superior match never falls below a nonmatch. This includes any nonnegative score bonus for matches, even one tuned by an oracle on every question, as well as hard restriction to matches with Q fallback. These are *changes to the Q ordering*. Historical-first matching and the vote baselines are checked separately.

Let \(p_M\) be Q's best literal match in \(M\), if present. Define \(T_M=\{q_M,p_M\}\), omitting missing entries. The **exact** set of possible paired winners is
\[
\boxed{\mathcal P=\{(s,a)\in T_S\times T_A:\ a=s\ \text{or}\ a\in A\setminus S\}.}
\tag{5}
\]
For arbitrary interleaving including demotion of matches, replace \(T_M\) by Q's top member of each nonempty class. The joint condition is unchanged.

*Proof.* The forced precedence relation preserves every Q-ordered pair \(i\) ahead of \(j\) with \(c_i\ge c_j\). It is transitive and acyclic. Its undominated answers in \(M\) are exactly \(T_M\). With free demotion retain only pairs in the same class, giving the alternative sets above. Every permitted total ranking must choose an undominated answer and must retain its old winner whenever the full winner lies in \(S\). Conversely place a feasible \(a\) first since it has no predecessors in \(A\). If \(a\in S\) this settles both winners. Otherwise place the remaining predecessors of \(s\) next, in their Q order. They are all outside \(S\), and transitivity makes these placements feasible. Place \(s\), then the rest in Q order. This realizes both winners. The construction can be given distinct scalar scores, so priority on equal scores presents no further restriction.

**Consequences.**

* Count rows where the observed pair is outside (5), first with favorable support, then with free interleaving. The second failure requires some change of the top choice *inside a support class*. No outcomes are needed. Under favorable support, Q-to-E changes at a fixed menu must always go from uncontained to contained. An order change on nearly identical answer strings may have no utility consequences.
* For an additive bonus on the actual Q log odds, intersect the two winner inequalities \(\arg\max_{j\in M}(Q_j+\lambda c_j)=w_E(M)\) over \(M=S,A,\ \lambda\ge0\). A comparison across classes imposes a half-line, strict only if a tie would favor the rival. Inside a class the Q order must already select that winner. This stronger test distinguishes a common per-question bonus from a general interleaving. Passing either test need not identify what the judge computed.
* With grades, the sharp minimum and maximum of expansion under this explanation are the averages of \(\min_{(s,a)\in\mathcal P}(Y_a-Y_s)\) and the corresponding maximum. The choices are simultaneous under one ranking per row, by (5). Subtract the fixed \(D_Q\) for interaction bounds. The maximum may deliberately sacrifice \(S\). The joint check below removes this incentive.
* For a deliberately stronger full-menu comparison, take the **union of actionable answers** at that menu under free interleaving and all the required simple baselines, including historical-first matching, ordinary and restricted voting, H, and answer-length controls. Let \(J_M\) be the maximum grade in this union. Report
  \[
  V_E(M)-E J_M
  =\Pr(Y_{e_M}=1,J_M=0)-\Pr(Y_{e_M}=0,J_M=1).
  \]
  The first term witnesses useful selections unavailable to any of these rules, even if allowed to choose among them with hindsight per item. The second measures what that strong oracle still gets right when E fails. Show both and split the first by \(O_S\) at full width. This is an intentionally stringent diagnostic. The attainable comparison remains the best policy frozen on history. The oracle is limited to the specified action sets and says nothing about stronger lexical models or memorization.

Literal presence is neither required nor sufficient for the released grade. Wrong-passage comparisons, the no-clipping subset and the actual nonlearned alternatives remain essential. Applying (5) directly to context-dependent plurality would misuse the fixed-order assumption.

### Six numbers fully characterize this mechanism on binary grades

For each row retain the attainable grade pairs \(R_i=\{(Y_s,Y_a):(s,a)\in\mathcal P_i\}\). Take the probability-weighted average of the *within-row* minimum and maximum of each coordinate and of their difference. Denote these six numbers by \(S_-,S_+,A_-,A_+,D_-,D_+\). The exact achievable **mean payoff pairs** \((x,y)\) of a randomized oracle choosing an admissible interleaving per item are precisely
\[
\boxed{S_-\le x\le S_+,\qquad A_-\le y\le A_+,\qquad D_-\le y-x\le D_+.}
\tag{5a}
\]
This permits a joint check of E's two levels. A violation of any bound rules out the whole class. Passing means these two numbers can be reproduced by a hindsight mechanism. It does not say the actual choices can be reproduced or the bound can be attained prospectively.

*Proof.* Each \(R_i\) is a nonempty subset of the four binary corners. If it has both off-diagonal corners, it has both diagonal corners too. Indeed in each off-diagonal pair the full winner has to be outside \(S\). By (5) either such full winner can be paired with either short winner. So the convex hull of \(R_i\) has only horizontal, vertical and slope-one edges, including the case of a segment. Randomizing per row gives the weighted sum of the convex hulls. For any chosen linear objective the maximizing face of the sum is the sum of the individually maximizing faces. An edge of the sum must therefore have the direction of a nonpoint maximizing face of a summand. These are the same three edge directions, so the six supporting half-planes suffice. A segment or point obeys the same description by fixing the appropriate coordinate or difference. Extremal linear values add across rows, giving exactly (5a).

**Protect the shortlist.** Require \(x\ge h\), where \(h\) might be the Q or E shortlist accuracy. This is feasible iff \(h\le S_+\), and the sharp largest expansion is
\[
\boxed{\min(D_+,A_+-h).}
\tag{5b}
\]
Indeed a point attaining \(D_+\) can be moved along its diagonal to \((A_+-D_+,A_+)\), since \(A_+-D_+\le S_+\) by feasibility at \(A_+\). If the required floor is higher, increase \(x\) to \(h\) at \(y=A_+\). The lower difference bound still holds since \(A_+-S_+\ge D_-\) by feasibility at \(S_+\). This avoids crediting a mechanism for making its smaller menu worse. These results hold for (5) and free interleaving. A single common additive bonus, context-dependent voting, continuous grades or further coupling across rows need their own attainable sets.

A compact figure would plot shortlist accuracy horizontally and full accuracy vertically, shade the region in (5a), and mark Q, E and the simple policies. Lines of slope one have constant expansion. Draw the first quadrant above and to the right of Q to distinguish a better interaction from improvements to both levels. Apply separate interleavings on each item and judge if reporting a pooled region. A common rank transformation across judges is more restrictive.

## 3. When extra information actually expands the user's options

A user allowed *up to* four or 31 answers can keep a previously successful policy, ignore evidence, or use a shorter prefix. Let \(\mathcal L_0\subseteq\mathcal L_1\) be two families of feasible policies on the **fixed historical prefixes**. Each policy includes its choice of prefix width \(r\). Require that it use only answers and scores affordable at its width. For example, a full-roster percentile or a vote over all 31 is ineligible at cap four. Write
\[
H_z(h)=\max_{\pi\in\mathcal L_z,\ r_\pi\le h}V_\pi,\qquad
G_z=H_z(31)-H_z(4).
\]
The population frontier selects one policy before seeing the item. Compare both (i) adding passage access to all question-only rules and (ii) adding the learned passage judge to a family **already containing** question-only and simple passage policies. Keep the prescribed mean direct-grader payoff as one policy point if that is the target.

Nestedness guarantees \(G_z\ge0\) and \(H_1(h)\ge H_0(h)\). The increment \(G_1-G_0\) is positive **iff** some new policy of width above four beats the old full-cap optimum by more than the improvement already possible at cap four,
\[
\exists\pi\in\mathcal L_1\setminus\mathcal L_0,\quad
r_\pi>4,\quad V_\pi>H_0(31)+H_1(4)-H_0(4).
\tag{6}
\]
This follows by rearranging \(H_1(31)>H_1(4)+G_0\). An old policy cannot achieve it since \(H_1(4)\ge H_0(4)\), and neither can a policy affordable at four. This check can overturn a raw reversal. For example let H be right on every item, \(S_Q\) always choose H, and \(S_E\) choose a wrong answer. Allow \(A_Q\) and \(A_E\) to select challengers right half and one quarter of the time, respectively. These are feasible strict rankings. The raw effects go from \(-1/2\) to \(+1/4\) with **lower** accuracy at both sizes. Both capped expansion values are zero because H remains available.

**How to evaluate without selecting a winning policy on assessment.** For a descriptive attainable comparison, choose one policy inside each family and cap on history, hash the actions and show all four held-out levels. Their estimated cap values may cross because history selection is imperfect. Alternatively a sufficient certificate of (6) uses only one new large policy \(e\) and one old small policy \(q\) chosen in advance. Check
\[
V_e+V_q-V_u-V_v>0
\quad\text{for every old }u\text{ at cap 31 and every enlarged-family }v\text{ at cap 4}.
\tag{7}
\]
The minimum left side is \(V_e+V_q-H_0(31)-H_1(4)\) and \(V_q\le H_0(4)\). A conjunctive test requiring every predeclared one-sided comparison to pass at the same level has size at most that level if each individual test is valid. Under the null at least one component null is true and joint rejection requires rejecting it. This argument does not cover searching over \(e,q\) on assessment or guarantee the multiplier approximation. Because the new comparisons are outside the HELM preregistration, retain them as diagnostics here.

## 4. A sharp ideal benchmark and why information can be a substitute

The actual graders are fixed algorithms. A selector able to ignore the new signal and act optimally given its information provides a useful limit case. Take a state of its original information, shared across the two decision menus, with conditional grade means \(\mu_j\). It can rank by these means before seeing the extra signal and by posterior means afterwards. The state can represent a coarse summary at which the selector is uncertain about grades. Conditioning on an entire finite item identifier that determines all grades would leave nothing to learn. HELM posterior estimation falls outside this theoretical comparison.

Let \(a=\max_{S}\mu_j\), \(b=\max_{B}\mu_j\), \(s=|S|\), \(l=|B|\). Write \(D_0^*=(b-a)_+\) for the optimal prior expansion and \(D_1^*\) for the expected optimal expansion after refinement, conditional on the original state. Each menu value weakly increases by retaining its prior choice. The sharp interval for their difference given only these means is
\[
\boxed{
 \left(b-\sum_{j\in S}\mu_j\right)_+
 \le D_1^*\le
 \min\left(1-a,\sum_{j\in B}\mu_j\right).
}
\tag{8}
\]
Both endpoints can be attained using binary grades and full revelation. The underlying joint law may differ between endpoints, but within each experiment the answers and grade law are unchanged by the signal.

*Proof.* The expected posterior maximum on \(A\) is at least \(b\) and on \(S\) at most \(\sum_S\mu_j\). The difference is nonnegative. The shortlist retains \(a\) and the full menu is worth at most one. On every posterior the improvement over \(S\) is at most the sum of the challenger posterior means. For attainment represent grades by success sets of lengths \(\mu_j\) on the unit interval. For the lower end lay the short successes consecutively around the unit circle from zero, so they cover \([0,\min(1,\sum_S\mu_j))\). Nest the challenger successes at zero. For the upper end nest the short successes at the right endpoint and lay the challenger successes consecutively from zero, wrapping as needed. Reveal the point. In each case the expansion is the measure covered by challengers outside the short union, giving exactly (8). Mixtures achieve intermediate values.

**Implications.** No refinement can reduce expansion if a prior optimum already belongs to \(S\). More generally, with only marginal means specified and binary dependence otherwise unrestricted, every refinement is weakly complementary iff \(b\le a\) or \(\sum_S\mu_j=a\). This follows by comparing the lower endpoint to \(D_0^*\). In a fixed joint grade law additional guarantees can hold. For example, if the same shortlisted answer is weakly best in every latent state, updating never improves the shortlist. Merely knowing the ordering by historical grade does not ensure that property.

A size-only corollary gives
\[
-(1-1/s)\ \le D_1^*-D_0^*\le\ l/(l+1).
\tag{9}
\]
The possible drop is at most \(\min(1-a,(s-1)a)\). The increase is at most both \(lb\) and \(1-b\). Optimize each of these minima. For the drop let a challenger be always correct and exactly one uniform shortlisted answer correct. Revelation teaches the selector which one. When \(l\ge s\), a different challenger can be identified by the original signal as the certain success, uniformly over \(B\), giving every individual challenger ex ante success \(1/l\le1/s\). Thus even truly well-ordered historical priorities admit the worst drop in the HELM size regime. For the increase, either all of \(S\) succeed together or exactly one of the \(l\) challengers succeeds, with the \(l+1\) events equiprobable. Initially all means tie. Perfect revelation attains the upper end. Favoring the shortlist event by an arbitrarily small amount enforces strict ex ante superiority with arbitrarily little change.

### Same underlying law, opposite interactions

Consider distinct answer classes of which at most one can be right. For this benchmark the *fixed law* attainable range is (8) with upper endpoint \(\sum_B\mu_j\). Full revelation gives that endpoint. To attain the lower endpoint, when a shortlisted class is right reveal its identity. Otherwise output a random short identity with probabilities proportional to \(\mu_j\) within \(S\), independently of the correct outside class. Conditional on each reported identity its success probability is \(\sum_S\mu_j\) and every challenger probability remains \(\mu_j\). If the short sum is zero the short value remains zero and no refinement is needed for the lower end. This proves sharpness on the same law.

For example the two shortlisted classes have probabilities \(0.30,0.30\). The original information says which challenger has probability \(0.35\) and which has \(0.05\), equally often in either order. Each challenger has historical mean \(0.20\). The initial expansion is \(0.05\). The short-identity signal raises both values to \(0.60\), giving expansion zero. Full revelation instead gives expansion \(0.40\). Both are genuine information additions on exactly the same candidate and grade distribution, with no change to priority. Distinct recorded answers in HELM can share accepted aliases or duplicate strings, so exclusivity is an example only. Equation (8) needs no exclusivity.

This comparison shows why a negative observed \(D_Q\) is already incompatible with perfectly optimizing the same information on nested menus. Evidence can correct poor selection, help exploit new answerability, improve the smaller menu more, or distract a fixed judge. The experiment must distinguish these possibilities with its observed choices. A clipped evidence prompt also need not retain every token of the original input.

## Prior results and scope

The general comparative-static question has a direct precedent. [Whitmeyer, *Making Information More Valuable*, especially Theorem 5.3 and Proposition 5.8](https://arxiv.org/pdf/2210.04418) gives a general affine-support test at a fixed prior and the sufficient condition that a prior-optimal action remains available and optimal after adding actions. The [published abstract](https://www.journals.uchicago.edu/doi/abs/10.1086/739326) also describes the all-priors convexity criterion. Equation (8) gives sharp bounds for specified marginal means. It should not be presented as the first comparison of menus under information. All arguments above are proved directly. The new experimental diagnostics address a fixed judge, including the possibility of policy losses, and do not identify a real retrieval system's effect.

## Synthetic verification

Run `python3 -B -m rank2.information` from the ranking checkout. The checks exhaust small binary support patterns and strict Q orders against every admissible interleaving, check the six-bound regions and protected expansion for weighted pairs of binary choice problems, verify the two extremal information constructions on a rational grid, and exercise the accounting, capped comparison and counterexamples. No bank, historical grade or evaluation result is read.
