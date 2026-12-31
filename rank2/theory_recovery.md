# Does the judge need to do more than recognize its own proposed answer?

## Why the reviews moved

The [original Codex](../reviews/v4/extensions/ranking/codex-initial.md) and [original Claude](../reviews/v4/extensions/ranking/claude-initial.md) reviews gave 4 and 3.5. The [second](../reviews/rank2/draft-v2/codex.md) [draft](../reviews/rank2/draft-v2/claude.md) kept both scores. The [third](../reviews/rank2/draft-v3/codex.md) [draft](../reviews/rank2/draft-v3/claude.md) moved to 4 and 3. These are different papers and noisy ordinal judgments. One change of half a point is weak evidence of a general decline.

The substantive difference matters. The first paper's strongest positive and strongest negative results concerned **exactly the same ranking on the same data under the same admissible changes**. The reader could ask both “Can this happen?” and “Will it happen by accident?” In the second, the inverse theorem is strong but the optimized reporting grid mostly gives assurance where simple interpolation already gets the decision right. In the third, the large empirical intervention changes the starting roster. The elegant sharp bound concerns a different intervention that preserves all pair frequencies, with negligible measured transfer. These claims cannot validate one another. Adding the passage intervention as a third theme makes this harder. Dependent assignment laws already have a [separate extensive treatment](../paper/matching/introduction.tex).

I would make one bet on the [new evidence study](../prereg/rank2_hotpot_trial.md). **If the same model can solve the question once, how much of the gain from grading every candidate requires reordering answers other than its own proposals?** A positive expansion interaction can coexist with poor absolute value. Even a strong calibrated improvement over the learned baseline could result from recognizing one answer the judge would have generated. Test this specific explanation on the very same choices used for the utility result. Keep the registered tests intact.

## A challenger which even knows which of its own proposals are correct

Fix one question, one judge, the generator mode and a nested series of candidate sets. Obtain the judge's direct answers without showing candidates, once with the question and once with the relevant passage. Mark every candidate matching **either** answer under the registered answer normalization. Use every copy, even if different spellings have different verdicts. Let the unmarked candidates retain their question-only verdict order, including frozen priority. Permit the marked slots to move anywhere, independently, even with knowledge of the true grades. A single resulting ranking applies at all widths. It can promote the new answer, suppress the old one, do both or do neither. Allowing arbitrary position changes enlarges the class beyond possible numerical edits to tied scores or cached inputs.

Call this the **restricted explanation**. It concerns how the externally observed rankings can change. Whether a model computes a latent answer internally is unobserved. The comparison has a real alternative, asking the judge for one passage answer and using a cheap selector when that answer is absent. It has a stronger falsification test, giving the restricted explanation every possible advantage in hindsight.

For a menu $S$, let $r(S)$ be the highest fixed (unmarked) slot in it, omitting that symbol if all slots are marked. Write
\[
 R(S)=(S\cap M)\cup\{r(S)\}.
\]
Exactly these slots can win. Consequently, for binary grades,
\[
 U(S)=\mathbb E\max_{a\in R(S)}y_a,\qquad
 L(S)=\mathbb E\min_{a\in R(S)}y_a
\]
are sharp performance bounds. **A single ranking simultaneously attains the upper bound on every menu**, even nonnested ones. Place marked successes first, then the fixed order, then marked failures. Reverse the two marked blocks for the simultaneous lower bound. The expectation includes questions and the three separate judge policies. This is an oracle with privileged grades, independent per question and judge. It is deliberately hard to beat. Adding the direct answers themselves as virtual eligible candidates at every width gives an even stronger level control.

For an observed evidence winner $e$, the signed gap to that ceiling is
\[
 V_E(S)-U(S)
 =
 \Pr(y_e=1,\ \max_{a\in R(S)}y_a=0)
 -
 \Pr(y_e=0,\ \max_{a\in R(S)}y_a=1).
\]
The first term counts actual successes inaccessible to the entire class. The second charges every mistake the class could have avoided. Reporting only the first term can hide a net loss. A positive lower confidence limit for the difference rules out even the hindsight explanation at that width, subject to the stated sampling assumptions. A nonpositive result does not establish any implementable cheap alternative.

## Exact transfer from a shortlist to an expanded menu

The two-width compatibility argument applies [the earlier lexical interleaving result, equations 5 and 5a](information.md), with every directly matched slot a separate class and the others a single fixed class. The extensions are deterministic lattice attainment, a chain of arbitrary length with a three-state algorithm and failure of every proper subcurve. The practical intervention is the new direct-answer control.

The oracle's expansion effect $U(T)-U(S)$ generally fails to upper-bound achievable expansion, because a policy can do worse on $S$. The correct sharp test follows.

**Two-width theorem.** For $S\subset T$, possible pairs of selected *slots*, with one fixed resulting order, are precisely
\[
 \{(j,j): j\in R(T)\cap S\}
 \quad\cup\quad
 R(S)\times (R(T)\setminus S). \tag{1}
\]
In particular, take the minimum and maximum of the grade difference on this short list, then average these endpoints with the study weights. This gives the exact attainable interval for mean expansion allowing mixtures. Both extrema hold for deterministic rankings.

**Proof.** Incumbents keep their order when the set grows. A new winner must be an entrant. Conversely any old winner feasible in $T$ also wins in $S$. A marked entrant can be placed first with any feasible short winner next in $S$. If the winning entrant is fixed, it beats every fixed incumbent. Place a chosen marked short winner just below that entrant and above all fixed incumbents, or leave the fixed short winner in place. Put undesired marked slots last.

**Only three intervals are needed for both levels jointly.** For binary grades, a reported pair of means $(v_s,v_t)$ is jointly compatible with the restricted explanation iff $v_s,v_t,v_t-v_s$ each lie in their own sharp intervals. Mixtures suffice with arbitrary weights. For $N$ equally weighted question–judge observations the same claim holds deterministically whenever both means are multiples of $1/N$.

To prove this, map (1) to binary grade pairs. If the set contains both 10 and 01, both came from the rectangle and it contains the entire square. Hence every edge of its convex hull is horizontal, vertical or parallel to $(1,1)$. This includes degenerate polygons. A weighted sum of polygons introduces no new edge directions, because the exposed face of a sum is the sum of the exposed faces. The only needed inequalities are thus bounds on each level and their difference. For deterministic equal weights work in integer totals. Intersect the first row polygon with the target minus the sum of the others. Every vertex of this nonempty intersection is integral, since the bounding lines have integer offsets and any two nonparallel normals have determinant $\pm1$. Pick a vertex and recurse. A binary vertex in a row hull is itself attainable. Independent randomization across rows is unnecessary for that case.

**One example.** A fixed correct answer wins the shortlist. A marked wrong answer can suppress it. The entrant is a fixed correct answer ranked above the initial correct one. The simultaneous upper curve is $(1,1)$, with expansion zero. The restricted explanation can attain $(0,1)$ by placing the marked answer between the fixed ones. A test comparing expansion to the difference of upper levels would falsely claim evidence beyond recognition.

## A sharp failure of reporting fewer widths

A curve can pass **every check that omits even one reported width** and still require changes to the order of answers the judge never proposed. Two questions suffice at three widths.

| Question | Possible grade paths from moving its one wrong direct answer |
|---|---|
| 1 | 000 or 110 |
| 2 | 000 or 011 |

In both questions the marked answer is present from the start. On question 1 a fixed correct answer leads the other fixed candidates until the last width, when a higher fixed failure enters. On question 2 a fixed failure leads until a higher correct answer enters at the middle width and stays ahead. Fill any spare positions with low-scoring failures. An unrestricted evidence ranking can keep the first correct answer ahead at every width and fail on the second question throughout. All three means are then $1/2$. Every two-column report has an explanation using only the direct answer. But every restricted curve satisfies $v_1-v_2+v_3=0$, whereas the observed value is $1/2$.

For $K\ge3$ widths use $K-1$ questions. Question $j$ has path zero or a success window precisely at $j,j+1$. Make the fixed correct answer lead from $j$ until displaced by a fixed failure at $j+2$ if that width exists. Its one marked wrong rival enters at the first width. These constructions fit a starting pair and one additional slot per step. In success **counts** any restricted curve has $y_t=z_{t-1}+z_t$, with $z_j\in\{0,1\}$ and $z_0=z_K=0$. Its alternating sum is zero. For odd $K$ request all ones, for even $K$ request zero then all ones. One unrestricted ranking per question attains the request by keeping the first or second question's correct answer ahead after entry and failing elsewhere. The alternating sum is nonzero. Drop any width and solve the equations on either side inward starting from zero. The solutions alternate between zero and one and never conflict. This is a failure of aggregate means. It does not assert equality of per-question histories, and its gap in mean accuracy shrinks with $K$.

**An exact calculation even on the full chain.** For any specified linear contrast of widths, process the arrivals in order. Keep three best accumulated totals, ending with a fixed leader, a marked success, or a marked failure. A fixed leader may stay only while the top fixed slot is unchanged. Either marked state may stay. From any state one may switch to a newly entering marked slot, or to the fixed top if it just entered. At the first menu initialize all feasible states. Add the current contrast coefficient times the state's grade at each step. Taking maxima or minima gives sharp endpoints with work linear in the number of slots and widths. To justify sufficiency, list the successive winning records. The fixed records strictly improve in the fixed order. Between two such records insert the intervening marked winners in order of increasing strength, just below the next fixed record and above all earlier fixed competitors. After the last fixed record put any remaining marked winners above every fixed slot. Put unused marked slots last. This realizes the entire path. For nonbinary grades retain each distinct marked grade as a state.

I checked the slot transitions against every permutation for all 414 fixed/movable patterns and fixed orders through five slots with singleton arrivals. I also enumerated all window choices for $K=3,\ldots,11$. The constructions and proofs do not rely on these checks.

## A feasible test on the existing judgments and new solutions

1. **Lock the comparison before viewing direct answer outcomes.** Use the same candidate texts, historical order, linked units, judge lottery and grade definitions as the parent study. In HotpotQA fix C and R versus Q as the main deployable comparison, with O and the privileged arm secondary. In NQ fix the generated bank used for the original evidence result and the coherent passage. Any analysis formed after the existing results is a follow-up. Specify exact matching under each evaluation's normalization, including blanks. Also give a prespecified stress test enlarging the marked set to answers sharing high lexical overlap with either direct solution. This protects against some superficial alias effects. Defer conclusions if the enlarged set covers nearly everything.
2. **Give the direct solver a serious fallback.** Compare passage solution alone, release it when it occurs in the menu and otherwise use the cheap historical learner, and use the same membership rule with plurality. Keep all candidates and cost the extra generations and verdicts. Include the history-trained calibrated selector. None of these controls requires a new choice from assessment grades.
3. **Compare utility to the oracle** at the full width and compare expansion to (1). Also score the choices after prohibiting release of every marked answer in both arms, assigning a common zero difference when nothing remains. Use one paired observation per original question, no renormalization to a favorable subset. A positive residual on a single-reference EM task must come from questions **both direct responses missed**. It measures how the remaining candidates are ranked after the exclusion. The actual net effect and the restricted-choice effect can differ. With multiple valid references literal variants can still represent the proposed correct answer. Report the subset where both direct answers actually fail as an additional unconditional contribution.
4. **Separate the calibrated mechanism.** For a calibrated full-versus-cheap comparison, compute the baseline order on the original menu and freeze its features, then allow only the marked candidates to move. The single-menu ceiling remains sharp. The same applies to a calibrated E versus calibrated Q baseline. At each width retain the pre-exclusion features when restricting release. The three-state argument requires a single pointwise ranking. If menu features can reorder other slots, use the independent per-width ceilings and explicitly allow the restricted rule to vary by width, or freeze one all-menu order and label it a separate diagnostic.
5. **Report theory and evidence separately.** Give signed gaps and their components, paired linked intervals, the historical cheap rule, literal solve-and-fallback policies and token costs. Reuse the original cluster and weighting rules. Three judges on the same item supply no independent replications. Do not optimize a separating contrast on assessment and present its nominal pointwise interval as confirmatory. A clean directional prediction is a positive answer-excluded E versus Q effect at the large menu. Beating the hindsight ceiling is a stronger and substantially riskier claim.

Using a judge's own response is established. [Lin et al. (Findings EMNLP 2025)](https://aclanthology.org/2025.findings-emnlp.1342/) use self-generated references, and [Zhou (2026 preprint)](https://arxiv.org/abs/2607.05904) studies committing an answer before evaluating a candidate. The proposed distinction is a sharp compatibility test allowing every favorable repositioning of the **observed** proposals on fixed answer sets and a measured gain among the remaining candidates. This is a narrow novelty claim. I have not ruled out related order-completion results in other fields.

**Decision standard.** If a one-solve policy beats a bank of graders or the residual disappears, that is the consequential result. Do not claim the verifier only matches its own answer from compatibility alone. If residual comparison survives and grading beats a strong solve-plus-fallback rule, a much clearer practical claim is available. Evidence helps sort answers that the same model missed when asked directly. Neither result establishes latent reasoning, generalization beyond these prompts, a token-price win without costing or an improvement over direct answering at other budgets.
